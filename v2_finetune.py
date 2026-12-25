"""V2 : CamemBERT affine, une etiquette BIO par sous-mot, score au niveau mot.

Le Transformer et la tete apprennent ensemble. Seul le premier sous-mot d'un
mot porte l'etiquette ; les suivants et <s> </s> recoivent -100, ignore par
la perte. Un mot sans sous-mot dans la fenetre de 128 recoit O a la
prediction, et son gold reste l'etiquette d'origine.

Le split test n'est lu qu'apres le choix du meilleur modele sur la
validation. --subset n'ecrit jamais resultats/pred_v2.json et ne lit jamais
le test.

Usage :
    python v2_finetune.py --subset 200 --epochs 1
    python v2_finetune.py --epochs 3 --output_dir modeles/v2_complet
        # defaut : tout le train (140 880) ; test lu une seule fois apres le gel
    python v2_finetune.py --courbes --output_dir modeles/v2_courbes
        # train et validation seulement, 6 a 10 epoques, test jamais lu
    python v2_finetune.py --resume .../dernier --output_dir ...

L'essai complet exige un GPU : 0,44 Go de poids + 0,44 Go de gradients + 0,89 Go
d'etat AdamW = 1,77 Go. Mesure du 18/12 sur le poste sans CUDA (15,6 Go de RAM,
3 Go libres) : segfault a la premiere mise a jour, le script s'arrete donc.
"""

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from data import COLONNE_ETIQUETTES, COLONNE_MOTS, IGNORE, MAX_LEN, MODELE, charger, charger_sans_test
from graine import GRAINE_DEFAUT, egrainer, ouvriers
from labels import INDEX, LABELS, NOMS
from prepare import aligner, collation_batch, encoder, tokenizer_rapide

PRED = Path("resultats") / "pred_v2.json"
JOURNAL = Path("resultats") / "v2_journal.txt"
JOURNAL_MISE_AU_POINT = Path("resultats") / "v2_journal_mise_au_point.txt"
JOURNAL_COURBES = Path("resultats") / "v2_journal_courbes.txt"
COURBES = Path("figures") / "courbes_v2.png"
COURBES_COMPLETES = Path("figures") / "courbes_v2_completes.png"
MIN_EPOCHES_COURBES = 6
MAX_EPOCHES_COURBES = 10

LR = 3e-5
WEIGHT_DECAY = 0.01
BATCH = 16
ACCUM = 2
EPOCHS = 3
# Defaut : TOUT le train (140 880). Pour un essai reduit : --phrases 20000.
# Le 18/12, la machine locale (15,6 Go de RAM) a refuse AdamW : GPU obligatoire (Kaggle T4).
PHRASES_ENTRAINEMENT = None


def selectionner(total, nb, graine):
    if nb is None or nb >= total:
        return list(range(total))
    return sorted(random.Random(graine).sample(range(total), nb))


class Phrases(Dataset):
    def __init__(self, mots, etiquettes):
        self.mots = mots
        self.etiquettes = etiquettes

    def __len__(self):
        return len(self.mots)

    def __getitem__(self, i):
        return self.mots[i], self.etiquettes[i]


def coller(lot, tok):
    mots = [m for m, _ in lot]
    etiquettes = [e for _, e in lot]
    enc = encoder({"tokens": mots, "ner_tags": etiquettes}, tok)
    exemples = []
    for i in range(len(mots)):
        une = aligner(mots[i], etiquettes[i], enc, i, tok)
        exemples.append(une)
    batch = collation_batch(exemples, tok.pad_token_id)
    batch["mots"] = mots
    batch["positions"] = [e["positions"] for e in exemples]
    batch["rognes"] = [e["mots_rognes"] for e in exemples]
    return batch


def etiquettes_par_mot(logits, positions, mots):
    """Une etiquette par mot. Un mot rogne recoit O, sans regarder le modele."""
    pred_ids = logits.argmax(dim=-1)
    sorties = []
    for i, phrase in enumerate(mots):
        ligne = []
        for w, pos in enumerate(positions[i]):
            if pos < 0:
                ligne.append("O")
            else:
                ligne.append(NOMS[int(pred_ids[i, pos])])
        assert len(ligne) == len(phrase), "une etiquette par mot"
        sorties.append(ligne)
    return sorties


def score_validation(modele, loader, device, fp16):
    from seqeval.metrics import f1_score
    from seqeval.scheme import IOB2

    modele.eval()
    gold, pred = [], []
    attendus = obtenus = 0
    types = set()
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            masque = batch["attention_mask"].to(device)
            with torch.autocast(device_type=device.type, enabled=fp16):
                logits = modele(input_ids=ids, attention_mask=masque).logits
            preds = etiquettes_par_mot(logits.float().cpu(), batch["positions"], batch["mots"])
            for i, phrase in enumerate(batch["mots"]):
                # gold complet : les mots rognes gardent leur etiquette d'origine,
                # deja portee par le jeu, pas par l'alignement tronque.
                gold.append(batch["gold"][i])
                pred.append(preds[i])
                assert len(gold[-1]) == len(pred[-1]) == len(phrase)
                attendus += sum(1 for v in gold[-1] if v != "O")
                ligne = [v for v in pred[-1] if v != "O"]
                obtenus += len(ligne)
                types.update(v[2:] for v in ligne)
    modele.train()
    # Un F1 a 0,0000 a deux causes possibles et cette ligne les separe sans couter de GPU :
    # obtenus = 0 -> le modele ne predit aucune entite (trop peu de mises a jour) ;
    # obtenus > 0 -> il en predit, mais aucune ne tombe sur le bon type ni les bonnes bornes.
    print(f"[diagnostic] validation : {len(gold)} phrases, {attendus} mots d'entite attendus, "
          f"{obtenus} predicts, {len(types)} types distincts", flush=True)
    return float(f1_score(gold, pred, mode="strict", scheme=IOB2))


def perte_moyenne(modele, loader, device, fp16):
    """Perte moyenne en mode evaluation. N'ecrit aucune prediction."""
    modele.eval()
    somme = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            masque = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type=device.type, enabled=fp16):
                perte = modele(input_ids=ids, attention_mask=masque, labels=labels).loss
            somme += float(perte.detach())
            n += 1
    modele.train()
    return somme / max(n, 1)


def sauver_poids(dossier, modele, tok, etat):
    """Poids d'une epoque, sans l'etat AdamW. Un dossier deja present n'est pas ecrase."""
    dossier = Path(dossier)
    if dossier.exists():
        raise SystemExit(f"ARRET : {dossier} existe deja. Les poids d'epoque ne s'ecrasent pas.")
    dossier.mkdir(parents=True, exist_ok=False)
    modele.save_pretrained(dossier)
    tok.save_pretrained(dossier)
    (dossier / "etat.json").write_text(json.dumps(etat, ensure_ascii=False, indent=2), encoding="utf-8")


def arret_validation(epoque, f1, meilleur_avant, min_epoques, max_epoques):
    """Apres le minimum, on s'arrete si le F1 de validation ne depasse plus le meilleur score."""
    if epoque >= max_epoques:
        return True, "plafond"
    if epoque >= min_epoques and f1 <= meilleur_avant:
        return True, "validation sans progres"
    return False, ""


class AvecGold(Dataset):
    """Ajoute le gold texte complet, que la perte n'utilise pas."""

    def __init__(self, base, etiquettes):
        self.base = base
        self.gold = [[NOMS[v] for v in seq] for seq in etiquettes]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        mots, etiquettes = self.base[i]
        return mots, etiquettes, self.gold[i]


def coller_gold(lot, tok):
    simple = [(m, e) for m, e, _ in lot]
    batch = coller(simple, tok)
    batch["gold"] = [g for _, _, g in lot]
    return batch


def sauver(dossier, modele, tok, optimiseur, scheduler, scaler, etat):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    modele.save_pretrained(dossier)
    tok.save_pretrained(dossier)
    torch.save(
        {
            "optimiseur": optimiseur.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "etat": etat,
        },
        dossier / "reprise.pt",
    )
    (dossier / "etat.json").write_text(json.dumps(etat, ensure_ascii=False, indent=2), encoding="utf-8")


def charger_reprise(dossier, modele, optimiseur, scheduler, scaler, device):
    paquet = torch.load(Path(dossier) / "reprise.pt", map_location=device, weights_only=False)
    optimiseur.load_state_dict(paquet["optimiseur"])
    scheduler.load_state_dict(paquet["scheduler"])
    if scaler is not None and paquet.get("scaler") is not None:
        scaler.load_state_dict(paquet["scaler"])
    return paquet["etat"]


def dessiner(historique, chemin):
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    epoques = [h["epoque"] for h in historique]
    if historique and "perte_val" in historique[0]:
        fig, ax = plt.subplots(2, 2, figsize=(9, 6.4))
        ax[0, 0].plot(epoques, [h["perte"] for h in historique], marker="o")
        ax[0, 0].set_title("Perte d'entrainement")
        ax[0, 1].plot(epoques, [h["perte_val"] for h in historique], marker="o")
        ax[0, 1].set_title("Perte de validation")
        ax[1, 0].plot(epoques, [h["f1_train"] for h in historique], marker="o")
        ax[1, 0].set_title("F1 micro entrainement")
        ax[1, 1].plot(epoques, [h["f1_val"] for h in historique], marker="o")
        ax[1, 1].set_title("F1 micro validation")
        for case in ax.ravel():
            case.set_xlabel("epoque")
    else:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        ax[0].plot(epoques, [h["perte"] for h in historique], marker="o")
        ax[0].set_title("Perte d'entrainement")
        ax[0].set_xlabel("epoque")
        ax[1].plot(epoques, [h["f1_val"] for h in historique], marker="o")
        ax[1].set_title("F1 micro validation")
        ax[1].set_xlabel("epoque")
    fig.tight_layout()
    fig.savefig(chemin, dpi=120)
    plt.close(fig)


def ecrire_predictions(chemin, indices, mots, etiquettes, predictions):
    sorties = []
    for n, indice in enumerate(indices):
        tokens = list(mots[n])
        gold = [NOMS[v] for v in etiquettes[n]]
        pred = predictions[n]
        assert len(gold) == len(pred) == len(tokens), "une etiquette par mot"
        sorties.append({"id": int(indice), "tokens": tokens, "mots": tokens, "gold": gold, "pred": pred})
    chemin = Path(chemin)
    chemin.parent.mkdir(exist_ok=True)
    chemin.write_text(json.dumps(sorties, ensure_ascii=False), encoding="utf-8")
    return len(sorties), chemin.stat().st_size


def controler_fichier(chemin):
    phrases = json.loads(Path(chemin).read_text(encoding="utf-8"))
    assert len(phrases) == 17695, f"pred_v2.json contient {len(phrases)} phrases"
    autorisees = set(LABELS)
    for p in phrases:
        assert p["tokens"] == p["mots"]
        assert len(p["gold"]) == len(p["pred"]) == len(p["mots"])
        assert all(x in autorisees for x in p["gold"] + p["pred"])
    return len(phrases)


def predire_split(modele, tok, mots, device, fp16, lot):
    modele.eval()
    predictions = []
    rognes = 0
    phrases_rognes = 0
    with torch.no_grad():
        for debut in range(0, len(mots), lot):
            bloc = mots[debut:debut + lot]
            faux = [[0] * len(m) for m in bloc]
            batch = coller(list(zip(bloc, faux)), tok)
            ids = batch["input_ids"].to(device)
            masque = batch["attention_mask"].to(device)
            with torch.autocast(device_type=device.type, enabled=fp16):
                logits = modele(input_ids=ids, attention_mask=masque).logits
            preds = etiquettes_par_mot(logits.float().cpu(), batch["positions"], bloc)
            predictions.extend(preds)
            for n in batch["rognes"]:
                rognes += n
                phrases_rognes += int(n > 0)
    return predictions, rognes, phrases_rognes


def principal():
    parser = argparse.ArgumentParser(description="V2 : fine-tuning CamemBERT pour la NER.")
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--phrases", type=int, default=PHRASES_ENTRAINEMENT,
                        help="phrases du train ; defaut = tout le train (140 880). "
                             "Exemple reduit : --phrases 20000")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--accum", type=int, default=ACCUM)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--output_dir", default="modeles/v2")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--graine", type=int, default=GRAINE_DEFAUT)
    parser.add_argument("--forcer", action="store_true")
    parser.add_argument("--accepter-cpu", action="store_true",
                        help="autorise quand meme un essai complet sans GPU")
    parser.add_argument("--courbes", action="store_true",
                        help="essai de courbes : train et validation seulement, jamais le test")
    parser.add_argument("--min-epochs", type=int, default=MIN_EPOCHES_COURBES)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHES_COURBES)
    args = parser.parse_args()

    mise_au_point = args.subset is not None
    if args.courbes:
        if args.output_dir == "modeles/v2":
            args.output_dir = "modeles/v2_courbes"
        args.epochs = args.max_epochs
    if not torch.cuda.is_available() and not args.accepter_cpu:
        raise SystemExit(
            "ARRET : aucun GPU. Une seule mise a jour d'AdamW sur 110,6 M parametres reserve "
            "0,89 Go d'etat en plus des poids et des gradients. Mesure du 18/12 sur ce poste : "
            "15,6 Go de RAM, 3 Go libres, allocation refusee des la premiere mise a jour, sur 4 "
            "comme sur 8 phrases. Ni l'essai complet ni la mise au point ne tournent ici : lance "
            "ce script dans Colab sur T4 (notebooks/colab_run.ipynb, section 7), ou passe "
            "--accepter-cpu."
        )
    if not mise_au_point and not args.courbes and PRED.exists() and not args.forcer:
        raise SystemExit(
            f"ARRET : {PRED} existe deja. Le test ne se relit pas. "
            "Renomme l'ancien fichier, ou passe --forcer si tu assumes de le reecrire."
        )
    if args.courbes and JOURNAL_COURBES.exists() and not args.resume:
        raise SystemExit(
            f"ARRET : {JOURNAL_COURBES} existe deja. Le journal des courbes ne s'ecrase pas."
        )

    egrainer(args.graine)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp16 = device.type == "cuda"
    if args.courbes:
        chemin_journal = JOURNAL_COURBES
    elif mise_au_point:
        chemin_journal = JOURNAL_MISE_AU_POINT
    else:
        chemin_journal = JOURNAL
    chemin_journal.parent.mkdir(exist_ok=True)
    journal = []

    def note(ligne):
        """Imprime et ecrit a chaque ligne : une coupure Colab ne doit jamais laisser
        un essai sans trace sur disque."""
        print(ligne, flush=True)
        journal.append(ligne)
        chemin_journal.write_text("\n".join(journal) + "\n", encoding="utf-8")

    note(f"[materiel] {device} fp16={fp16} batch={args.batch} accum={args.accum} "
         f"effectif={args.batch * args.accum} lr={args.lr} graine={args.graine}")
    note(f"[memoire] 110.6 M parametres : 0.44 Go de poids + 0.44 Go de gradients + "
         f"0.89 Go d'etat AdamW = 1.77 Go, plus les activations de {args.batch} phrases "
         f"x {MAX_LEN} sous-mots")

    jeu = charger_sans_test() if args.courbes else charger()
    tok = tokenizer_rapide()
    if mise_au_point:
        n_train = n_val = args.subset
    else:
        n_train = (len(jeu["train"]) if args.phrases is None
                   else min(args.phrases, len(jeu["train"])))
        n_val = len(jeu["validation"])
    sel_train = selectionner(len(jeu["train"]), n_train, args.graine)
    sel_val = selectionner(len(jeu["validation"]), n_val, args.graine)
    mots_train = [jeu["train"][i][COLONNE_MOTS] for i in sel_train]
    etq_train = [jeu["train"][i][COLONNE_ETIQUETTES] for i in sel_train]
    mots_val = [jeu["validation"][i][COLONNE_MOTS] for i in sel_val]
    etq_val = [jeu["validation"][i][COLONNE_ETIQUETTES] for i in sel_val]
    note(f"[donnees] train {len(sel_train)} phrases, validation {len(sel_val)} phrases, test non lu")

    id2label = {i: nom for i, nom in enumerate(LABELS)}
    depart = args.resume if args.resume else MODELE
    modele = AutoModelForTokenClassification.from_pretrained(
        depart, num_labels=len(LABELS), id2label=id2label, label2id=INDEX,
        ignore_mismatched_sizes=True,
    )
    modele.to(device)

    train_loader = DataLoader(
        AvecGold(Phrases(mots_train, etq_train), etq_train),
        batch_size=args.batch, shuffle=True, collate_fn=lambda lot: coller_gold(lot, tok),
        worker_init_fn=ouvriers,
    )
    val_loader = DataLoader(
        AvecGold(Phrases(mots_val, etq_val), etq_val),
        batch_size=args.batch, shuffle=False, collate_fn=lambda lot: coller_gold(lot, tok),
    )

    optimiseur = torch.optim.AdamW(modele.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    pas_par_epoque = (len(train_loader) + args.accum - 1) // args.accum
    total_pas = max(1, pas_par_epoque * args.epochs)
    scheduler = get_linear_schedule_with_warmup(optimiseur, num_warmup_steps=0, num_training_steps=total_pas)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)

    sortie = Path(args.output_dir)
    if not mise_au_point and "drive" not in str(sortie).lower():
        note(f"[garde] les poids iraient dans {sortie}, hors Google Drive : une coupure Colab "
             "efface /content et les trois epoques sont perdues. Relance avec "
             "--output_dir /content/drive/MyDrive/ner-multinerd/modeles/v2.")
    debut_epoque = 1
    meilleur = -1.0
    historique = []
    if args.resume:
        etat = charger_reprise(args.resume, modele, optimiseur, scheduler, scaler, device)
        debut_epoque = int(etat["epoque"]) + 1
        meilleur = float(etat["meilleur_f1"])
        historique = list(etat.get("historique", []))
        note(f"[reprise] depuis {args.resume}, prochaine epoque {debut_epoque}, meilleur F1 {meilleur:.4f}")

    modele.train()
    t0 = time.time()
    for epoque in range(debut_epoque, args.epochs + 1):
        perte_somme = 0.0
        vus = 0
        optimiseur.zero_grad(set_to_none=True)
        for pas, batch in enumerate(train_loader, start=1):
            ids = batch["input_ids"].to(device)
            masque = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type=device.type, enabled=fp16):
                perte = modele(input_ids=ids, attention_mask=masque, labels=labels).loss
                perte = perte / args.accum
            scaler.scale(perte).backward()
            if pas % args.accum == 0 or pas == len(train_loader):
                scaler.step(optimiseur)
                scaler.update()
                scheduler.step()
                optimiseur.zero_grad(set_to_none=True)
            perte_somme += float(perte.detach()) * args.accum
            vus += 1
            if pas % 50 == 0:
                print(f"  epoque {epoque} pas {pas}/{len(train_loader)} perte {perte_somme / vus:.4f}", flush=True)
        meilleur_avant = meilleur
        if args.courbes:
            train_eval = DataLoader(
                AvecGold(Phrases(mots_train, etq_train), etq_train),
                batch_size=args.batch, shuffle=False, collate_fn=lambda lot: coller_gold(lot, tok),
            )
            perte_train = perte_moyenne(modele, train_eval, device, fp16)
            f1_train = score_validation(modele, train_eval, device, fp16)
            perte_val = perte_moyenne(modele, val_loader, device, fp16)
            f1 = score_validation(modele, val_loader, device, fp16)
            ligne = {"epoque": epoque, "perte": perte_train, "perte_train_pas": perte_somme / max(vus, 1),
                     "perte_val": perte_val, "f1_train": f1_train, "f1_val": f1}
            historique.append(ligne)
            note(f"[epoque] {epoque}/{args.epochs} perte train {perte_train:.4f} "
                 f"perte validation {perte_val:.4f} F1 train {f1_train:.4f} "
                 f"F1 micro validation {f1:.4f}")
        else:
            f1 = score_validation(modele, val_loader, device, fp16)
            ligne = {"epoque": epoque, "perte": perte_somme / max(vus, 1), "f1_val": f1}
            historique.append(ligne)
            note(f"[epoque] {epoque}/{args.epochs} perte {ligne['perte']:.4f} F1 micro validation {f1:.4f}")
        etat = {"epoque": epoque, "meilleur_f1": max(meilleur, f1), "historique": historique,
                "lr": args.lr, "batch": args.batch, "accum": args.accum}
        if args.courbes:
            sauver_poids(sortie / f"epoque_{epoque}", modele, tok, etat)
            note(f"[epoque] poids sauves dans {sortie / f'epoque_{epoque}'}")
        sauver(sortie / "dernier", modele, tok, optimiseur, scheduler, scaler, etat)
        if f1 > meilleur or (not args.courbes and f1 >= meilleur):
            meilleur = f1
            if args.courbes:
                # Les courbes n'ont pas besoin de l'etat AdamW dans meilleur :
                # la reprise se fait depuis dernier, et V3 relit seulement les poids.
                meilleur_dir = sortie / "meilleur"
                if meilleur_dir.exists():
                    shutil.rmtree(meilleur_dir)
                sauver_poids(meilleur_dir, modele, tok, etat)
            else:
                sauver(sortie / "meilleur", modele, tok, optimiseur, scheduler, scaler, etat)
            note(f"[meilleur] epoque {epoque} F1 micro validation {meilleur:.4f} sauve dans {sortie / 'meilleur'}")
        if args.courbes:
            stop, motif = arret_validation(epoque, f1, meilleur_avant, args.min_epochs, args.max_epochs)
            if stop:
                note(f"[arret] epoque {epoque} motif {motif} meilleur F1 validation {meilleur:.4f}")
                break

    if args.courbes:
        dessiner(historique, COURBES_COMPLETES)
    else:
        dessiner(historique, COURBES if not mise_au_point else Path("figures") / "courbes_v2_mise_au_point.png")
    note(f"[phase] entrainement : {time.time() - t0:.1f} s")
    note(f"[reglage] meilleur F1 micro validation {meilleur:.4f}, choisi sans lire le test")

    if mise_au_point or args.courbes:
        note("[garde] mode sans test : pred_v2.json n'est ni ecrit ni modifie, le split test n'est pas charge")
        return

    note("[gel] meilleur modele choisi sur la validation seule : le split test n'a pas encore ete lu")
    meilleur_dir = sortie / "meilleur"
    modele = AutoModelForTokenClassification.from_pretrained(meilleur_dir)
    modele.to(device)
    tok = AutoTokenizer.from_pretrained(meilleur_dir)

    note("[test] premiere et unique lecture des colonnes du split test, apres le gel")
    sel_test = list(range(len(jeu["test"])))
    mots_test = [jeu["test"][i][COLONNE_MOTS] for i in sel_test]
    etq_test = [jeu["test"][i][COLONNE_ETIQUETTES] for i in sel_test]
    predictions, rognes, phrases_rognes = predire_split(modele, tok, mots_test, device, fp16, args.batch)
    nb, octets = ecrire_predictions(PRED, sel_test, mots_test, etq_test, predictions)
    controler_fichier(PRED)
    note(f"[test] utilise UNE fois : {nb} phrases predites, {rognes} mots rognes passes a O "
         f"dans {phrases_rognes} phrases, {PRED} ecrit en {octets} octets")
    note("[test] aucun F1 n'est affiche ici : la mesure se fait avec python eval.py resultats/pred_v2.json")
    note(f"[v2] termine, meilleur modele dans {meilleur_dir}")


if __name__ == "__main__":
    principal()
