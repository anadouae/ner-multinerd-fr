"""V3 : le modele V2 repris, plus une couche CRF au-dessus des emissions.

Le Transformer et sa tete viennent de `modeles/v2/meilleur` (ou du CamemBERT de
depart si V2 n'a pas tourne). Rien n'est gele : les deux continuent a apprendre,
le Transformer a 3e-5, la couche CRF a 1e-3.

La CRF n'ajoute que 1 023 parametres (31x31 transitions + 31 debut + 31 fin) mais
elle change la faison de decider : V2 choisit l'etiquette de chaque mot independamment,
V3 choisit la MEILLEURE CHAINE d'etiquettes. Les transitions que IOB2 definit comme
invalides (I-PER apres O, I-X apres B-Y d'un autre type, I-X en tete de chaine) ne sont
pas apprises : elles recoivent une penalite fixe, appliquee dans logZ, dans la perte et
dans Viterbi. Elles deviennent impossibles a decider, pas seulement peu probables. Sans
ce masque, l'essai Kaggle du 20/12 rendait 77 chaines invalides sur 17 695 phrases,
contre 559 en V2 : le critere du plan est zero, et il est ecrit a l'avance.

La chaine est construite au niveau MOT : seuls les premiers sous-mots des mots gardes
dans la fenetre de 128 y entrent. Un mot rogne est absent de la chaine, il recoit "O"
a la prediction, comme en V2.

Le split test n'est lu qu'apres le choix du meilleur modele sur la validation.
--subset n'ecrit jamais resultats/pred_v3.json et ne lit jamais le test.
--courbes charge seulement le train et la validation, sauve chaque epoque,
et s'arrete sans lire le test.

Usage :
    python v3_crf.py --subset 200 --epochs 1
    python v3_crf.py --epochs 3 --depart modeles/v2_complet/meilleur --output_dir modeles/v3_complet
        # defaut : tout le train (140 880) ; test lu une seule fois apres le gel
    python v3_crf.py --courbes --depart modeles/v2_courbes/meilleur --output_dir modeles/v3_courbes
    python v3_crf.py --resume .../v3/dernier --output_dir ...

L'essai complet exige un GPU : les etats d'AdamW du Transformer font 1,77 Go, mesure
du 18/12 sur le poste local (15,6 Go de RAM, 3 Go libres).
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, get_linear_schedule_with_warmup

from data import COLONNE_ETIQUETTES, COLONNE_MOTS, MAX_LEN, MODELE, charger, charger_sans_test
from graine import GRAINE_DEFAUT, egrainer, ouvriers
from labels import INDEX, LABELS, NOMS
from prepare import tokenizer_rapide
from v2_finetune import (ACCUM, BATCH, EPOCHS, LR, MAX_EPOCHES_COURBES, MIN_EPOCHES_COURBES,
                         WEIGHT_DECAY, AvecGold, Phrases, arret_validation, charger_reprise,
                         coller, controler_fichier, ecrire_predictions, selectionner)

PRED = Path("resultats") / "pred_v3.json"
JOURNAL = Path("resultats") / "v3_journal.txt"
JOURNAL_MISE_AU_POINT = Path("resultats") / "v3_journal_mise_au_point.txt"
JOURNAL_COURBES = Path("resultats") / "v3_journal_courbes.txt"
COURBES = Path("figures") / "courbes_v3.png"
COURBES_COMPLETES = Path("figures") / "courbes_v3_completes.png"
DEPART = Path("modeles") / "v2" / "meilleur"

# Defaut : TOUT le train (140 880). Pour un essai reduit : --phrases 20000.
PHRASES_ENTRAINEMENT = None
LR_CRF = 1e-3
NB = len(LABELS)


PENALITE = -1e4


def construire_masque(nb):
    """(trans, debut) : 0 la ou la suite est legale en IOB2, PENALITE ailleurs.

    Un I-X ne peut suivre que B-X ou I-X, et il ne peut pas ouvrir une chaine. C'est
    la definition de IOB2, pas une regle maison. La penalite est finie (-1e4) et non
    -inf : une ligne entierement masquee doit rester calculable dans logZ.
    """
    noms = LABELS[:nb]
    trans = torch.full((nb, nb), PENALITE)
    debut = torch.full((nb,), PENALITE)
    for j, apres in enumerate(noms):
        if apres == "O":
            trans[:, j] = 0.0
            debut[j] = 0.0
        elif apres.startswith("B-"):
            trans[:, j] = 0.0
            debut[j] = 0.0
        else:
            avant = {f"B-{apres[2:]}", f"I-{apres[2:]}"}
            for i, a in enumerate(noms):
                trans[i, j] = 0.0 if a in avant else PENALITE
    return trans, debut


class CRF(nn.Module):
    """Transitions entre etiquettes consecutives, debut et fin de chaine."""

    def __init__(self, nb=NB):
        super().__init__()
        self.nb = nb
        self.trans = nn.Parameter(torch.zeros(nb, nb))
        self.debut = nn.Parameter(torch.zeros(nb))
        self.fin = nn.Parameter(torch.zeros(nb))
        # Attribut simple, ni Parameter ni buffer : crf.pt garde ses 3 cles, et le
        # compte de parametres appris reste 1023.
        self.interdit, self.interdit_debut = construire_masque(nb)

    def _couts(self):
        """Matrice de transitions et vecteur de debut, avec l'interdit IOB2 ajoute."""
        appareil = self.trans.device
        return (self.trans + self.interdit.to(appareil),
                self.debut + self.interdit_debut.to(appareil))

    def score(self, emissions, tags, masque):
        """Score des chaines imposees, en logits. Un point par phrase."""
        trans, debut = self._couts()
        inter = trans[tags[:, :-1], tags[:, 1:]] * masque[:, 1:]
        emis = torch.gather(emissions, 2, tags.unsqueeze(-1)).squeeze(-1) * masque
        dernier = (masque.sum(dim=1) - 1).clamp(min=0).long().unsqueeze(1)
        fin = self.fin[torch.gather(tags, 1, dernier).squeeze(1)]
        return debut[tags[:, 0]] + emis.sum(dim=1) + inter.sum(dim=1) + fin

    def logZ(self, emissions, masque):
        """Log-sum-exp des seules chaines valides, par l'algo du direct."""
        tmax = emissions.shape[1]
        trans, debut = self._couts()
        alpha = debut.unsqueeze(0) + emissions[:, 0]
        for t in range(1, tmax):
            scores = alpha.unsqueeze(2) + trans.unsqueeze(0) + emissions[:, t].unsqueeze(1)
            nouveau = torch.logsumexp(scores, dim=1)
            alpha = torch.where(masque[:, t].unsqueeze(1) > 0, nouveau, alpha)
        return torch.logsumexp(alpha + self.fin.unsqueeze(0), dim=1)

    def perte(self, emissions, tags, masque):
        valides = masque.sum(dim=1) > 0
        nll = self.logZ(emissions, masque) - self.score(emissions, tags, masque)
        nll = nll[valides]
        if nll.numel() == 0:
            return emissions.sum() * 0.0
        return nll.mean()

    def viterbi(self, emissions, masque):
        """La chaine valide de score maximal, par l'algo de Viterbi."""
        tmax = emissions.shape[1]
        trans, debut = self._couts()
        alpha = debut.unsqueeze(0) + emissions[:, 0]
        traces = []
        for t in range(1, tmax):
            scores = alpha.unsqueeze(2) + trans.unsqueeze(0) + emissions[:, t].unsqueeze(1)
            meilleur, arg = scores.max(dim=1)
            garde = masque[:, t].unsqueeze(1) > 0
            alpha = torch.where(garde, meilleur, alpha)
            traces.append(arg)
        dernier = (masque.sum(dim=1) - 1).clamp(min=0).long()
        courant = (alpha + self.fin.unsqueeze(0)).argmax(dim=1)
        chemin = torch.zeros(emissions.shape[0], tmax, dtype=torch.long,
                             device=emissions.device)
        for t in range(tmax - 1, 0, -1):
            garde = t <= dernier
            chemin[:, t] = torch.where(garde, courant, chemin[:, t])
            precedent = traces[t - 1].gather(1, courant.unsqueeze(1)).squeeze(1)
            courant = torch.where(garde, precedent, courant)
        chemin[:, 0] = torch.where(0 <= dernier, courant, chemin[:, 0])
        return chemin


class ModeleCRF(nn.Module):
    """Le Transformer de V2, ses emissions, et la chaine CRF au-dessus."""

    def __init__(self, transformeur, crf):
        super().__init__()
        self.transformeur = transformeur
        self.crf = crf

    def emissions(self, ids, masque_attention, idx):
        logits = self.transformeur(input_ids=ids, attention_mask=masque_attention).logits
        logits = logits.float()
        return torch.gather(logits, 1, idx.unsqueeze(-1).expand(-1, -1, logits.shape[-1]))


def coller_crf(lot, tok):
    """Rejoue la collation de V2, puis empile les chaines de mots."""
    simple = [(m, e) for m, e, _ in lot]
    batch = coller(simple, tok)
    etiquettes = [e for _, e, _ in lot]
    chaines = [[(pos, etq[w]) for w, pos in enumerate(ligne) if pos >= 0]
               for ligne, etq in zip(batch["positions"], etiquettes)]
    plus_long = max(1, max(len(c) for c in chaines))
    idx, tags, masque = [], [], []
    for c in chaines:
        idx.append([p for p, _ in c] + [0] * (plus_long - len(c)))
        tags.append([e for _, e in c] + [0] * (plus_long - len(c)))
        masque.append([1] * len(c) + [0] * (plus_long - len(c)))
    batch["idx"] = torch.tensor(idx)
    batch["tags"] = torch.tensor(tags)
    batch["masque_chaine"] = torch.tensor(masque)
    batch["gold"] = [g for _, _, g in lot]
    return batch


def etiquettes_par_mot(chemin_crf, masque_chaine, positions, mots):
    """Une etiquette par mot. Les mots rognes, absents de la chaine, recoivent O."""
    sorties = []
    for i, phrase in enumerate(mots):
        longueur = int(masque_chaine[i].sum())
        gardes = [p for p in positions[i] if p >= 0]
        assert longueur == len(gardes), "la chaine doit couvrir les mots gardes"
        ligne, n = [], 0
        for pos in positions[i]:
            if pos < 0:
                ligne.append("O")
            else:
                ligne.append(NOMS[int(chemin_crf[i, n])])
                n += 1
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
            idx = batch["idx"].to(device)
            masque_chaine = batch["masque_chaine"].to(device)
            with torch.autocast(device_type=device.type, enabled=fp16):
                emissions = modele.emissions(ids, masque, idx)
            chemin = modele.crf.viterbi(emissions.float(), masque_chaine).cpu()
            preds = etiquettes_par_mot(chemin, batch["masque_chaine"], batch["positions"], batch["mots"])
            for i, phrase in enumerate(batch["mots"]):
                gold.append(batch["gold"][i])
                pred.append(preds[i])
                assert len(gold[-1]) == len(pred[-1]) == len(phrase)
                attendus += sum(1 for v in gold[-1] if v != "O")
                ligne = [v for v in pred[-1] if v != "O"]
                obtenus += len(ligne)
                types.update(v[2:] for v in ligne)
    modele.train()
    # Meme diagnostic que V2 : separe le modele qui ne predit aucune entite de celui qui en
    # predit mais rate le type ou les bornes. Le premier se soigne par plus de mises a jour.
    print(f"[diagnostic] validation : {len(gold)} phrases, {attendus} mots d'entite attendus, "
          f"{obtenus} predicts, {len(types)} types distincts", flush=True)
    return float(f1_score(gold, pred, mode="strict", scheme=IOB2))


def perte_moyenne_crf(modele, loader, device, fp16):
    """Perte CRF moyenne en mode evaluation. N'ecrit aucune prediction."""
    modele.eval()
    somme = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            masque = batch["attention_mask"].to(device)
            idx = batch["idx"].to(device)
            tags = batch["tags"].to(device)
            masque_chaine = batch["masque_chaine"].to(device)
            with torch.autocast(device_type=device.type, enabled=fp16):
                emissions = modele.emissions(ids, masque, idx)
            perte = modele.crf.perte(emissions.float(), tags, masque_chaine)
            somme += float(perte.detach())
            n += 1
    modele.train()
    return somme / max(n, 1)


def sauver_poids_v3(dossier, modele, tok, etat):
    """Poids d'une epoque, CRF comprise. Un dossier deja present n'est pas ecrase."""
    dossier = Path(dossier)
    if dossier.exists():
        raise SystemExit(f"ARRET : {dossier} existe deja. Les poids d'epoque ne s'ecrasent pas.")
    dossier.mkdir(parents=True, exist_ok=False)
    modele.transformeur.save_pretrained(dossier)
    tok.save_pretrained(dossier)
    torch.save(modele.crf.state_dict(), dossier / "crf.pt")
    (dossier / "etat.json").write_text(json.dumps(etat, ensure_ascii=False, indent=2), encoding="utf-8")


def predire_split(modele, tok, mots, device, fp16, lot):
    """Prediction d'un split entier : la chaine vient du modele, pas des etiquettes."""
    modele.eval()
    predictions, rognes, phrases_rognes = [], 0, 0
    with torch.no_grad():
        for debut in range(0, len(mots), lot):
            bloc = mots[debut:debut + lot]
            faux_etq = [[0] * len(m) for m in bloc]
            faux_gold = [["O"] * len(m) for m in bloc]
            batch = coller_crf(list(zip(bloc, faux_etq, faux_gold)), tok)
            ids = batch["input_ids"].to(device)
            masque = batch["attention_mask"].to(device)
            idx = batch["idx"].to(device)
            masque_chaine = batch["masque_chaine"].to(device)
            with torch.autocast(device_type=device.type, enabled=fp16):
                emissions = modele.emissions(ids, masque, idx)
            chemin = modele.crf.viterbi(emissions.float(), masque_chaine).cpu()
            predictions.extend(etiquettes_par_mot(chemin, batch["masque_chaine"],
                                                  batch["positions"], bloc))
            for n in batch["rognes"]:
                rognes += n
                phrases_rognes += int(n > 0)
    return predictions, rognes, phrases_rognes


def sauver(dossier, modele, tok, optimiseur, scheduler, scaler, etat):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    modele.transformeur.save_pretrained(dossier)
    tok.save_pretrained(dossier)
    torch.save(modele.crf.state_dict(), dossier / "crf.pt")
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


def charger_reprise_v3(dossier, modele, optimiseur, scheduler, scaler, device):
    dossier = Path(dossier)
    modele.crf.load_state_dict(torch.load(dossier / "crf.pt", map_location=device, weights_only=True))
    return charger_reprise(dossier, modele.transformeur, optimiseur, scheduler, scaler, device)


def dessiner(historique, chemin):
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    epoques = [h["epoque"] for h in historique]
    if historique and "perte_val" in historique[0]:
        fig, ax = plt.subplots(2, 2, figsize=(9, 6.4))
        ax[0, 0].plot(epoques, [h["perte"] for h in historique], marker="o")
        ax[0, 0].set_title("Perte CRF entrainement")
        ax[0, 1].plot(epoques, [h["perte_val"] for h in historique], marker="o")
        ax[0, 1].set_title("Perte CRF validation")
        ax[1, 0].plot(epoques, [h["f1_train"] for h in historique], marker="o")
        ax[1, 0].set_title("F1 micro entrainement")
        ax[1, 1].plot(epoques, [h["f1_val"] for h in historique], marker="o")
        ax[1, 1].set_title("F1 micro validation")
        for case in ax.ravel():
            case.set_xlabel("epoque")
    else:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        ax[0].plot(epoques, [h["perte"] for h in historique], marker="o")
        ax[0].set_title("Perte CRF (negative log-likelihood)")
        ax[0].set_xlabel("epoque")
        ax[1].plot(epoques, [h["f1_val"] for h in historique], marker="o")
        ax[1].set_title("F1 micro validation")
        ax[1].set_xlabel("epoque")
    fig.tight_layout()
    fig.savefig(chemin, dpi=120)
    plt.close(fig)


def principal():
    parser = argparse.ArgumentParser(description="V3 : V2 affine + couche CRF.")
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--phrases", type=int, default=PHRASES_ENTRAINEMENT,
                        help="phrases du train ; defaut = tout le train (140 880). "
                             "Exemple reduit : --phrases 20000")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--accum", type=int, default=ACCUM)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--lr-crf", type=float, default=LR_CRF)
    parser.add_argument("--depart", default=str(DEPART))
    parser.add_argument("--output_dir", default="modeles/v3")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--graine", type=int, default=GRAINE_DEFAUT)
    parser.add_argument("--forcer", action="store_true")
    parser.add_argument("--accepter-cpu", action="store_true",
                        help="deconseille : le poste local n'a pas la RAM pour AdamW")
    parser.add_argument("--courbes", action="store_true",
                        help="essai de courbes : train et validation seulement, jamais le test")
    parser.add_argument("--min-epochs", type=int, default=MIN_EPOCHES_COURBES)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHES_COURBES)
    args = parser.parse_args()

    mise_au_point = args.subset is not None
    if args.courbes:
        if args.output_dir == "modeles/v3":
            args.output_dir = "modeles/v3_courbes"
        args.epochs = args.max_epochs
        if args.depart == str(DEPART):
            args.depart = str(Path("modeles") / "v2_courbes" / "meilleur")
    if not torch.cuda.is_available() and not args.accepter_cpu:
        raise SystemExit(
            "ARRET : aucun GPU. V3 reprend les 110,6 M parametres de V2 : 0,44 Go de poids "
            "+ 0,44 Go de gradients + 0,89 Go d'etat AdamW = 1,77 Go. Mesure du 18/12 sur le "
            "poste local : 15,6 Go de RAM, 3 Go libres. Lance ce script dans Colab sur T4."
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
         f"effectif={args.batch * args.accum} lr={args.lr} lr_crf={args.lr_crf} graine={args.graine}")

    if args.resume and (Path(args.resume) / "crf.pt").exists():
        depart = Path(args.resume)
        note(f"[depart] reprise : transformeur et CRF relus depuis {depart}")
    else:
        depart = Path(args.depart)
        if not depart.exists():
            if args.courbes:
                raise SystemExit(
                    f"ARRET : {depart} absent. L'essai de courbes V3 part du V2 des courbes, "
                    "pas de CamemBERT et pas des poids du 22/12."
                )
            note(f"[depart] {depart} absent : V3 part du CamemBERT de base, pas du meilleur V2")
            depart = Path(MODELE)
        note(f"[depart] transformeur repris depuis {depart}")
    transformeur = AutoModelForTokenClassification.from_pretrained(
        str(depart), num_labels=NB, id2label={i: nom for i, nom in enumerate(LABELS)},
        label2id=INDEX, ignore_mismatched_sizes=True,
    )
    modele = ModeleCRF(transformeur, CRF(NB)).to(device)
    note(f"[crf] {NB}x{NB} transitions + {2 * NB} seuils = "
         f"{NB * NB + 2 * NB} parametres ajoutes aux "
         f"{sum(p.numel() for p in transformeur.parameters()) / 1e6:.1f} M du transformeur")
    interdit = modele.crf.interdit
    note(f"[legalite] {int((interdit == PENALITE).sum())} transitions interdites sur "
         f"{NB * NB} et {int((modele.crf.interdit_debut == PENALITE).sum())} debuts "
         f"interdits (penalite {PENALITE:.0f}) : Viterbi ne peut plus emettre I-X apres O")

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

    train_loader = DataLoader(
        AvecGold(Phrases(mots_train, etq_train), etq_train),
        batch_size=args.batch, shuffle=True, collate_fn=lambda lot: coller_crf(lot, tok),
        worker_init_fn=ouvriers,
    )
    val_loader = DataLoader(
        AvecGold(Phrases(mots_val, etq_val), etq_val),
        batch_size=args.batch, shuffle=False, collate_fn=lambda lot: coller_crf(lot, tok),
    )

    optimiseur = torch.optim.AdamW(
        [
            {"params": modele.transformeur.parameters(), "lr": args.lr,
             "weight_decay": WEIGHT_DECAY},
            {"params": modele.crf.parameters(), "lr": args.lr_crf, "weight_decay": 0.0},
        ]
    )
    pas_par_epoque = (len(train_loader) + args.accum - 1) // args.accum
    total_pas = max(1, pas_par_epoque * args.epochs)
    scheduler = get_linear_schedule_with_warmup(optimiseur, num_warmup_steps=0,
                                                num_training_steps=total_pas)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)

    sortie = Path(args.output_dir)
    debut_epoque = 1
    meilleur = -1.0
    historique = []
    if args.resume:
        etat = charger_reprise_v3(args.resume, modele, optimiseur, scheduler, scaler, device)
        debut_epoque = int(etat["epoque"]) + 1
        meilleur = float(etat["meilleur_f1"])
        historique = list(etat.get("historique", []))
        note(f"[reprise] depuis {args.resume}, prochaine epoque {debut_epoque}, "
             f"meilleur F1 {meilleur:.4f}")

    persistant = ("drive" in str(sortie).lower()) or str(sortie).startswith("/kaggle/working")
    if not mise_au_point and not persistant:
        note(f"[garde] les poids iraient dans {sortie} : ni un dossier Google Drive ni le "
             "dossier de sortie Kaggle, donc une coupure de session les efface. Passe "
             "--output_dir /content/drive/MyDrive/ner-multinerd/modeles/v3 sur Colab, ou "
             "/kaggle/working/ner-multinerd/modeles/v3 sur Kaggle.")

    note(f"[memoire] {sum(p.numel() for p in modele.parameters()) / 1e6:.1f} M parametres "
         f"dont {NB * NB + 2 * NB} de CRF : 0,44 Go de poids + 0,44 Go de gradients + "
         f"0,89 Go d'etat AdamW, plus les activations de {args.batch} phrases "
         f"x {MAX_LEN} sous-mots")

    modele.train()
    t0 = time.time()
    for epoque in range(debut_epoque, args.epochs + 1):
        perte_somme = 0.0
        vus = 0
        optimiseur.zero_grad(set_to_none=True)
        for pas, batch in enumerate(train_loader, start=1):
            ids = batch["input_ids"].to(device)
            masque = batch["attention_mask"].to(device)
            idx = batch["idx"].to(device)
            tags = batch["tags"].to(device)
            masque_chaine = batch["masque_chaine"].to(device)
            with torch.autocast(device_type=device.type, enabled=fp16):
                emissions = modele.emissions(ids, masque, idx)
            # hors autocast : logsumexp en fp16 deborde, la perte CRF reste en float32
            perte = modele.crf.perte(emissions.float(), tags, masque_chaine) / args.accum
            scaler.scale(perte).backward()
            if pas % args.accum == 0 or pas == len(train_loader):
                scaler.step(optimiseur)
                scaler.update()
                scheduler.step()
                optimiseur.zero_grad(set_to_none=True)
            perte_somme += float(perte.detach()) * args.accum
            vus += 1
            if pas % 50 == 0:
                print(f"  epoque {epoque} pas {pas}/{len(train_loader)} perte {perte_somme / vus:.4f}",
                      flush=True)
        meilleur_avant = meilleur
        if args.courbes:
            train_eval = DataLoader(
                AvecGold(Phrases(mots_train, etq_train), etq_train),
                batch_size=args.batch, shuffle=False, collate_fn=lambda lot: coller_crf(lot, tok),
            )
            perte_train = perte_moyenne_crf(modele, train_eval, device, fp16)
            f1_train = score_validation(modele, train_eval, device, fp16)
            perte_val = perte_moyenne_crf(modele, val_loader, device, fp16)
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
            note(f"[epoque] {epoque}/{args.epochs} perte CRF {ligne['perte']:.4f} "
                 f"F1 micro validation {f1:.4f}")
        etat = {"epoque": epoque, "meilleur_f1": max(meilleur, f1), "historique": historique,
                "lr": args.lr, "lr_crf": args.lr_crf, "batch": args.batch, "accum": args.accum,
                "depart": str(depart)}
        if args.courbes:
            sauver_poids_v3(sortie / f"epoque_{epoque}", modele, tok, etat)
            note(f"[epoque] poids sauves dans {sortie / f'epoque_{epoque}'}")
        sauver(sortie / "dernier", modele, tok, optimiseur, scheduler, scaler, etat)
        if f1 > meilleur or (not args.courbes and f1 >= meilleur):
            meilleur = f1
            if args.courbes:
                meilleur_dir = sortie / "meilleur"
                if meilleur_dir.exists():
                    shutil.rmtree(meilleur_dir)
                sauver_poids_v3(meilleur_dir, modele, tok, etat)
            else:
                sauver(sortie / "meilleur", modele, tok, optimiseur, scheduler, scaler, etat)
            note(f"[meilleur] epoque {epoque} F1 micro validation {meilleur:.4f} "
                 f"sauve dans {sortie / 'meilleur'}")
        if args.courbes:
            stop, motif = arret_validation(epoque, f1, meilleur_avant, args.min_epochs, args.max_epochs)
            if stop:
                note(f"[arret] epoque {epoque} motif {motif} meilleur F1 validation {meilleur:.4f}")
                break

    if args.courbes:
        dessiner(historique, COURBES_COMPLETES)
    else:
        dessiner(historique, COURBES if not mise_au_point else Path("figures") / "courbes_v3_mise_au_point.png")
    note(f"[phase] entrainement : {time.time() - t0:.1f} s")
    note(f"[reglage] meilleur F1 micro validation {meilleur:.4f}, choisi sans lire le test")

    if mise_au_point or args.courbes:
        note("[garde] mode sans test : pred_v3.json n'est ni ecrit ni modifie, "
             "le split test n'est pas charge")
        return

    note("[gel] meilleur modele choisi sur la validation seule : le split test n'a pas encore ete lu")
    meilleur_dir = sortie / "meilleur"
    transformeur = AutoModelForTokenClassification.from_pretrained(str(meilleur_dir))
    modele = ModeleCRF(transformeur, CRF(NB))
    modele.crf.load_state_dict(torch.load(meilleur_dir / "crf.pt", map_location=device,
                                          weights_only=True))
    modele.to(device)
    tok = tokenizer_rapide()

    note("[test] premiere et unique lecture des colonnes du split test, apres le gel")
    mots_test = [jeu["test"][i][COLONNE_MOTS] for i in range(len(jeu["test"]))]
    etq_test = [jeu["test"][i][COLONNE_ETIQUETTES] for i in range(len(jeu["test"]))]
    predictions, rognes, phrases_rognes = predire_split(modele, tok, mots_test, device, fp16, args.batch)
    nb, octets = ecrire_predictions(PRED, list(range(len(jeu["test"]))), mots_test, etq_test, predictions)
    controler_fichier(PRED)
    note(f"[test] utilise UNE fois : {nb} phrases predites, {rognes} mots rognes passes a O "
         f"dans {phrases_rognes} phrases, {PRED} ecrit en {octets} octets")
    note("[test] aucun F1 n'est affiche ici : la mesure se fait avec python eval.py resultats/pred_v3.json")
    note(f"[v3] termine, meilleur modele dans {meilleur_dir}")


if __name__ == "__main__":
    principal()
