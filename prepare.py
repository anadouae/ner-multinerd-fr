"""Preparation des sequences : sous-mots, etiquettes au niveau MOT, journal des troncatures.

Ce script ne cree aucun modele. Il repond a trois questions avec des chiffres comptes :

1. les effectifs des trois paquets sont-ils ceux annonces par la fiche ?
2. l'alignement sous-mots -> mot rend-il exactement les etiquettes d'origine ?
3. combien de phrases la limite de 128 sous-mots rogne-t-elle, et combien de mots ?

Regle d'alignement (la meme que dans data.py) : un mot porte son etiquette sur son
PREMIER sous-mot ; les sous-mots suivants et les tokens speciaux (<s>, </s>) portent
-100, la valeur que la fonction de perte ignore. Un mot coupe par la troncature ne
recouvre aucun sous-mot : au niveau mot il recoit "O" et il est journalise.

aligner(), tri_par_longueur() et collation_batch() sont reutilisees par v1_baseline.py,
v2_finetune.py et v3_crf.py : le decoupage n'est calcule qu'une fois, ici.

Usage :
    python prepare.py --subset 500        # tests d'alignement tires de 500 phrases
    python prepare.py --subset 0          # tests tires de tout le train
"""

import argparse
import random
import time
from pathlib import Path

import torch

from data import COLONNE_ETIQUETTES, COLONNE_MOTS, IGNORE, MAX_LEN, MODELE, charger
from graine import GRAINE_DEFAUT, egrainer
from labels import LABELS, NOMS

# Annonces de la fiche, revalees sur le fichier telecharge, pas recopiees d'un article.
ATTENDUS = {"train": 140880, "validation": 17610, "test": 17695}
ROGNE = "O"  # etiquette d'un mot qui ne possede aucun sous-mot dans la fenetre
LOT_ENCODAGE = 2000  # phrases encodees a la fois : 176 185 d'un coup satureraient la RAM
JOURNAL = Path("resultats/troncatures.txt")
AFFICHEES = 20
# eda.py comptait 147 phrases de plus de 128 sous-mots dans le train, en decoupant la
# phrase recollee en une chaine. prepare.py decoupe la liste de mots : si les deux chiffres
# divergent, c'est que les deux chemins de tokenisation ne sont pas equivalents.
CONTROLE_EDA = 147


def tokenizer_rapide():
    """Retourne le tokenizer CamemBERT, en s'arretant s'il n'est pas 'fast'.

    word_ids() n'existe que sur les tokenizers rapides. Sans lui aucun alignement
    mot par mot n'est possible : mieux vaut echouer ici que produire des etiquettes
    fausses plus loin.
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODELE, use_fast=True)
    if not tok.is_fast:
        raise SystemExit(
            f"ARRET : tokenizer.is_fast = False pour {MODELE}.\n"
            "word_ids() est indisponible, l'alignement mot par mot est impossible.\n"
            "Relancer l'installation : python -m pip install -r requirements.txt"
        )
    print(f"[tokenizer] {type(tok).__name__} is_fast={tok.is_fast} "
          f"pad_id={tok.pad_token_id} limite={MAX_LEN}")
    return tok


def verifier_effectifs(jeu):
    """Compare les tailles reellement chargees aux tailles annonces par la fiche."""
    conforme = True
    for split, attendu in ATTENDUS.items():
        reel = len(jeu[split])
        conforme &= reel == attendu
        marque = "OK" if reel == attendu else f"ATTENDU {attendu}"
        print(f"[effectifs] {split:11s} {reel:7d} phrases   {marque}")
    total = sum(len(jeu[s]) for s in ATTENDUS)
    print(f"[effectifs] total       {total:7d} phrases   (annonce 176185)")
    if not conforme:
        raise SystemExit("ARRET : un effectif ne correspond pas, la revue du jeu a change.")


def encoder(bloc, tok):
    """Encode un bloc {tokens, ner_tags} sans padding : chaque ligne garde sa taille reelle."""
    return tok(bloc[COLONNE_MOTS], is_split_into_words=True,
               truncation=True, max_length=MAX_LEN)


def aligner(mots, etiquettes, enc, i, tok):
    """Aligne une phrase : sous-mots, etiquettes -100, etiquettes par mot, compte des rognes.

    positions[w] = index du premier sous-mot du mot w, ou -1 si la troncature a supprime
    ce mot. C'est ce -1 qui declenche le "O" et le comptage.
    """
    ids = enc["input_ids"][i]
    wids = enc.word_ids(batch_index=i)
    premier = {}
    for k, w in enumerate(wids):
        if w is not None and w not in premier:
            premier[w] = k

    labels = []
    for k, w in enumerate(wids):
        labels.append(IGNORE if w is None or premier[w] != k else etiquettes[w])

    positions = [premier.get(w, -1) for w in range(len(mots))]
    etiquettes_mot = [NOMS[etiquettes[w]] if positions[w] >= 0 else ROGNE
                      for w in range(len(mots))]
    return {"mots": list(mots), "ids": list(ids), "sous_mots": tok.convert_ids_to_tokens(ids),
            "attention": [1] * len(ids), "labels": labels, "positions": positions,
            "etiquettes_mot": etiquettes_mot, "mots_rognes": positions.count(-1)}


def tri_par_longueur(longueurs):
    """Indices tries par longueur decroissante : un lot ne melange pas 12 et 120 sous-mots.

    Sans tri, une phrase longue impose son padding a tout le lot : le calcul perdu vaut
    (longueur du lot - longueur de la phrase) fois le nombre de phrases.
    """
    return sorted(range(len(longueurs)), key=lambda i: longueurs[i], reverse=True)


def collation_batch(exemples, pad_id):
    """Colle des phrases alignees en tenseurs, padding dynamique a la plus longue du lot."""
    plus_long = max(len(e["ids"]) for e in exemples)
    ids, masque, etiquettes = [], [], []
    for e in exemples:
        n = plus_long - len(e["ids"])
        ids.append(e["ids"] + [pad_id] * n)
        masque.append(e["attention"] + [0] * n)
        etiquettes.append(e["labels"] + [IGNORE] * n)
    return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masque),
            "labels": torch.tensor(etiquettes)}


def mots_rognes(enc, i, nb_mots):
    """Nombre de mots sans aucun sous-mot : les mots disparus sont en fin de phrase."""
    presents = {w for w in enc.word_ids(batch_index=i) if w is not None}
    return nb_mots - len(presents)


def compter_troncatures(jeu, tok, split, lot=LOT_ENCODAGE):
    """Parcourt tout un split. Renvoie (phrases, depassees, rognees, perdus, entites, pire).

    depassee  = plus de 128 sous-mots avant troncature (defonce mesurée par eda.py).
    rognees   = au moins un mot entier a disparu de la fenetre. rognees <= depassees :
                une phrase peut depasser la limite et ne perdre que des queues de sous-mots.
    perdus    = mots disparus au total.
    entites   = parmi ces mots, ceux qui portaient une etiquette autre que O : c'est le
                cout reel de la fenetre, il sera paye en faux negatifs au score.
    """
    total = len(jeu[split])
    depassees = rognees = perdus = entites = 0
    pire = (0, -1, 0)
    t0 = time.time()
    for d in range(0, total, lot):
        bloc = jeu[split][d:d + lot]
        enc = encoder(bloc, tok)
        brut = tok(bloc[COLONNE_MOTS], is_split_into_words=True, add_special_tokens=True)
        for i, mots in enumerate(bloc[COLONNE_MOTS]):
            if len(brut["input_ids"][i]) > MAX_LEN:
                depassees += 1
            n = mots_rognes(enc, i, len(mots))
            if n:
                rognees += 1
                perdus += n
                etq = bloc[COLONNE_ETIQUETTES][i]
                presents = {w for w in enc.word_ids(batch_index=i) if w is not None}
                entites += sum(1 for w in range(len(mots))
                               if w not in presents and NOMS[etq[w]] != ROGNE)
                if n > pire[0]:
                    pire = (n, d + i, len(mots))
        if d and (d // lot) % 20 == 0:
            print(f"    {split} : {min(d + lot, total)}/{total} phrases examinees, "
                  f"{depassees} au-dessus de {MAX_LEN}, {rognees} avec un mot perdu", flush=True)
    print(f"[troncatures] {split:11s} {total:6d} phrases examinees en {time.time() - t0:5.1f} s   "
          f"{depassees:4d} au-dessus de {MAX_LEN} sous-mots   {rognees:4d} avec un mot perdu   "
          f"{perdus:5d} mots perdus   {entites:4d} etiquettes d'entite detruites")
    assert rognees <= depassees, "une phrase perd un mot sans depasser la limite : alignement faux"
    assert entites <= perdus, "plus d'etiquettes detruites que de mots perdus"
    return total, depassees, rognees, perdus, entites, pire


def afficher(une, index):
    et = f"[{index:3d}]"
    print(f"{et} mots      : " + " | ".join(une["mots"]))
    print(f"{et} sous-mots : " + " | ".join(une["sous_mots"]))
    print(f"{et} labels    : " + " | ".join(str(v) for v in une["labels"]))
    print(f"{et} par mot   : " + " | ".join(une["etiquettes_mot"]))


def controler(une):
    """Assertions sur une phrase : longueur, legalite, reconstruction mot par mot exacte."""
    assert len(une["etiquettes_mot"]) == len(une["mots"]), "une etiquette par mot, pas plus"
    assert len(une["labels"]) == len(une["ids"]), "une etiquette par sous-mot, pas plus"
    for v in une["labels"]:
        assert v == IGNORE or 0 <= v < len(LABELS), f"etiquette sous-mot hors bornes : {v}"
    gardes = [w for w in range(len(une["mots"])) if une["positions"][w] >= 0]
    assert sum(1 for v in une["labels"] if v != IGNORE) == len(gardes), \
        "un seul sous-mot doit porter l'etiquette d'un mot"
    reconstruit = [LABELS[une["labels"][une["positions"][w]]] for w in gardes]
    assert reconstruit == une["_or"][:len(gardes)], \
        "la reconstruction mot par mot ne rend pas les etiquettes d'origine"
    for w in range(len(une["mots"])):
        if une["positions"][w] < 0:
            assert une["etiquettes_mot"][w] == ROGNE, "un mot rogne doit porter O"
    assert len(gardes) + une["mots_rognes"] == len(une["mots"]), "comptage des rognes faux"
    return len(gardes)


def tests_alignement(jeu, tok, subset, graine, n=AFFICHEES):
    """Affiche et verifie n phrases tirees au hasard dans subset phrases du train."""
    fin = len(jeu["train"]) if subset in (0, None) else min(subset, len(jeu["train"]))
    indices = sorted(random.Random(graine).sample(range(fin), min(n, fin)))
    bloc = {"tokens": [jeu["train"][i][COLONNE_MOTS] for i in indices],
            "ner_tags": [jeu["train"][i][COLONNE_ETIQUETTES] for i in indices]}
    enc = encoder(bloc, tok)
    print(f"\n-- {len(indices)} phrases verifiees au hasard "
          f"(graine {graine}, tirees parmi {fin} phrases du train) --")
    rognees = 0
    for j, i in enumerate(indices):
        une = aligner(bloc[COLONNE_MOTS][j], bloc[COLONNE_ETIQUETTES][j], enc, j, tok)
        une["_or"] = [NOMS[v] for v in bloc["ner_tags"][j]]
        controler(une)
        rognees += bool(une["mots_rognes"])
        afficher(une, i)
    print(f"[alignement] {len(indices)}/{len(indices)} reconstructions identiques aux "
          f"etiquettes d'origine, {rognees} phrase(s) comportaient des mots rognes")
    return len(indices), rognees


def test_troncature(jeu, tok, pire):
    """La phrase la plus mitroree du train : les mots rognes portent O et sont comptes."""
    n, index, _ = pire
    if index < 0:
        print("\n-- test de troncature : aucune phrase ne depasse la limite, test sans objet --")
        return None
    mots = jeu["train"][index][COLONNE_MOTS]
    etq = jeu["train"][index][COLONNE_ETIQUETTES]
    enc = encoder({"tokens": [mots], "ner_tags": [etq]}, tok)
    une = aligner(mots, etq, enc, 0, tok)
    une["_or"] = [NOMS[v] for v in etq]
    controler(une)
    avant = len(tok(mots, is_split_into_words=True, add_special_tokens=True)["input_ids"])
    rognes = [w for w in range(len(mots)) if une["positions"][w] < 0]
    detruites = [w for w in rognes if NOMS[etq[w]] != ROGNE]
    print(f"\n-- test de troncature : phrase {index} du train, {len(mots)} mots, "
          f"{avant} sous-mots avant, {len(une['ids'])} apres (limite {MAX_LEN}) --")
    print("  mots gardes   : " + " | ".join(mots[:6]) + " ...")
    print("  sous-mots gardes : " + " | ".join(une["sous_mots"][:8]) + " ...")
    print("  labels gardes : " + " | ".join(str(v) for v in une["labels"][:8]) + " ...")
    print("  premiers mots rognes : " + " | ".join(mots[w] for w in rognes[:8])
          + f" ... ({len(rognes)} au total)")
    print("  etiquette de ces mots : " + " | ".join(une["etiquettes_mot"][w] for w in rognes[:8])
          + f" ... ({une['etiquettes_mot'].count(ROGNE)} O au total, "
          f"{sum(1 for v in etq if NOMS[v] == ROGNE)} deja O avant troncature)")
    print(f"  compte journalise : {len(rognes)} mots rognes sur {len(mots)}, dont "
          f"{len(detruites)} portaient une entite : "
          + (" | ".join(f"{mots[w]} ({NOMS[etq[w]]} -> O)" for w in detruites) or "aucune"))
    assert avant > MAX_LEN, "la phrase testee ne depasse pas la limite"
    assert len(une["ids"]) == MAX_LEN, "la fenetre ne fait pas 128 sous-mots"
    assert une["mots_rognes"] == n == len(rognes), "le comptage des mots rognes est faux"
    assert rognes == list(range(len(mots) - n, len(mots))), \
        "les mots conserves ne sont pas le debut de la phrase"
    assert all(une["etiquettes_mot"][w] == ROGNE for w in rognes), \
        "un mot rogne ne recoit pas O"
    return {"index": index, "mots": len(mots), "avant": avant, "apres": len(une["ids"]),
            "rognes": n, "entites": len(detruites)}


def ecrire_journal(stats, test, chemin=JOURNAL):
    """Range les compteurs dans le depot : la preuve se relit sans relancer le calcul."""
    entete = ("split        phrases  >128_sm  mot_perdu  mots_perdus  etiquettes_detruites  %_phrases")
    barres = "-" * len(entete)
    lignes = [f"# prepare.py lance le {time.strftime('%d/%m/%Y a %H:%M')}",
              f"# commande : python prepare.py --subset {stats['subset']} --graine {stats['graine']}",
              f"# tokenizer : CamembertTokenizer is_fast=True, fenetre de {MAX_LEN} sous-mots",
              "",
              f">128_sm = phrases comptant plus de {MAX_LEN} sous-mots avant troncature.",
              "mot_perdu = phrases ou au moins un mot entier disparait de la fenetre.",
              "etiquettes_detruites = parmi ces mots, ceux qui portaient B- ou I- : le cout",
              "reel de la fenetre, qui se payera en faux negatifs au F1 d'entites.",
              "", entete, barres]
    for split in ATTENDUS:
        total, dep, rogn, perdus, etq, _ = stats["troncatures"][split]
        lignes.append(f"{split:11s} {total:7d} {dep:8d} {rogn:10d} {perdus:11d} {etq:21d}  "
                      f"{100 * rogn / total:8.3f}")
    v = stats["troncatures"]
    t = sum(s[0] for s in v.values())
    x = sum(s[1] for s in v.values())
    p = sum(s[2] for s in v.values())
    m = sum(s[3] for s in v.values())
    e = sum(s[4] for s in v.values())
    lignes += [barres,
               f"total       {t:7d} {x:8d} {p:10d} {m:11d} {e:21d}  {100 * p / t:8.3f}",
               "",
               f"controle croise train : prepare.py compte {v['train'][1]} phrases au-dessus de "
               f"{MAX_LEN} sous-mots, eda.py en annoncait {CONTROLE_EDA} "
               f"(resultats/chiffres_corpus.txt) -> {'identique' if v['train'][1] == CONTROLE_EDA else 'ECART A EXPLIQUER'}",
               f"alignement : {stats['n_test']} phrases tirees au hasard (graine {stats['graine']}), "
               f"reconstruites mot par mot puis comparees aux etiquettes d'origine : "
               f"{stats['n_test']}/{stats['n_test']} identiques",
               "regle : etiquette sur le premier sous-mot du mot, -100 sur les autres, sur <s> et </s>",
               "un mot perdu recoit O au niveau mot ; il reste dans le calcul du score",
               "consequence pour V1, V2, V3 : les phrases rognees produiront des entites manquantes",
               "aucun modele lance ici : ce fichier contient des compteurs, pas des resultats"]
    if test:
        lignes += ["", "phrase la plus amputee du train :",
                   f"  index {test['index']} : {test['mots']} mots, {test['avant']} sous-mots avant, "
                   f"{test['apres']} apres, {test['rognes']} mots passes a O, "
                   f"{test['entites']} etiquette(s) d'entite detruite(s)"]
    chemin.parent.mkdir(exist_ok=True)
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[journal] ecrit {chemin} ({chemin.stat().st_size} octets)")
    for ligne in lignes[4:]:
        print("  " + ligne)


def tester_lots(jeu, tok, n=50):
    """Prouve le tri par longueur et le padding dynamique sur un petit echantillon."""
    bloc = {"tokens": [jeu["train"][i][COLONNE_MOTS] for i in range(n)],
            "ner_tags": [jeu["train"][i][COLONNE_ETIQUETTES] for i in range(n)]}
    enc = encoder(bloc, tok)
    exemples = [aligner(bloc[COLONNE_MOTS][i], bloc[COLONNE_ETIQUETTES][i], enc, i, tok)
                for i in range(n)]
    ordre = tri_par_longueur([len(e["ids"]) for e in exemples])
    premier_lot = [exemples[i] for i in ordre[:8]]
    lot = collation_batch(premier_lot, tok.pad_token_id)
    largeurs = [len(e["ids"]) for e in premier_lot]
    bourrure = lot["input_ids"].numel() - sum(largeurs)
    toutes = [len(e["ids"]) for e in exemples]

    def cases(ordre):
        return sum(len(ordre[d:d + 8]) * max(toutes[i] for i in ordre[d:d + 8])
                   for d in range(0, len(ordre), 8))

    avant_tri, apres_tri = cases(list(range(n))), cases(ordre)
    print(f"\n[lots] tri par longueur : premier lot de 8 phrases -> {largeurs} sous-mots, "
          f"tenseur {tuple(lot['input_ids'].shape)}")
    print(f"[lots] padding dynamique : {bourrure} cases de bourrure sur {lot['input_ids'].numel()} "
          f"({100 * bourrure / lot['input_ids'].numel():.1f} %), labels -100 presents = "
          f"{bool((lot['labels'] == IGNORE).any())}")
    print(f"[lots] {n} phrases en lots de 8 : {avant_tri} cases sans tri, {apres_tri} avec le tri "
          f"par longueur, soit {100 * (avant_tri - apres_tri) / avant_tri:.1f} % de calcul en moins")
    assert lot["input_ids"].shape == lot["labels"].shape == lot["attention_mask"].shape
    assert lot["attention_mask"].sum().item() == sum(largeurs), "masque different des tailles reelles"
    assert largeurs == sorted(largeurs, reverse=True), "le tri n'est pas decroissant"
    assert apres_tri <= avant_tri, "trier par longueur ne devrait pas augmenter le padding"


def principal():
    ap = argparse.ArgumentParser(description="Prepare les sequences et compte les troncatures.")
    ap.add_argument("--subset", type=int, required=True,
                    help="phrases du train utilisees pour tirer les 20 tests ; 0 = tout le train")
    ap.add_argument("--graine", type=int, default=GRAINE_DEFAUT)
    ap.add_argument("--sortie", type=Path, default=JOURNAL,
                    help="fichier ou ranger les compteurs de troncature")
    args = ap.parse_args()

    egrainer(args.graine)
    t0 = time.time()
    tok = tokenizer_rapide()
    jeu = charger()
    verifier_effectifs(jeu)

    stats = {"graine": args.graine, "subset": args.subset, "troncatures": {}}
    for split in ATTENDUS:
        stats["troncatures"][split] = compter_troncatures(jeu, tok, split)

    stats["n_test"] = tests_alignement(jeu, tok, args.subset, args.graine)[0]
    test = test_troncature(jeu, tok, stats["troncatures"]["train"][5])
    ecrire_journal(stats, test, args.sortie)
    tester_lots(jeu, tok)
    print(f"\n[prepare] termine en {time.time() - t0:.1f} s : effectifs revaleurs, alignement "
          f"verifie, troncatures comptees, lots tests. Aucun modele lance, aucun score.")


if __name__ == "__main__":
    principal()
