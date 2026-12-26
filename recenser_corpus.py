"""Recalc les compteurs du corpus fr : chiffres_corpus.txt et troncatures.txt.

Aucun modele n'est lance, aucun score n'est affiche. Le script relit les trois
paquets de la revue figee dans data.py et reecrit les deux journaux que le
rapport cite, avec la provenance en entete de chaque fichier.

Source des phrases : un dossier local si --data-dir (ou NER_DATA_DIR) est donne,
sinon les adresses figees de data.py. Le format attendu est celui du depot
MultiNERD : data/train/train_fr.jsonl, data/val/val_fr.jsonl, data/test/test_fr.jsonl.

Usage :
    python recenser_corpus.py
    python recenser_corpus.py --data-dir E:/ner_zip_aymane_build/data
"""

import argparse
import os
import re
import statistics
import time
import unicodedata
from collections import Counter
from pathlib import Path

from datasets import load_dataset

import eda
import prepare
from data import COLONNE_ETIQUETTES, COLONNE_MOTS, MAX_LEN, MODELE, REVUE
from labels import LABELS, NOMS, TYPES

CIBLES = {"train": 140880, "validation": 17610, "test": 17695}
FICHIERS_LOCAUX = {"train": "train/train_fr.jsonl", "validation": "val/val_fr.jsonl",
                   "test": "test/test_fr.jsonl"}
CHIFFRES = Path("resultats/chiffres_corpus.txt")
ANNEE = re.compile(r"^\d{4}$")
JOUR = re.compile(r"^\d{1,2}$")
MOIS = ("janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout",
        "septembre", "octobre", "novembre", "decembre")


def charger_corpus(data_dir):
    if data_dir:
        racine = Path(data_dir)
        adresses = {nom: str(racine / relatif) for nom, relatif in FICHIERS_LOCAUX.items()}
        for nom, chemin in adresses.items():
            if not os.path.exists(chemin):
                raise SystemExit(f"ARRET : paquet {nom} introuvable : {chemin}")
        print(f"[source] dossiers locaux : {racine}")
    else:
        from data import FICHIERS as adresses
        print("[source] adresses figees de data.py")
    jeu = load_dataset("json", data_files=adresses)
    if set(CIBLES) - set(jeu):
        raise SystemExit(f"ARRET : paquets charges {sorted(jeu)}, attendus {sorted(CIBLES)}")
    for split, attendu in CIBLES.items():
        if len(jeu[split]) != attendu:
            raise SystemExit(f"ARRET : {split} = {len(jeu[split])} phrases, attendu {attendu}")
    return jeu


def _compter_depuis(jeu_split):
    types = Counter()
    longueurs = []
    tokens_o = 0
    tokens_total = 0
    sans_entite = 0
    for seq in jeu_split[COLONNE_ETIQUETTES]:
        longueurs.append(len(seq))
        une_entite = False
        for v in seq:
            nom = NOMS[v]
            tokens_total += 1
            if nom == "O":
                tokens_o += 1
            else:
                une_entite = True
                if nom.startswith("B-"):
                    types[nom[2:]] += 1
        if not une_entite:
            sans_entite += 1
    return types, longueurs, tokens_o, tokens_total, sans_entite


def annees(jeu_split):
    """Mots de quatre chiffres entre 1000 et 2099 : etiquete TIME ou laisse O."""
    vus = Counter()
    for mots, etq in zip(jeu_split[COLONNE_MOTS], jeu_split[COLONNE_ETIQUETTES]):
        for mot, v in zip(mots, etq):
            if ANNEE.match(mot) and 1000 <= int(mot) <= 2099:
                vus[NOMS[v]] += 1
                vus["total"] += 1
    return vus


def sans_accent(mot):
    """Minuscules sans diacritiques : « Février » et « février » comptent pareil."""
    normalise = unicodedata.normalize("NFD", mot.lower())
    return "".join(c for c in normalise if unicodedata.category(c) != "Mn")


def dates_combles(jeu_split):
    """Suites « jour mois annee » : total releve, et celles entierement en O.

    Definition reprise du controle du 22/12 consigne dans README.md : trois mots
    consecutifs, un chiffre de un ou deux chiffres entre 1 et 31, un nom de mois
    en minuscules, un chiffre de quatre chiffres.
    """
    totalement_o = 0
    total = 0
    for mots, etq in zip(jeu_split[COLONNE_MOTS], jeu_split[COLONNE_ETIQUETTES]):
        bas = [sans_accent(m) for m in mots]
        for i in range(1, len(bas) - 1):
            if bas[i] not in MOIS or not ANNEE.match(bas[i + 1]):
                continue
            if not (JOUR.match(bas[i - 1]) and 1 <= int(bas[i - 1]) <= 31):
                continue
            total += 1
            if all(NOMS[v] == "O" for v in etq[i - 1:i + 2]):
                totalement_o += 1
    return total, totalement_o


def longueurs_sous_mots(mots, tok, lot=2000):
    """Longueurs apres decoupage CamemBERT, <s> et </s> compris, par lots de 2000."""
    longueurs = []
    for d in range(0, len(mots), lot):
        enc = tok(mots[d:d + lot], is_split_into_words=True, add_special_tokens=True)
        longueurs += [len(v) for v in enc["input_ids"]]
    return longueurs


def ecrire_chiffres(jeu, tok, chemin=CHIFFRES):
    t0 = time.time()
    lignes = [f"# recenser_corpus.py lance le {time.strftime('%d/%m/%Y a %H:%M')}",
              f"# revue du corpus : {REVUE}",
              f"# tokenizer : {MODELE}, fenetre de {MAX_LEN} sous-mots",
              "# compteurs seuls : aucun modele lance, aucun score dans ce fichier",
              "# relire avec python compter_types.py (controle croise des 51 nombres)"]
    for nom, cle in (("train", "train"), ("val", "validation"), ("test", "test")):
        types, longueurs, tokens_o, tokens_total, sans = _compter_depuis(jeu[cle])
        triees = sorted(longueurs)
        ordre = sorted(TYPES, key=lambda type_: types.get(type_, 0))
        lignes += ["", f"{nom} : {len(jeu[cle])} phrases, {sum(types.values())} entites",
                   "   " + " | ".join(f"{type_} {types.get(type_, 0)}" for type_ in ordre)]
        lignes += [
            f"   part de PER + LOC : "
            f"{100 * (types['PER'] + types['LOC']) / sum(types.values()):.2f} %",
            f"   tokens sans entite : {100 * tokens_o / tokens_total:.2f} %",
            f"   phrases sans entite : {sans}",
            f"   I-X mal places : {eda.controles({'train': jeu[cle]}, LABELS)}",
            f"   longueurs en mots : moyenne {statistics.mean(longueurs):.1f}, "
            f"95 % en dessous de {triees[int(0.95 * len(triees))]}, maximum {max(longueurs)}",
            f"   phrases de plus de {MAX_LEN} mots : {sum(1 for v in longueurs if v > MAX_LEN)}",
        ]
        decoupees = longueurs_sous_mots([list(m) for m in jeu[cle][COLONNE_MOTS]], tok)
        t_sm = sorted(decoupees)
        lignes += [f"   longueurs en sous-mots : moyenne {statistics.mean(decoupees):.1f}, "
                   f"95 % en dessous de {t_sm[int(0.95 * len(t_sm))]}, maximum {max(decoupees)}",
                   f"   phrases de plus de {MAX_LEN} sous-mots : "
                   f"{sum(1 for v in decoupees if v > MAX_LEN)}"]
        if cle != "test":
            an = annees(jeu[cle])
            nb, o = dates_combles(jeu[cle])
            temps = an.get("B-TIME", 0) + an.get("I-TIME", 0)
            lignes += [f"   annees 1000-2099 : {an['total']} vues, {an.get('O', 0)} en O, "
                       f"{temps} en TIME",
                       f"   dates jour mois annee : {nb} relevees, {o} entierement en O"]

    chemin.parent.mkdir(exist_ok=True)
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8", newline="\n")
    print(f"[chiffres] ecrit {chemin} ({chemin.stat().st_size} octets) en {time.time() - t0:.1f} s")


def principal():
    ap = argparse.ArgumentParser(description="Recalc les compteurs du corpus fr.")
    ap.add_argument("--data-dir", default=os.environ.get("NER_DATA_DIR"))
    ap.add_argument("--graine", type=int, default=prepare.GRAINE_DEFAUT)
    args = ap.parse_args()

    tok = prepare.tokenizer_rapide()
    jeu = charger_corpus(args.data_dir)
    prepare.verifier_effectifs(jeu)
    ecrire_chiffres(jeu, tok)

    stats = {"graine": args.graine, "subset": 0, "troncatures": {}}
    for split in prepare.ATTENDUS:
        stats["troncatures"][split] = prepare.compter_troncatures(jeu, tok, split)
    stats["n_test"] = prepare.tests_alignement(jeu, tok, 0, args.graine)[0]
    pire = stats["troncatures"]["train"][5]
    test = prepare.test_troncature(jeu, tok, pire)
    prepare.ecrire_journal(stats, test)
    print("\n[recenser] deux journaux ecrits dans resultats/ : chiffres_corpus.txt, "
          "troncatures.txt. Relancer `python compter_types.py` pour le controle croise.")


if __name__ == "__main__":
    principal()
