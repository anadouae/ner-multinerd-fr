"""Contrôle d'intégrité du corpus fr : empreintes, doublons, recouvrements.

Le script relit les trois paquets de la revue figee dans data.py, calcule une
empreinte SHA-256 pour chacun, puis compte ce qui peut fausser une note :
lignes repetees a l'interieur d'un paquet, memes mots etiquetes differemment,
et chevauchement entre le train, la validation et le test.

Aucun modele n'est lance, aucun score n'est affiche. Sortie :
resultats/integrite_corpus.txt, avec la provenance en entete.

Usage :
    python verifier_corpus.py --data-dir E:/ner_zip_aymane_build/data
"""

import argparse
import hashlib
import os
import time
from collections import Counter
from pathlib import Path

from data import COLONNE_ETIQUETTES, COLONNE_MOTS, REVUE
from labels import NOMS
from recenser_corpus import FICHIERS_LOCAUX, charger_corpus

SORTIE = Path("resultats") / "integrite_corpus.txt"
PAQUETS = ("train", "validation", "test")


def empreintes(data_dir):
    """SHA-256 et taille de chaque fichier source, lu par blocs de 1 Mo."""
    resultat = {}
    for nom, relatif in FICHIERS_LOCAUX.items():
        chemin = Path(data_dir) / relatif
        h = hashlib.sha256()
        with open(chemin, "rb") as f:
            for bloc in iter(lambda: f.read(1 << 20), b""):
                h.update(bloc)
        resultat[nom] = (chemin, chemin.stat().st_size, h.hexdigest())
    return resultat


def signature_etiquettes(etq):
    return " ".join(NOMS[v] for v in etq)


def compter_paquets(jeu):
    vus = {}
    for nom in PAQUETS:
        cartes = {}
        compte = Counter()
        conflits = 0
        for mots, etq in zip(jeu[nom][COLONNE_MOTS], jeu[nom][COLONNE_ETIQUETTES]):
            cle = " ".join(list(mots))
            signature = signature_etiquettes(list(etq))
            compte[cle] += 1
            if cle in cartes and cartes[cle] != signature:
                conflits += 1
            cartes[cle] = signature
        vus[nom] = {"phrases": len(jeu[nom]), "uniques": len(compte),
                    "en_trop": sum(c - 1 for c in compte.values() if c > 1),
                    "conflits": conflits, "cartes": cartes}
    return vus


def recouvrements(vus):
    train = set(vus["train"]["cartes"])
    val = set(vus["validation"]["cartes"])
    test = set(vus["test"]["cartes"])
    return {"val_train": len(val & train), "test_train": len(test & train),
            "val_test": len(val & test)}


def principal():
    ap = argparse.ArgumentParser(description="Contrôle d'intégrité du corpus fr.")
    ap.add_argument("--data-dir", default=os.environ.get("NER_DATA_DIR"))
    args = ap.parse_args()
    if not args.data_dir:
        raise SystemExit("ARRET : indiquez --data-dir (ou NER_DATA_DIR) vers les trois .jsonl.")

    t0 = time.time()
    lignes = [f"# verifier_corpus.py lance le {time.strftime('%d/%m/%Y a %H:%M')}",
              f"# revue du corpus : {REVUE}",
              "# integrite seule : aucun modele lance, aucun score dans ce fichier"]

    empreinte = empreintes(args.data_dir)
    for nom in PAQUETS:
        chemin, taille, sha = empreinte[nom]
        lignes.append(f"   {nom:11s} {taille:9d} octets  sha256 {sha}\n"
                      f"   {'':11s} {chemin}")

    jeu = charger_corpus(args.data_dir)
    vus = compter_paquets(jeu)
    lignes += ["", "lignes repetees a l'interieur d'un paquet (mots identiques)"]
    for nom in PAQUETS:
        v = vus[nom]
        lignes.append(f"   {nom:11s} {v['phrases']:7d} phrases, {v['uniques']:7d} sequences "
                      f"differentes, {v['en_trop']:5d} lignes en trop, "
                      f"{v['conflits']:3d} sequences etiquetees differemment")

    rec = recouvrements(vus)
    lignes += ["", "recouvrement entre paquets (sequences de mots identiques)"]
    lignes.append(f"   validation dans le train : {rec['val_train']} sur {vus['validation']['uniques']}")
    lignes.append(f"   test dans le train       : {rec['test_train']} sur {vus['test']['uniques']}")
    lignes.append(f"   validation et test       : {rec['val_test']} sequences communes")

    SORTIE.parent.mkdir(exist_ok=True)
    SORTIE.write_text("\n".join(lignes) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lignes))
    print(f"\n[integrite] ecrit {SORTIE} ({SORTIE.stat().st_size} octets) en {time.time() - t0:.1f} s")


if __name__ == "__main__":
    principal()
