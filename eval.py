"""Evaluation : seqeval + tableau d'erreurs.

Aymen lance ce fichier et remplit resultats/erreurs.csv. Il ne modifie pas le
code : les predictions viennent de baseline.py ou d'un essai de fine-tuning.

Usage :  python eval.py            (lit resultats/baseline_preds.json)
         python eval.py chemin.json
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from seqeval.metrics import classification_report
from seqeval.scheme import IOB2

PREDS = Path("resultats/baseline_preds.json")
SORTIE = Path("resultats/erreurs.csv")


def entites(seq):
    spans = []
    debut = None
    type_ = None
    for i, et in enumerate(seq):
        if et.startswith("B-"):
            if debut is not None:
                spans.append((debut, i, type_))
            debut, type_ = i, et[2:]
        elif not et.startswith("I-"):
            if debut is not None:
                spans.append((debut, i, type_))
            debut, type_ = None, None
    if debut is not None:
        spans.append((debut, len(seq), type_))
    return spans


def familles(gold, pred, mots):
    lignes = []
    attendues, predites = entites(gold), entites(pred)
    for (d1, f1, t1) in attendues:
        trouvee = next(((d2, f2, t2) for (d2, f2, t2) in predites if d1 < f2 and d2 < f1), None)
        if trouvee is None:
            for i in range(d1, f1):
                lignes.append([mots[i], t1, "RIEN", "entite manquee"])
        elif trouvee[2] != t1:
            for i in range(d1, f1):
                lignes.append([mots[i], t1, trouvee[2], "mauvais type"])
        elif (trouvee[0], trouvee[1]) != (d1, f1):
            for i in range(d1, f1):
                lignes.append([mots[i], t1, t1, "frontiere"])
    for (d2, f2, t2) in predites:
        if not any(d1 < f2 and d2 < f1 for (d1, f1, _) in attendues):
            for i in range(d2, f2):
                lignes.append([mots[i], "RIEN", t2, "fausse alerte"])
    return lignes


def principal(chemin=PREDS):
    phrases = json.loads(Path(chemin).read_text(encoding="utf-8"))
    reel = [p["gold"] for p in phrases]
    prediction = [p["pred"] for p in phrases]

    print(classification_report(reel, prediction, mode="strict", scheme=IOB2, digits=3))

    lignes = []
    for p in phrases:
        lignes += familles(p["gold"], p["pred"], p["mots"])

    SORTIE.parent.mkdir(exist_ok=True)
    with SORTIE.open("w", newline="", encoding="utf-8") as fichier:
        ecrivain = csv.writer(fichier)
        ecrivain.writerow(["mot", "attendu", "predit", "famille"])
        ecrivain.writerows(lignes)

    print("familles d'erreurs :", Counter(l[3] for l in lignes).most_common())
    print(SORTIE, ":", len(lignes), "lignes a classer a la main")


if __name__ == "__main__":
    principal(Path(sys.argv[1]) if len(sys.argv) > 1 else PREDS)
