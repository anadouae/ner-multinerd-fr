"""Controle IOB2 : aucune transition invalide, le critere du plan pour V3.

`eval.py` mesure un F1 avec seqeval en mode strict : une sequence mal enchainee
n'y coute qu'un point de score, elle n'est jamais signalee. Le plan de
realisation fait de « aucune transition invalide » le critere de reussite de V3,
parce que la couche CRF est justement censee les rendre impossibles : Viterbi ne
parcourt que des transitions autorisees. Ce fichier rend ce critere verifiable sur
n'importe quel fichier de predictions.

Une transition est invalide quand une etiquette `I-X` apparait en debut de
sequence, apres un `O`, ou apres un `B-Y` / `I-Y` avec Y different de X. C'est la
definition de IOB2, pas une regle maison.

Usage :  python controler_iob2.py                     (les pred_v*.json presents)
         python controler_iob2.py resultats/pred_v2.json resultats/pred_v3.json

Code de retour : 0 si aucune prediction ne porte de transition invalide, 1 sinon.
Le gold est controle aussi : s'il en contient, le corpus lui-meme a une annotation
douteuse, et c'est un exemple a citer dans la phase 6.
"""

import glob
import json
import sys
from collections import Counter
from pathlib import Path

RESULTATS = Path("resultats")


def transitions_invalides(seq):
    """Renvoie la liste des (position, etiquette, etiquette precedente) fautives."""
    fautes = []
    precedent = "O"
    for i, et in enumerate(seq):
        if et.startswith("I-"):
            type_ = et[2:]
            if precedent == "O" or not precedent.endswith("-" + type_):
                fautes.append((i, et, precedent))
        precedent = et
    return fautes


def controler(chemin):
    phrases = json.loads(Path(chemin).read_text(encoding="utf-8"))
    predites, or_ = [], []
    phrases_touchees = 0
    couples = Counter()
    for p in phrases:
        fautes = transitions_invalides(p["pred"])
        predites += fautes
        or_ += transitions_invalides(p["gold"])
        if fautes:
            phrases_touchees += 1
            for _, et, avant in fautes:
                couples[f"{avant} -> {et}"] += 1

    print(f"\n=== {Path(chemin).name} : {len(phrases)} phrases ===")
    print(f"predictions : {len(predites)} transitions invalides "
          f"dans {phrases_touchees} phrases "
          f"({100.0 * phrases_touchees / max(len(phrases), 1):.2f} %)")
    print(f"gold        : {len(or_)} transitions invalides")
    for couple, n in couples.most_common(8):
        print(f"   {couple:24s} {n}")
    if exemples := [p for p in phrases if transitions_invalides(p["pred"])][:3]:
        print("   exemples :")
        for p in exemples:
            fautes = transitions_invalides(p["pred"])
            i, et, avant = fautes[0]
            mots = p.get("mots") or p.get("tokens")
            debut, fin = max(0, i - 3), min(len(mots), i + 3)
            print(f"      mot {i} « {mots[i]} » : {avant} -> {et} | "
                  f"contexte « {' '.join(mots[debut:fin])} »")
    verdict = "CRITERE ATTEINT : aucune transition invalide" if not predites else \
        "CRITERE NON ATTEINT : la chaine n'est pas entierement validee par IOB2"
    print(f"   {verdict}")
    return len(predites)


def principal(argv):
    cibles = [Path(a) for a in argv[1:]]
    if not cibles:
        cibles = sorted(Path(p) for p in glob.glob(str(RESULTATS / "pred_v*.json")))
    if not cibles:
        print("ARRET : aucun fichier de predictions. Passe un chemin, ou lance "
              "d'abord un essai qui ecrit resultats/pred_v*.json.")
        return 2
    manquants = [str(c) for c in cibles if not c.exists()]
    if manquants:
        print("ARRET : fichiers absents ->", ", ".join(manquants))
        return 2

    total = sum(controler(c) for c in cibles)
    print(f"\ntotal : {total} transitions invalides sur {len(cibles)} fichier(s)")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(principal(sys.argv))
