"""Compte les entites par type dans chacun des trois paquets du corpus fr.

Les noms d'etiquettes viennent de labels.py, la revue du corpus et les noms de
fichiers de data.py : rien n'est recopie a la main, et le chemin du cache se
construit avec os.path.join, donc le script tourne aussi sous Linux (Colab),
contrairement a l'ancienne version qui collait un chemin Windows.

Le script ne se contente pas d'afficher : il termine par un controle croise,
chaque nombre affiche etant compare a resultats/chiffres_corpus.txt, la
reference ecrite le 12/12. En cas d'ecart il sort en erreur au lieu de publier
un chiffre different de celui du dossier.

Lancer `python compter_types.py` depuis la racine du depot.
"""

import json
import os
from collections import Counter

from data import COLONNE_ETIQUETTES, FICHIERS, REVUE
from labels import NOMS, TYPES

RACINE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.path.join(RACINE, "resultats", "chiffres_corpus.txt")
# (nom affiche dans la reference, cle utilisee dans FICHIERS par data.py)
PAQUETS = (("train", "train"), ("val", "validation"), ("test", "test"))
PAQUETS_AFFICHES = tuple(nom for nom, _ in PAQUETS)
REPERE = f"/resolve/{REVUE}/"

CACHE = os.environ.get("HF_HUB_CACHE") or os.path.join(
    os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache")),
    "huggingface",
    "hub",
)


def chemin_local(paquet):
    """Retrouve le fichier deja telecharge que data.py chargerait pour ce paquet."""
    relatif = FICHIERS[paquet].split(REPERE)[-1]
    return os.path.join(
        CACHE, "datasets--Babelscape--multinerd", "snapshots", REVUE,
        *relatif.split("/"),
    )


def compter(paquet):
    """Parcourt le jsonl et renvoie (phrases, entites, compte par type)."""
    fichier = chemin_local(paquet)
    if not os.path.exists(fichier):
        raise SystemExit(
            f"fichier introuvable dans le cache : {fichier}\n"
            "Lance d'abord `python data.py` : il telecharge le corpus, puis relance."
        )
    par_type = Counter()
    phrases = 0
    with open(fichier, encoding="utf-8") as flux:
        for ligne in flux:
            etiquettes = json.loads(ligne)[COLONNE_ETIQUETTES]
            phrases += 1
            for indice in etiquettes:
                nom = NOMS[indice]
                if nom.startswith("B-"):
                    par_type[nom[2:]] += 1
    return phrases, sum(par_type.values()), dict(par_type)


def afficher(paquet, phrases, entites, par_type):
    """Affiche le bloc attendu dans resultats/chiffres_corpus.txt, ordre croissant."""
    ordre = sorted(TYPES, key=lambda type_: par_type.get(type_, 0))
    print(f"{paquet} : {phrases} phrases, {entites} entites")
    print("   " + " | ".join(f"{type_} {par_type.get(type_, 0)}" for type_ in ordre))


def lire_reference():
    """Releve les mêmes nombres dans chiffres_corpus.txt (bloc des types)."""
    if not os.path.exists(REFERENCE):
        raise SystemExit(f"reference absente : {REFERENCE}")
    with open(REFERENCE, encoding="utf-8") as flux:
        lignes = [ligne.rstrip("\n") for ligne in flux]
    reference = {}
    for i, ligne in enumerate(lignes):
        tete, _, queue = ligne.partition(" : ")
        if tete not in PAQUETS_AFFICHES or "entites" not in ligne:
            continue
        tete_de_ligne = lignes[i + 1]
        par_type = {}
        for morceau in tete_de_ligne.split("|"):
            nom, _, valeur = morceau.strip().rpartition(" ")
            par_type[nom] = int(valeur)
        reference[tete] = (
            int(queue.split(" phrases")[0]),
            int(queue.rsplit(",", 1)[-1].split(" entites")[0]),
            par_type,
        )
    return reference


def controler(paquet, phrases, entites, par_type, reference):
    """Sort en erreur des qu'un nombre affiche differe de la reference."""
    attendu = reference.get(paquet)
    if attendu is None:
        raise SystemExit(f"controle impossible : {paquet} absent de la reference")
    ref_phrases, ref_entites, ref_types = attendu
    ecarts = []
    if ref_phrases != phrases:
        ecarts.append(f"phrases : reference {ref_phrases}, calcul {phrases}")
    if ref_entites != entites:
        ecarts.append(f"entites : reference {ref_entites}, calcul {entites}")
    for type_ in TYPES:
        if ref_types.get(type_, 0) != par_type.get(type_, 0):
            ecarts.append(f"{type_} : reference {ref_types.get(type_, 0)}, "
                          f"calcul {par_type.get(type_, 0)}")
    if ecarts:
        raise SystemExit("ECART avec la reference :\n  " + "\n  ".join(ecarts))
    return 2 + len(TYPES)


def principal():
    print(f"cache : {chemin_local('train')}")
    reference = lire_reference()
    compares = 0
    for nom, cle in PAQUETS:
        phrases, entites, par_type = compter(cle)
        afficher(nom, phrases, entites, par_type)
        compares += controler(nom, phrases, entites, par_type, reference)
    print(f"controle croise avec {os.path.relpath(REFERENCE, RACINE)} : "
          f"les {compares} nombres affiches sont identiques a la reference")


if __name__ == "__main__":
    principal()
