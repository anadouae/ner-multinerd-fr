"""Exploration du corpus : trois chiffres, trois figures.

Aucun modele n'intervient ici. Le but est de connaitre les donnees avant de les
utiliser, et de verifier qu'elles sont bien formees.
"""

import statistics
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset

from data import COLONNE_ETIQUETTES, CONFIG, JEU

FIGURES = Path("figures")


def charger():
    return load_dataset(JEU, CONFIG)


def noms_du_jeu(jeu):
    return list(jeu["train"].features[COLONNE_ETIQUETTES].feature.names)


def compter(jeu, noms):
    types = Counter()
    longueurs = []
    tokens_o = 0
    tokens_total = 0
    phrases_sans_entite = 0
    for seq in jeu["train"][COLONNE_ETIQUETTES]:
        longueurs.append(len(seq))
        a_une_entite = False
        for v in seq:
            nom = noms[v]
            tokens_total += 1
            if nom == "O":
                tokens_o += 1
            else:
                types[nom[2:]] += 1
                a_une_entite = True
        if not a_une_entite:
            phrases_sans_entite += 1
    return types, longueurs, tokens_o, tokens_total, phrases_sans_entite


def controles(jeu, noms):
    """Un I-X ne peut suivre qu'un B-X ou un I-X du meme type."""
    mauvais = 0
    for seq in jeu["train"][COLONNE_ETIQUETTES]:
        precedent = "O"
        for v in seq:
            nom = noms[v]
            if nom.startswith("I-") and precedent not in (f"B-{nom[2:]}", f"I-{nom[2:]}"):
                mauvais += 1
            precedent = nom
    return mauvais


def figures(types, longueurs, tokens_o, tokens_total):
    FIGURES.mkdir(exist_ok=True)

    classement = types.most_common()
    noms = [t for t, _ in classement]
    valeurs = [v for _, v in classement]
    plt.figure(figsize=(8, 5))
    plt.barh(noms[::-1], valeurs[::-1], color="#1F6FEB")
    plt.title("Entites par type (train)")
    plt.tight_layout()
    plt.savefig(FIGURES / "types.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.hist(longueurs, bins=range(0, 130, 4), color="#4FA3F7")
    plt.title("Longueur des phrases en mots")
    plt.tight_layout()
    plt.savefig(FIGURES / "longueurs.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.bar(["sans entite", "avec entite"], [tokens_o, tokens_total - tokens_o],
            color=["#DCEBFA", "#1F6FEB"])
    plt.title("Tokens etiquetes / non etiquetes")
    plt.tight_layout()
    plt.savefig(FIGURES / "equilibre.png", dpi=150)
    plt.close()


def principal():
    jeu = charger()
    for split in ("train", "validation", "test"):
        if split in jeu:
            print(split, ":", len(jeu[split]), "phrases")

    noms = noms_du_jeu(jeu)
    types, longueurs, tokens_o, tokens_total, sans = compter(jeu, noms)
    entites = sum(types.values())

    print("\n-- types --")
    for type_, valeur in types.most_common():
        print(f"  {type_:6s} {valeur:8d}  {100 * valeur / entites:5.1f} % des entites")
    print("types presents :", len(types))

    print("\n-- longueurs --")
    triees = sorted(longueurs)
    print("moyenne :", round(statistics.mean(longueurs), 1))
    print("95 % en dessous de :", triees[int(0.95 * len(triees))])
    print("maximum :", max(longueurs))

    print("\n-- etiquettes --")
    print("tokens sans entite :", f"{100 * tokens_o / tokens_total:.1f} %")
    print("phrases sans entite :", sans)
    print("I-X mal places :", controles(jeu, noms), "(0 attendu)")

    figures(types, longueurs, tokens_o, tokens_total)
    print("\nfigures ecrites dans", FIGURES)


if __name__ == "__main__":
    principal()
