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
from data import COLONNE_ETIQUETTES, COLONNE_MOTS, MAX_LEN, MODELE, charger
from labels import LABELS
from transformers import AutoTokenizer

FIGURES = Path("figures")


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
                a_une_entite = True
                if nom.startswith("B-"):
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


def sous_mots(jeu):
    """Longueur apres decoupage CamemBERT, <s> et </s> compris.

    La troncature du pipeline se decide sur cette longueur, pas sur le nombre de mots.
    """
    tok = AutoTokenizer.from_pretrained(MODELE, use_fast=True)
    phrases = [" ".join(m) for m in jeu["train"][COLONNE_MOTS]]
    return [len(v) for v in tok(phrases, add_special_tokens=True)["input_ids"]]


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
    print("total :", sum(len(jeu[s]) for s in ("train", "validation", "test") if s in jeu), "phrases")

    noms = LABELS
    types, longueurs, tokens_o, tokens_total, sans = compter(jeu, noms)
    entites = sum(types.values())

    print("\n-- types --")
    for type_, valeur in types.most_common():
        print(f"  {type_:6s} {valeur:8d}  {100 * valeur / entites:5.1f} % des entites")
    print("types presents :", len(types))
    print("PER + LOC :", f"{100 * (types['PER'] + types['LOC']) / entites:.2f} % des entites")

    print("\n-- longueurs en mots --")
    triees = sorted(longueurs)
    print("moyenne :", round(statistics.mean(longueurs), 1))
    print("95 % en dessous de :", triees[int(0.95 * len(triees))])
    print("maximum :", max(longueurs))
    print("au-dela de", MAX_LEN, ":", sum(1 for v in longueurs if v > MAX_LEN))

    decoupees = sous_mots(jeu)
    triees_sm = sorted(decoupees)
    print("\n-- longueurs en sous-mots (camembert) --")
    print("moyenne :", round(statistics.mean(decoupees), 1))
    print("95 % en dessous de :", triees_sm[int(0.95 * len(triees_sm))])
    print("maximum :", max(decoupees))
    print("phrases rognees a", MAX_LEN, ":", sum(1 for v in decoupees if v > MAX_LEN))

    print("\n-- etiquettes --")
    print("tokens sans entite :", f"{100 * tokens_o / tokens_total:.2f} %")
    print("phrases sans entite :", sans)
    print("I-X mal places :", controles(jeu, noms), "(0 attendu)")

    figures(types, longueurs, tokens_o, tokens_total)
    print("\nfigures ecrites dans", FIGURES)


if __name__ == "__main__":
    principal()
