# Ordre impose par la carte du jeu HF (Babelscape/multinerd) : ner_tags est un
# entier 0..30 et 1-2 = PER, 3-4 = ORG, 5-6 = LOC. Un autre ordre deplace les
# etiquettes sans lever d'erreur.
TYPES = [
    "PER", "ORG", "LOC", "ANIM", "BIO", "CEL", "DIS", "EVE",
    "FOOD", "INST", "MEDIA", "MYTH", "PLANT", "TIME", "VEHI",
]


def construire():
    etiquettes = ["O"]
    for type_ in TYPES:
        etiquettes += [f"B-{type_}", f"I-{type_}"]
    return etiquettes


LABELS = construire()
INDEX = {nom: i for i, nom in enumerate(LABELS)}
NOMS = LABELS


def verifier():
    """Compare nos 31 noms aux entiers reellement livres dans le jeu."""
    from data import COLONNE_ETIQUETTES, charger

    jeu = charger()
    echantillon = jeu["train"].select(range(2000))
    reels = sorted({v for seq in echantillon[COLONNE_ETIQUETTES] for v in seq})
    print("attendu dans labels.py :", len(LABELS), "etiquettes")
    print("present dans le jeu    :", len(reels), "entiers", reels[0], "a", reels[-1])
    inconnus = [v for v in reels if v >= len(LABELS)]
    if inconnus:
        print("ECART -> entiers sans nom :", inconnus)
    else:
        absents = [LABELS[v] for v in range(len(LABELS)) if v not in reels]
        print("OK : chaque entier du jeu a un nom dans labels.py")
        if absents:
            print("absents de l'echantillon (types rares) :", absents)
    return reels


if __name__ == "__main__":
    verifier()
