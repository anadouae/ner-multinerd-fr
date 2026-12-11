TYPES = [
    "PER", "LOC", "ORG", "TIME", "ANIM", "MEDIA", "EVE", "PLANT",
    "DIS", "FOOD", "CEL", "MYTH", "INST", "VEHI", "BIO",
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
    """Compare nos 31 noms aux noms reellement livres dans le jeu de donnees."""
    from datasets import load_dataset

    jeu = load_dataset("Babelscape/multinerd", "fr")
    colonne = "ner_tags" if "ner_tags" in jeu["train"].features else "labels"
    reel = list(jeu["train"].features[colonne].feature.names)
    print("attendu dans labels.py :", len(LABELS))
    print("present dans le jeu    :", len(reel))
    inconnues = [n for n in reel if n not in INDEX]
    if inconnues:
        print("NOMS DIFFERENTS -> corriger TYPES avec :", inconnues)
    else:
        print("OK : chaque nom du jeu existe dans labels.py")
    return reel


if __name__ == "__main__":
    verifier()
