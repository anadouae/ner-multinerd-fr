"""Chargement du corpus fr et alignement des etiquettes sur les sous-mots.

Regle : quand le tokenizer coupe un mot en plusieurs morceaux, seul le premier
morceau garde l'etiquette. Les suivants recoivent -100, la valeur que la
fonction de perte ignore.

Avant la premiere execution, lancer `python data.py` pour afficher les vraies
noms de colonnes, puis ajuster COLONNE_MOTS et COLONNE_ETIQUETTES si besoin.
"""

from functools import partial

from datasets import load_dataset

JEU = "Babelscape/multinerd"
CONFIG = "fr"
COLONNE_MOTS = "tokens"
COLONNE_ETIQUETTES = "ner_tags"
MODELE = "camembert-base"
MAX_LEN = 128
IGNORE = -100
LIMITE = 500  # mise au point sur le PC ; passer a None pour tout le corpus


def charger():
    return load_dataset(JEU, CONFIG)


def inspecter():
    jeu = charger()
    for nom in ("train", "validation", "test"):
        if nom in jeu:
            print(nom, ":", len(jeu[nom]), "phrases")
    print("colonnes :", list(jeu["train"].features))
    print("exemple  :", jeu["train"][0])


def aligner(exemples, tokenizer, max_len=MAX_LEN):
    encode = tokenizer(
        exemples[COLONNE_MOTS],
        truncation=True,
        is_split_into_words=True,
        padding="max_length",
        max_length=max_len,
    )
    etiquettes = []
    for i, seq in enumerate(exemples[COLONNE_ETIQUETTES]):
        ids_mot = encode.word_ids(batch_index=i)
        precedent = None
        ligne = []
        for pos in ids_mot:
            if pos is None:
                ligne.append(IGNORE)
            elif pos != precedent:
                ligne.append(seq[pos])
                precedent = pos
            else:
                ligne.append(IGNORE)
        etiquettes.append(ligne)
    encode["labels"] = etiquettes
    return encode


def preparer(limite=LIMITE, modele=MODELE, max_len=MAX_LEN):
    from transformers import AutoTokenizer

    jeu = charger()
    tokenizer = AutoTokenizer.from_pretrained(modele)
    gardees = [COLONNE_MOTS, COLONNE_ETIQUETTES]
    superflues = [c for c in jeu["train"].features if c not in gardees]
    jeu = jeu.remove_columns(superflues)
    if limite:
        jeu["train"] = jeu["train"].select(range(limite))
    mapage = partial(aligner, tokenizer=tokenizer, max_len=max_len)
    prepare = jeu.map(mapage, batched=True)
    return prepare, tokenizer


if __name__ == "__main__":
    inspecter()
