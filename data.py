"""Chargement du corpus fr et alignement des etiquettes sur les sous-mots.

Regle : quand le tokenizer coupe un mot en plusieurs morceaux, seul le premier
morceau garde l'etiquette. Les suivants recoivent -100, la valeur que la
fonction de perte ignore.

Avant la premiere execution, lancer `python data.py` : le script affiche les
tailles reelles des paquets et les colonnes (`tokens`, `ner_tags`, `lang`).
"""

from functools import partial

from datasets import load_dataset

REVUE = "2814b78e7af4b5a1f1886fe7ad49632de4d9dd25"
BASE = f"https://huggingface.co/datasets/Babelscape/multinerd/resolve/{REVUE}"
# Le jeu HF n'expose qu'une config "default" (les 10 langues) : le fr se prend
# par fichier, pas par nom de config. L'adresse est figee sur une revue, pas sur
# "main" : sinon deux PC peuvent telecharger deux versions differentes du fichier.
FICHIERS = {
    "train": f"{BASE}/train/train_fr.jsonl",
    "validation": f"{BASE}/val/val_fr.jsonl",
    "test": f"{BASE}/test/test_fr.jsonl",
}
COLONNE_MOTS = "tokens"
COLONNE_ETIQUETTES = "ner_tags"
MODELE = "almanach/camembert-base"
MAX_LEN = 128
IGNORE = -100
LIMITE = 500  # mise au point sur le PC ; passer a None pour tout le corpus


def charger():
    return load_dataset("json", data_files=FICHIERS)


def charger_sans_test():
    """Charge seulement le train et la validation. Le fichier de test n'est pas ouvert."""
    return load_dataset("json", data_files={
        "train": FICHIERS["train"],
        "validation": FICHIERS["validation"],
    })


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
