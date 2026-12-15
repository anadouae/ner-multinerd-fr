"""Modele de comparaison V1 : CamemBERT gele + regression logistique.

Le Transformer n'apprend pas : on extrait une representation par mot, seule la
couche logistique est entrainee. Le score obtenu est le niveau a battre.

Version lisible, phrase par phrase. Sur tout le corpus, lancer sur Colab.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from seqeval.metrics import classification_report
from seqeval.scheme import IOB2

from data import COLONNE_ETIQUETTES, COLONNE_MOTS, LIMITE, MAX_LEN, MODELE, preparer


@torch.no_grad()
def vecteurs(exemples, modele, tokenizer, appareil):
    x, y, mots, ids_phrase = [], [], [], []
    for n in range(len(exemples)):
        seq_mots = exemples[n][COLONNE_MOTS]
        seq_etiq = exemples[n][COLONNE_ETIQUETTES]
        encode = tokenizer(seq_mots, is_split_into_words=True,
                           truncation=True, max_length=MAX_LEN)
        entrees = {c: torch.tensor([v]).to(appareil) for c, v in encode.items()}
        cache = modele(**entrees).last_hidden_state[0]
        premier = {}
        for pos, mot in enumerate(encode.word_ids()):
            if mot is not None and mot not in premier:
                premier[mot] = pos
        for mot in sorted(premier):
            if mot >= len(seq_etiq):
                continue
            x.append(cache[premier[mot]].float().cpu().numpy())
            y.append(seq_etiq[mot])
            mots.append(seq_mots[mot])
            ids_phrase.append(n)
    return np.array(x), np.array(y), mots, np.array(ids_phrase)


def grouper(y, preds, mots, ids_phrase, noms):
    phrases = []
    actuel = {"mots": [], "gold": [], "pred": []}
    precedent = None
    for i, num in enumerate(ids_phrase):
        if precedent is not None and int(num) != precedent:
            phrases.append(actuel)
            actuel = {"mots": [], "gold": [], "pred": []}
        actuel["mots"].append(mots[i])
        actuel["gold"].append(noms[int(y[i])])
        actuel["pred"].append(noms[int(preds[i])])
        precedent = int(num)
    if actuel["mots"]:
        phrases.append(actuel)
    return phrases


def principal():
    from transformers import AutoModel, AutoTokenizer

    depart = time.time()
    jeu, tokenizer = preparer(limite=LIMITE)
    noms = list(jeu["train"].features[COLONNE_ETIQUETTES].feature.names)

    modele = AutoModel.from_pretrained(MODELE)
    for parametre in modele.parameters():
        parametre.requires_grad_(False)
    modele.eval()
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    modele.to(appareil)
    print("appareil :", appareil, "| corpus :", len(jeu["train"]), "phrases")

    x_train, y_train, _, _ = vecteurs(jeu["train"], modele, tokenizer, appareil)
    classifieur = LogisticRegression(max_iter=1000, class_weight="balanced")
    classifieur.fit(x_train, y_train)

    x_val, y_val, mots_val, ids_val = vecteurs(jeu["validation"], modele, tokenizer, appareil)
    phrases = grouper(y_val, classifieur.predict(x_val), mots_val, ids_val, noms)

    reel = [p["gold"] for p in phrases]
    prediction = [p["pred"] for p in phrases]
    rapport = classification_report(reel, prediction, output_dict=True,
                                    mode="strict", scheme=IOB2, digits=3)

    reserve = {"accuracy", "macro avg", "weighted avg", "micro avg"}
    sortie = {
        "micro_f1": rapport.get("micro avg", {}).get("f1-score"),
        "macro_f1": rapport.get("macro avg", {}).get("f1-score"),
        "par_type": {k: v.get("f1-score") for k, v in rapport.items() if k not in reserve},
        "mots_entraines": int(len(x_train)),
        "mots_evalues": int(len(x_val)),
        "phrases_evaluees": len(phrases),
        "duree_s": round(time.time() - depart, 1),
        "appareil": appareil,
        "modele": MODELE,
        "max_len": MAX_LEN,
        "graine": 1,
    }

    Path("resultats").mkdir(exist_ok=True)
    Path("resultats/baseline.json").write_text(
        json.dumps(sortie, ensure_ascii=False, indent=2), encoding="utf-8")
    Path("resultats/baseline_preds.json").write_text(
        json.dumps(phrases, ensure_ascii=False), encoding="utf-8")

    print(classification_report(reel, prediction, mode="strict", scheme=IOB2, digits=3))
    print(json.dumps(sortie, ensure_ascii=False, indent=2))
    print("ecrit : resultats/baseline.json et resultats/baseline_preds.json")


if __name__ == "__main__":
    principal()
