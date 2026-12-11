# NER MultiNERD fr — mini-projet Deep Learning GI3

Reconnaissance d'entites nommees en francais : `camembert-base` affine sur le
sous-ensemble francais de MultiNERD, 15 types d'entites, 31 etiquettes.

Module Deep Learning — GI3 — Pr. Y. EL YOUNOUSSI — 2026-2027.
Validation du sujet : 16/12/2026. Rendu : 04/01/2027.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Si `pip` echoue sur la toute derniere version de Python, installer Python 3.12.

## Ordre d'execution

```bash
python labels.py     # verifie que les 31 etiquettes correspondent au jeu
python data.py       # affiche les colonnes reelles et la taille des splits
python eda.py        # ecrit figures/types.png, longueurs.png, equilibre.png
python baseline.py   # entraine l'etage 1, ecrit resultats/baseline.json
python eval.py       # rapport seqeval + resultats/erreurs.csv a classer
python app.py        # demo Gradio (necessite hub_repo dans config.yaml)
```

## Ou travailler

| Travail | Machine |
|---|---|
| code, EDA, mise au point sur 500 phrases | PC local, Jupyter |
| fine-tuning sur 140 880 phrases | Colab, GPU T4 preté |
| poids du modele entraine | Hugging Face Hub |
| demo, rapport, slides | PC local |

Une session Colab s'efface a la fermeture : rien ne doit rester seulement dans
la session. Sauvegarder a la fin de chaque epoque.

## Ou sont les reglages

`config.yaml`. Une valeur changee = un essai different. Le fichier
`DECISIONS.md` explique chaque choix.

## Qui fait quoi

| Lot | Pilote |
|---|---|
| Donnees & EDA + baseline | Douae |
| Fine-tuning & ameliorations | Aymen |
| Evaluation & analyse d'erreurs | Amine |
| Deploiement Gradio | Douae, contributions ouvertes |
| Rapport, slides, README | commun |

## Etat des resultats

Aucun score n'est publie pour l'instant : l'entrainement demarre apres la
validation du sujet. Les phrases de `exemples.json` sont inventees, elles ne
viennent pas du corpus.

## Licence des donnees

Le corpus MultiNERD est diffuse sous CC BY-NC-SA 4.0 : usage non commercial.
