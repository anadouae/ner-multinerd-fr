# NER MultiNERD fr — mini-projet Deep Learning GI3

Reconnaissance d'entités nommées en français : `camembert-base` affiné sur le
sous-ensemble français de MultiNERD, 15 types d'entités, 31 étiquettes.

Module Deep Learning — GI3 — Pr. Y. EL YOUNOUSSI — 2026-2027.
Validation du sujet : 16/12/2026. Rendu : 04/01/2027.

## Installation

```bash
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Python **3.13** : la toute dernière version (3.14) est trop récente, plusieurs
bibliothèques n'ont pas encore de version compatible. On installe 3.13 à côté,
on ne désinstalle rien.

## Ordre d'exécution

```bash
python labels.py     # vérifie que les 31 étiquettes correspondent au jeu
python data.py       # affiche les colonnes réelles et la taille des splits
python eda.py        # écrit figures/types.png, longueurs.png, equilibre.png ; affiche les longueurs en mots et en sous-mots
python baseline.py   # entraîne le modèle de comparaison V1, écrit resultats/baseline.json
python eval.py       # rapport seqeval + resultats/erreurs.csv à classer
python app.py        # démo Gradio (nécessite hub_repo dans config.yaml)
```

## Où travailler

| Travail | Machine |
|---|---|
| code, EDA, mise au point sur 500 phrases | PC local, Jupyter |
| fine-tuning sur 140 880 phrases | Colab, GPU T4 prêté |
| poids du modèle entraîné | Hugging Face Hub |
| démo, rapport, slides | PC local |

Une session Colab s'efface à la fermeture : rien ne doit rester seulement dans
la session. Sauvegarder à la fin de chaque époque.

## Où sont les réglages

`config.yaml`. Une valeur changée = un essai différent. Le fichier
`DECISIONS.md` explique chaque choix.

## Qui fait quoi

La répartition se lit sur deux axes. Une personne **produit** le fichier et le
pousse ; les deux autres **valident** en relançant la même commande sur leur
propre machine. Valider compte comme du travail : sans les deux validations,
une étape n'est pas terminée.

| Lot | Produit par | Validé par | Ce que ça donne |
|---|---|---|---|
| Données & EDA + baseline | **commun**, poussé par Douae | Aymen et Amine relancent `eda.py` puis `baseline.py` chez eux | `figures/types.png`, `longueurs.png`, `equilibre.png`, `resultats/baseline.json` |
| Fine-tuning & améliorations | **Douae** | Aymen relance un run et écrit une phrase sur les courbes | un fichier et une courbe par run |
| Évaluation des résultats | **Aymen** | Douae et Amine relisent le tableau comparatif | le tableau V1 / V2 / V3 |
| Analyse des erreurs | **Aymen** | Douae et Amine, un par famille d'erreurs | `resultats/erreurs.csv` |
| Déploiement de la démo | **Douae** · contributions ouvertes | Aymen et Amine testent la démo sur leur poste | `exemples.json`, `captures/` |
| Rapport, slides, README | **commun** | relecture croisée : personne ne relit sa propre section | le dossier de rendu |

Aucun volume d'heures n'est affiché : on compare des fichiers déposés et des
signatures. Cette répartition est une **proposition**, à valider à trois après
la validation du sujet du 16/12.

## Ce qui reste à écrire

`train.py` n'existe pas encore dans le dépôt : c'est le script d'entraînement
lui-même. Tout le reste (chargement, EDA, baseline, évaluation, démo) est déjà
écrit. Le nom réel des colonnes du jeu `fr` doit être confirmé par la sortie de
`python data.py` avant de corriger quoi que ce soit.

## État des résultats

Aucun score n'est publié pour l'instant : l'entraînement démarre après la
validation du sujet. Les phrases de `exemples.json` sont inventées, elles ne
viennent pas du corpus.

## Licence des données

Le corpus MultiNERD est diffusé sous CC BY-NC-SA 4.0 : usage non commercial,
crédit obligatoire, partage à l'identique.
