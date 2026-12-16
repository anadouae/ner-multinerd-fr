# NER MultiNERD fr — mini-projet Deep Learning GI3

Reconnaissance d'entités nommées en français : `camembert-base` affiné sur le
sous-ensemble français de MultiNERD, 15 types d'entités, 31 étiquettes.

Module Deep Learning — GI3 — Pr. Y. EL YOUNOUSSI — 2026-2027.
Validation du sujet : 16/12/2026. Rendu : 04/01/2027.

## Installation

```bash
python -m pip install -r requirements.txt
```

Python **3.14.3** sur le poste de travail : les treize paquets du fichier
s'y installent et s'y exécutent — dont cinq qui manquaient
(`seqeval`, `pytorch-crf`, `accelerate`, `gradio`, `sentencepiece`), mesurés le
16/12/2026, sortie consignée dans `resultats/etape0_env.txt`. Un Python 3.13 est
aussi présent sur la machine ; on l'utilise seulement si `pip` refuse un paquet.

```bash
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Sur Colab, `notebooks/colab_run.ipynb` n'installe rien de supplémentaire : il
réutilise le Python et le `torch` déjà présents, `requirements.txt` ne donnant
que des versions minimales.

## Ordre d'exécution

```bash
python labels.py     # vérifie que les 31 étiquettes correspondent au jeu
python data.py       # affiche les colonnes réelles et la taille des splits
python eda.py        # écrit figures/types.png, longueurs.png, equilibre.png ; affiche les longueurs en mots et en sous-mots
python compter_types.py   # recompte les entités par type ; sort en erreur si un nombre diffère de resultats/chiffres_corpus.txt
python prepare.py --subset 500   # aligne les étiquettes sur les sous-mots, compte les phrases rognées par la limite de 128, écrit resultats/troncatures.txt
python v1_baseline.py --subset 500   # mise au point du pipeline V1 (CPU suffit) ; n'écrit JAMAIS resultats/pred_v1.json
python v1_baseline.py                # essai complet V1, à lancer sur GPU (notebooks/colab_run.ipynb, 30 cellules ; le clone lit le jeton GITHUB_TOKEN range dans les Secrets de Colab) : écrit resultats/pred_v1.json + v1_journal.txt
python eval.py resultats/pred_v1.json   # rapport seqeval + resultats/erreurs.csv à classer
python app.py        # démo Gradio (nécessite hub_repo dans config.yaml)
```

`graine.py` n'est pas lancé à la main : les scripts d'entraînement l'importent pour
régler Python, NumPy, PyTorch et les ouvriers du DataLoader sur la même graine.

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
pousse ; l'autre **valide** en relançant la même commande sur sa propre
machine. Valider compte comme du travail : sans la validation, une étape n'est
pas terminée.

| Lot | Produit par | Validé par | Ce que ça donne |
|---|---|---|---|
| Données & EDA + V1 | **commun**, poussé par Douae | Aymane relance `eda.py` puis `v1_baseline.py --subset 500` sur son poste | `figures/types.png`, `longueurs.png`, `equilibre.png`, `resultats/v1_journal_mise_a_u_point.txt` |
| Fine-tuning & améliorations | **Douae** | Aymane relance un run et écrit une phrase sur les courbes | un fichier et une courbe par run |
| Évaluation des résultats | **Aymane** | Douae relit le tableau comparatif | le tableau V1 / V2 / V3 |
| Analyse des erreurs | **Aymane** | Douae reprend une famille d'erreurs sur deux | `resultats/erreurs.csv` |
| Déploiement de la démo | **Douae** · contributions ouvertes | Aymane teste la démo sur son poste | `exemples.json`, `captures/` |
| Rapport, slides, README | **commun** | relecture croisée : personne ne relit sa propre section | le dossier de rendu |

Aucun volume d'heures n'est affiché : on compare des fichiers déposés et des
signatures. Cette répartition est une **proposition**, à valider à trois après
la validation du sujet du 16/12.

## Ce qui reste à écrire

`train.py` n'existe pas encore dans le dépôt : c'est le script d'entraînement
lui-même (il arrive avec V2). Tout le reste (chargement, EDA, préparation
alignée, V1, évaluation, démo) est déjà écrit. Les colonnes réelles du jeu `fr`
sont `tokens` et `ner_tags`, lues dans la sortie de `python data.py` du 16/12 ;
`baseline.py`, lui, a été supprimé du dépôt — c'est `v1_baseline.py` qui produit
le modèle de comparaison, et `resultats/pred_v1.json` qui remplit le contrat
d'interface.

## État des résultats

Aucun score n'est publié pour l'instant : l'entraînement démarre après la
validation du sujet. Les phrases de `exemples.json` sont inventées, elles ne
viennent pas du corpus.

## Licence des données

Le corpus MultiNERD est diffusé sous CC BY-NC-SA 4.0 : usage non commercial,
crédit obligatoire, partage à l'identique.
