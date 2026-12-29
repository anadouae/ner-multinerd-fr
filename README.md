# NER MultiNERD fr — mini-projet Deep Learning GI3

Reconnaissance d'entités nommées en français : `camembert-base` affiné sur le
sous-ensemble français de MultiNERD, 15 types d'entités, 31 étiquettes.

Module Deep Learning — GI3 — Pr. Y. EL YOUNOUSSI — 2026-2027.
Validation du sujet : 16/12/2026. Rendu : 04/01/2027.

**Résultat retenu, 25/12/2026.** V2 et V3 ont été réentraînés sur le train
seul (140 880 phrases). Le choix s'est fait sur le F1 de validation, pas sur
une limite fixe de 3 époques. V2 retenu : époque 7, F1 validation 0,9167.
V3 retenu : époque 5, F1 validation 0,9187, parti de ce V2. Le test
(17 695 phrases, 28 344 entités) a ensuite été lu une seule fois, le
25/12/2026, sur Kaggle T4. `eval.py`, seqeval strict IOB2 : V2 **0,913**,
V3 **0,912** en F1 micro. V3 : **0** transition IOB2 invalide. Sur ce test,
V3 n'est pas au-dessus de V2. V1 n'a pas été réentraîné : sa note de test
reste **0,774**, mesurée auparavant. Les notes V2 0,906 et V3 0,914 du
22/12 appartiennent à l'ancien essai à 3 époques fixes. Elles ne sont plus
le résultat retenu.

Les poids ne sont pas dans Git. Voir la section « Poids corrigés ».

## Installation

```bash
python -m pip install -r requirements.txt
```

Python **3.14.3** sur le poste de travail : les vingt paquets du fichier
s'y installent et s'y exécutent. Le relevé du 16/12/2026 avait montré que
`seqeval`, `pytorch-crf`, `gradio` et `sentencepiece` manquaient à
l'environnement de départ ; les versions réellement installées sont imprimées
par la cellule d'environnement de `notebooks/kaggle_run.ipynb`, qui affiche
`ABSENT` quand un paquet manque. Chaque paquet du manifeste correspond à un
import réel : `seqeval` dans `eval.py` (ligne 16), `scikit-learn` dans
`v1_baseline.py` (ligne 300), `gradio` dans `app.py` (ligne 683), `pytest` dans
`tests/test_api.py` (ligne 11), `streamlit` dans `deploiement/streamlit_app.py`
(ligne 25), `fastapi` dans `deploiement/api.py` (ligne 17). `accelerate` et
`pyyaml` ont quitté le manifeste le 27/12/2026 : aucun script du dépôt ne les
importe. `pytorch-crf` n'est importé que par la cellule de test d'environnement
des carnets, jamais par `v3_crf.py`. Le relevé de versions était écrit dans
`resultats/etape0_env.txt`, retiré du dépôt le 25/12/2026 ; les notes retenues
se lisent dans `resultats/eval_v1.txt`, `resultats/eval_v2_corrige.txt` et
`resultats/eval_v3_corrige.txt`. Un Python 3.13 est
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

Les scripts V1, V2 et V3 prennent **tout le train** par défaut
(`PHRASES_ENTRAINEMENT = None`, 140 880 phrases). Le raccourci historique reste
disponible : `--phrases 20000`.

```bash
python labels.py     # vérifie que les 31 étiquettes correspondent au jeu
python data.py       # affiche les colonnes réelles et la taille des splits
python eda.py        # écrit figures/types.png, longueurs.png, equilibre.png
python compter_types.py   # recompte les entités par type
python prepare.py --subset 500   # aligne les étiquettes, compte les phrases rognées
python v1_baseline.py --subset 500   # mise au point V1 ; n'écrit JAMAIS pred_v1.json
python v1_baseline.py                # essai complet V1, GPU : tout le train
python eval.py resultats/pred_v1.json
python controler_iob2.py resultats/pred_v1.json resultats/pred_v2.json resultats/pred_v3.json
python v2_finetune.py --subset 200 --epochs 1   # mise au point V2, GPU ; ne lit jamais le test
python v2_finetune.py --courbes --output_dir modeles/v2_courbes
python v3_crf.py --subset 200 --epochs 1   # mise au point V3, GPU ; ne lit jamais le test
python v3_crf.py --courbes --depart modeles/v2_courbes/meilleur --output_dir modeles/v3_courbes
python predire_test_corrige.py --modele v2 --poids CHEMIN_V2 --sortie resultats/pred_v2_corrige.json
python predire_test_corrige.py --modele v3 --poids CHEMIN_V3 --sortie resultats/pred_v3_corrige.json
python eval.py resultats/pred_v2_corrige.json
python eval.py resultats/pred_v3_corrige.json
python app.py --poids CHEMIN --modele v3 --test   # une phrase de contrôle, sans serveur
python app.py --poids CHEMIN --modele v3         # démo Gradio, port 7860
python deploiement/api.py                        # API REST, port 8000, NER_POIDS requis
python -m pytest tests/test_api.py               # tests de l'API
```

V3 doit partir du V2 entraîné sur le **même** volume. Le départ par défaut de
`v3_crf.py` est `modeles/v2/meilleur`. Si ce dossier manque, le script retombe
sur CamemBERT sans le dire dans le nom du dossier de sortie. Pour l'échelle sur
tout le train, la commande ci-dessus passe `--depart modeles/v2_complet/meilleur`.

Un fichier `pred_v*.json` déjà présent arrête le script : le test ne se relit
pas. `--forcer` existe, il ne s'utilise pas pour refaire une note.

`graine.py` n'est pas lancé à la main : les scripts d'entraînement l'importent.

Sur Kaggle, les chemins deviennent `/kaggle/working/ner`,
`/kaggle/working/travail` et `/kaggle/working/ner-multinerd`. Le carnet
`notebooks/kaggle_run.ipynb` décrit encore, dans plusieurs cellules, le
protocole à 20 000 phrases. L'échelle retenue du 22/12 a été lancée avec les
scripts, pas en rejouant ces cellules telles quelles.

## Où travailler

| Travail | Machine |
|---|---|
| code, EDA, mise au point sur 500 phrases | PC local |
| V1, V2, V3 sur tout le train | GPU obligatoire : Kaggle T4 |
| essai V2 sur le PC | impossible : AdamW demande plus de mémoire que le poste n'en a de libre |
| poids | hors Git ; Datasets Kaggle privés |
| évaluation, rapport, slides | PC local, sans GPU |

Une session Kaggle s'efface si l'on appuie sur l'alimentation ou le
redémarrage. **Quick Save** sauve le carnet, pas les fichiers de
`/kaggle/working`. Les poids doivent donc être déposés dans un Dataset avant
de quitter la session.

Le quota GPU Colab a été refusé le 19/12. Le repli utilisé ensuite est Kaggle.

## Les branches

Dépôt `anadouae/ner-multinerd-fr`. La branche par défaut est `main`.
`main` contient le projet complet corrigé, la démonstration et le rapport ;
c'est la branche que le correcteur télécharge. Aymane clone `main` :

```bash
git clone https://github.com/anadouae/ner-multinerd-fr.git
```

| Branche | Rôle |
|---|---|
| `main` | projet complet corrigé, branche par défaut |
| `demo` | même code, `requirements.txt` adapté à l'hébergement gratuit ; c'est elle que Streamlit Community Cloud construit |
| `data` | état des données ; cette branche n'a pas changé le 25/12 |
| `v1` | CamemBERT gelé + régression logistique ; V1 n'a pas été réentraîné |
| `v2` | fine-tuning corrigé, choix sur la validation, note de test V2 |
| `v3` | V2 corrigé + CRF, choix sur la validation, note de test V3 |
| `app` | projet corrigé et démonstration, figé au 22/12/2026 |
| `eval` | branche d'Aymane : elle a produit et signé les neuf CSV et les quatre images de l'analyse d'erreurs, puis rejoint `main` par avance rapide le 28/12/2026 (`854d7e8`) |

Les poids ne sont dans aucune branche : ils tiennent sur Hugging Face. Les trois
fichiers de prédiction `resultats/pred_v1_complet.json`,
`resultats/pred_v2_corrige.json` et `resultats/pred_v3_corrige.json` restent suivis
dans `main`, donc une copie fraîche du dépôt suffit pour lancer `eval.py`. Depuis la
fusion du 28/12/2026, `main` suit les neuf CSV sortis d'`aymane.py`
(`erreurs_v1.csv`, `erreurs_v2.csv`, `erreurs_v3.csv`, `scores_comparatifs.csv`,
`scores_par_type.csv`, `familles_par_type.csv`, `confusion_v1.csv`, `confusion_v2.csv`,
`confusion_v3.csv`), les quatre images de l'analyse d'erreurs
(`figures/f1_par_categorie.png`, `figures/confusion_v1.png`, `figures/confusion_v2.png`,
`figures/confusion_v3.png`) et les neuf fichiers de `livrables_aymane/` (huit journaux
`.txt` et `textes_aymane.docx`). Les quatre CSV
d'exemples (`exemples_v1.csv`, `exemples_v2.csv`, `exemples_v3.csv`,
`cas_douteux_v3.csv`) ne sont pas dans ce compte : ils restent suivis sur la branche
`app` seulement. `eval.py` n'écrit qu'un `resultats/erreurs.csv` non commité.
Les images d'entraînement (`courbes_*.png`, `equilibre.png`, `longueurs.png`,
`types.png`) restent dans `main` : elles exigent le GPU et ne sont reproductibles ni par
l'une ni par l'autre des deux branches.

Sur les cinq images d'entraînement, deux seulement portent le protocole retenu :
`figures/courbes_v2_completes.png` et `figures/courbes_v3_completes.png`, ajoutées par
`303f851` du 25/12/2026 (choix du checkpoint sur la validation, V2 époque 7, V3 époque 5).

## Ce qui reste hors Git

| Famille | Pourquoi hors Git |
|---|---|
| `modeles/**`, `*.safetensors`, `*.bin` | 440 Mo par modèle : les poids vivent sur Hugging Face, jamais dans Git |
| `data/**` | le corpus MultiNERD se retélécharge depuis sa source, licence d'origine conservée |
| `a_envoyer_github*/`, `a_partager_drive/` | dossiers d'échange avec le binôme, remplacés par les fichiers suivis |

Les trois fichiers de prédiction restent suivis dans `main`, et neuf CSV de l'évaluation
y sont revenus par la fusion du 28/12/2026 (`git ls-files resultats/*.csv` en rend neuf).
Les quatre CSV d'exemples n'y sont pas : ils restent suivis sur `app`. La règle
`resultats/erreurs_*.csv` a été retirée de `.gitignore` le 28/12/2026, sans quoi
`git add resultats/erreurs_v1.csv` n'aurait rien ajouté du tout. `.gitignore` ignore
encore `resultats/pred_v*.json` par héritage ; les trois `pred_*.json` y ont été forcés
avec `git add -f`, donc un nouveau `pred_v4.json` resterait ignoré.

Le guide d'évaluation du 25/12 est `Guide_Aymane_tout_le_train.docx`.
Le script d'Aymane est `aymane.py`. Il note V1 inchangé, V2 époque 7 et
V3 époque 5, avec `pred_v1_complet.json`, `pred_v2_corrige.json` et
`pred_v3_corrige.json`.
Aymane envoie ses livrables à Douae par WhatsApp. Douae relit, puis pousse les
petits fichiers sur GitHub. Les anciens fichiers du dossier `a_partager_drive/`
sont rangés dans `ancien_ne_pas_envoyer/`. Ils ne s'envoient pas.

### Fichiers de prédiction retenus

Ces trois fichiers sont dans Git depuis le 27/12/2026, ajoutés avec
`git add -f` alors que `.gitignore` les ignorait. Les octets et les empreintes
ci-dessous sont ceux du dépôt : après un clone, `certutil -hashfile
resultats\pred_v2_corrige.json SHA256` doit rendre la ligne 2.

| Modèle | Fichier | Octets | SHA-256 |
|---|---|---|---|
| V1 | `pred_v1_complet.json` | 13 701 313 | `ee4e29ec662378d2f09d6eb0aaabdbf379e724e44754e32cb7e0e7f897e4626e` |
| V2 | `pred_v2_corrige.json` | 13 720 031 | `e759eed5c6db24b260a198da382c5e94aa50e91d834e95c2447fa2e8b9f4733e` |
| V3 | `pred_v3_corrige.json` | 13 719 736 | `60edeeff848d21a3c9092452112aeb354a8fad99768c3e316e5683b54503372b` |

Chacun contient 17 695 phrases. Les journaux et mesures de l'essai du 22/12
ont été retirés. La note V1 retenue est celle du 25/12, mesurée dans
`resultats/eval_v1.txt` : précision 0,802, rappel 0,749, F1 micro **0,774**
sur 28 344 entités, F1 macro 0,479.

### Poids déposés le 22/12

Créés sans option de publication. La relecture du fichier de métadonnées dans
la session Kaggle a montré `"isPrivate": true`. La voie publique des poids n'est
pas là : elle passe par le dépôt Hugging Face
[`douaeelassal/ner-multinerd-fr-v3`](https://huggingface.co/douaeelassal/ner-multinerd-fr-v3),
contrôlé public le 27/12/2026 (`private: false`, 8 fichiers) et rappelé plus bas
dans « Endroits publics ». Les poids n'ont pas été retéléchargés sur le poste : le disque C: n'a pas la place, et la note se lit
sur les fichiers de prédiction.

| Dataset | Contenu relu dans la session |
|---|---|
| [`douaeelassal/ner-poids-v1-echelle-complet`](https://www.kaggle.com/datasets/douaeelassal/ner-poids-v1-echelle-complet) | 9 têtes `v1_tete_*_n140880_g1_standard.npz`. Tête retenue : `v1_tete_a1.000e-07_n140880_g1_standard.npz`, 89 953 octets |
| [`douaeelassal/ner-poids-v2-echelle-complet`](https://www.kaggle.com/datasets/douaeelassal/ner-poids-v2-echelle-complet) | `model.safetensors` 440 244 732 o, `config.json` 1 882, `etat.json` 430, `tokenizer.json` 2 421 183, `tokenizer_config.json` 431. Pas de `reprise.pt` |
| [`douaeelassal/ner-poids-v3-echelle-complet`](https://www.kaggle.com/datasets/douaeelassal/ner-poids-v3-echelle-complet) | les mêmes pièces, plus `crf.pt` 6 013 o ; `etat.json` 488 o. Pas de `reprise.pt` |

L'essai V3 à 20 000 phrases reste dans
[`douaeelassal/ner-poids-v3`](https://www.kaggle.com/datasets/douaeelassal/ner-poids-v3).

Sur le poste, `modeles/v2/meilleur` contient encore le V2 à 20 000 phrases
(`model.safetensors` présent). Ce n'est pas le V2 du 22/12. `modeles/v3/meilleur`
contient `crf.pt` et les json, sans `model.safetensors`.

## Où sont les poids de la démo

La démo locale du 25/12 charge le V3 corrigé :
`E:\ner_test_kaggle\modeles\meilleur_V3`, époque 5, avec `crf.pt`.

| Endroit | État |
|---|---|
| `E:\ner_test_kaggle\modeles\meilleur_V3` | V3 retenu, époque 5, `crf.pt` présent |
| `E:\poids_v3_echelle_complet` | anciens poids V3 du 22/12, non retenus |
| Hugging Face `douaeelassal/ner-multinerd-fr-v3` | V3 corrigé publié le 25/12, empreintes identiques au fichier local |

Les poids restent hors Git.

Aymane reçoit le guide d'exécution Git et les deux fichiers
`resultats/pred_v2_corrige.json` et `resultats/pred_v3_corrige.json`, désormais
aussi dans le dépôt. Il n'a pas besoin du Drive.

## Où sont les réglages

Dans le code : `v2_finetune.py:54-58` porte `LR = 3e-5`, `BATCH = 16` et
`EPOCHS = 3`, et `v3_crf.py` reprend ces constantes en y ajoutant le lr CRF
1e-3. `config.yaml` reste une **fiche indicative** : aucun script du dépôt ne le
lit, sa valeur `learning_rate` doit donc être relue dans le code. Les retraits
et les remplacements du protocole sont écrits dans
`resultats/protocole_evaluation.txt`, et la date de chaque modification se lit
dans l'historique Git de la branche.

Réglages retenus du 25/12 pour V2 et V3, lus dans `meilleur_V2/etat.json` et
`meilleur_V3/etat.json` : batch 16, accumulation 2, lr 3e-5 ; V3 lr CRF 1e-3.
V1 n'a pas été réentraîné : batch 32, 2 passes, normalisation standard. Graine 1.

## Qui fait quoi

| Lot | Produit par | Validé par |
|---|---|---|
| Données, EDA, V1 | commun, poussé par Douae | Aymane relance la mise au point sur son poste |
| Fine-tuning V2 et V3 | Douae | Aymane relit les journaux |
| Évaluation | Aymane, avec `eval.py` | Douae compare au contrôle |
| Analyse des erreurs | Aymane | Douae relit une famille sur deux |
| Démo | Douae | Aymane teste quand les poids de la démo sont en place |
| Rapport, slides, README | commun | relecture croisée |

Le dépôt suit deux guides, `Guide_Aymane.docx` et
`Guide_Aymane_tout_le_train.docx` : contrôle du 27/12/2026, les deux fichiers
ont la même empreinte MD5 `fe074752056ca744` et 36 913 octets, c'est le même
document sous deux noms. La version réellement transmise le 27/12 est
`Guide_Git_Aymane.docx` (38 275 octets, MD5 `11e37df8a27cef5d`), qui reste hors
dépôt. Aucun zip `A_DONNER_A_AYMANE.zip` n'a été créé.

## État des résultats — échelle sur tout le train

Trois modèles, même train de 140 880 phrases, même validation de 17 610
phrases, même test de 17 695 phrases. Graine 1. Le test est lu une fois, après
la ligne `[gel]`. Les F1 ci-dessous sont ceux du **test**, pas de la validation.

### Ce que disent les journaux

V1, ancien journal du 22/12 retiré du dépôt, lancé le 22/12 à 03:06,
`python v1_baseline.py --graine 1 --batch 32 --passes 2 --normaliser standard` :
alpha retenu **1e-07**, F1 micro de validation **0,762** (le journal écrit aussi
0,7624 au rechargement de la tête). `[alerte] alpha retenu 1e-07 est le plus
PETIT de la grille`. `[phase] total de l'essai : 4041.5 s`.
`pred_v1.json` écrit en 13 701 313 octets. 546 mots rognés passés à `O` dans
27 phrases.

V2, ancien essai à 3 époques, journal retiré du dépôt :
`train 140880 phrases, validation 17610 phrases, test non lu`.
Validation : époque 1 **0,8913**, époque 2 **0,9084**, époque 3 **0,9115**,
retenue. `[phase] entrainement : 2143.6 s`. Meilleur dossier
`modeles/v2_complet/meilleur`. `pred_v2.json` écrit en 13 717 403 octets.

V3, ancien essai à 3 époques, journal retiré du dépôt :
`[depart] transformeur repris depuis modeles/v2_complet/meilleur`.
`[legalite] 435 transitions interdites sur 961 et 15 debuts interdits`.
Pertes CRF 0,4579 → 0,3354 → 0,2601. Validation 0,9164 → 0,9189 → **0,9194**,
époque 3 retenue. `[phase] entrainement : 2602.8 s`. Meilleur dossier
`modeles/v3_echelle_complet/meilleur`. `pred_v3.json` écrit en 13 721 101 octets.

Un premier essai V3 du même matin s'est arrêté pendant la validation, faute de
`seqeval` : `resultats/v3_journal_echec_seqeval.txt` n'est pas dans le dépôt ;
aucun checkpoint n'avait été écrit, le test n'avait pas été lu. L'essai retenu
est la relance, après installation de `seqeval`.

### Ancien essai du 22/12, non retenu

Cet essai fixait 3 époques. Ce n'est plus le protocole retenu. Les notes
ci-dessous restent écrites pour ne pas effacer l'historique.

### Notes du test, rejouées sur le poste le 22/12

`python eval.py`, mode strict, schéma IOB2, `digits=3`, support 28 344.
Les trois CSV régénérés ont la même empreinte que les copies descendues de
Kaggle.

| Modèle | Précision | Rappel | F1 micro | F1 macro | Weighted | Types prédits | Lignes d'erreurs |
|---|---|---|---|---|---|---|---|
| V1 | 0,802 | 0,749 | **0,774** | 0,479 | 0,768 | 14 / 15 | 16 853 |
| V2 | 0,918 | 0,895 | **0,906** | 0,709 | 0,903 | 14 / 15 | 6 069 |
| V3 | 0,917 | 0,910 | **0,914** | 0,742 | 0,913 | 14 / 15 | 5 890 |

Le seul type sans prédiction, pour les trois modèles, est `BIO` (5 entités
dans le test). `INST` est prédit : F1 0,284 en V1, 0,601 en V2, 0,726 en V3.

F1 par type, dans l'ordre de `eval.py` :

| Type | Support | V1 | V2 | V3 |
|---|---|---|---|---|
| ANIM | 549 | 0,320 | 0,654 | 0,664 |
| BIO | 5 | 0,000 | 0,000 | 0,000 |
| CEL | 266 | 0,606 | 0,802 | 0,808 |
| DIS | 409 | 0,439 | 0,714 | 0,735 |
| EVE | 676 | 0,700 | 0,952 | 0,962 |
| FOOD | 506 | 0,225 | 0,500 | 0,560 |
| INST | 98 | 0,284 | 0,601 | 0,726 |
| LOC | 9 955 | 0,847 | 0,967 | 0,972 |
| MEDIA | 568 | 0,463 | 0,866 | 0,893 |
| MYTH | 336 | 0,551 | 0,710 | 0,828 |
| ORG | 1 674 | 0,632 | 0,947 | 0,952 |
| PER | 9 162 | 0,947 | 0,983 | 0,986 |
| PLANT | 491 | 0,347 | 0,592 | 0,652 |
| TIME | 3 605 | 0,510 | 0,694 | 0,707 |
| VEHI | 44 | 0,312 | 0,652 | 0,682 |

Familles d'erreurs, une ligne = un mot :

| Modèle | Entité manquée | Frontière | Fausse alerte | Mauvais type |
|---|---|---|---|---|
| V1 | 7 588 | 5 242 | 2 807 | 1 216 |
| V2 | 2 278 | 827 | 2 064 | 746 |
| V3 | 2 266 | 782 | 2 141 | 817 |

Valeurs relues le 26/12 dans `resultats/erreurs_v2.csv` et `resultats/erreurs_v3.csv`,
produites par la commande `erreurs` de `aymane.py`.

### Transitions IOB2

`python controler_iob2.py`. La sortie de l'ancien essai à 3 époques a été retirée.
Gold : 0 dans les trois fichiers.

| Fichier | Transitions invalides | Phrases touchées | Verdict |
|---|---|---|---|
| V1 | 3 138 | 2 609 (14,74 %) | critère non atteint, attendu pour V1 |
| V2 | 207 | 193 (1,09 %) | critère non atteint, attendu pour V2 |
| V3 | 0 | 0 | **CRITERE ATTEINT** |

Le code de retour vaut 1 dès qu'un des trois fichiers a une transition
invalide. Pour V3 seul, le code vaut 0.

### Ce que le résultat corrigé dit

Les notes retenues sont celles du 25/12, pas celles du tableau du 22/12
ci-dessus. V2 époque 7 : F1 micro de test **0,913**. V3 époque 5 :
**0,912**. V3 reste le seul modèle à 0 transition IOB2 invalide. V2 corrigé
en laisse 207. Le détail est dans la section « Résultat corrigé du 25/12 ».

## Histoire encore vraie, autre protocole

### Échelle à 20 000 phrases

Même code, 20 000 phrases d'entraînement, graine 1. Notes de test déjà
consignées : V1 micro **0,762**, V2 **0,831**, V3 masquée **0,880**, macro V3
**0,578**. V3 masquée : 0 transition invalide. V3 sans masque : 77 transitions
invalides, micro 0,876. Le masque de légalité (−10 000 sur les transitions
interdites) est resté dans `v3_crf.py` pour l'échelle sur tout le train.

Fichiers de cette échelle encore sur le poste, hors Git :
`resultats/pred_v1.json` (13 705 530 o), `pred_v2.json` (13 694 173 o),
`pred_v3.json` (13 718 371 o).
Ce ne sont **pas** les fichiers de l'échelle à 140 880 phrases.

## Rapport écrit

Le rapport est dans `rapport/` : `rapport_NER.tex` (source unique, 79 399
octets, 603 lignes), `img/` (12 images, 10 insérées), `rapport_NER.pdf`
(755 540 octets, 24 feuilles : la couverture n'est pas numérotée, le titre
« 8 Annexes » porte le numéro 20 sur la feuille 21, donc 19 pages numérotées
hors annexes, les annexes occupant les feuilles 21 à 24) et `CONTENU.txt`
(sha256 des fichiers de l'archive). Compilation du 29/12/2026, trois
passages, `Output written on rapport_NER.pdf (24 pages)`, 19 tableaux
numérotés de 1 à 19 sans trou, et les neuf figures dessinées à leur taille
réelle : la matrice de placement lue dans le PDF donne 11,7 × 7,3 cm pour la
figure 1 jusqu'à 12,6 × 8,9 cm pour les figures 6 et 7.
Il se recharge avec XeLaTeX, trois passages, depuis le dossier `rapport/` :

```bash
cd rapport
xelatex rapport_NER.tex
xelatex rapport_NER.tex
xelatex rapport_NER.tex
```

La rédaction continue jusqu'au 04/01/2027 : l'état publié ici sera la
compilation du 29/12/2026. Chaque nombre cité dans le rapport se relit dans un
fichier suivi dans `main`, sauf les quatre sorties
`exemples_v*.csv` et `cas_douteux_v3.csv`, que l'annexe 8.4 situe sur la branche
`app` (correspondance nombre par nombre : tableau 19 du rapport). Les neuf
figures viennent de scripts suivis : `eda.py` (figures 1 à 3), `v2_finetune.py`
et `v3_crf.py` (6 et 7), `aymane.py` (5, 8, 9), et `tracer_alpha.py` pour la
courbe d'alpha (figure 4) : ce script relit les neuf points de
`resultats/v1_journal.txt` et écrit `figures/alpha_v1.png`. Chaque image insérée
dans le rapport est la copie octet pour octet du fichier suivi correspondant,
contrôle fait par sha256 des deux fichiers : `img/p5_0.png` =
`figures/types.png`, `p6_0` = `longueurs`, `p7_0` = `equilibre`, `p9_0` =
`alpha_v1`, `p12_0` = `f1_par_categorie`, `p13_0` = `courbes_v2_completes`,
`p14_0` = `courbes_v3_completes`, `p16_0` = `confusion_v3`, `p17_0` =
`confusion_v2`. Reste une leçon de contrôle : les figures 5, 6 et 7 étaient
dessinées à environ 2 points, donc invisibles, parce que leurs options `height`
portaient un tabulateur à la place de `\textheight` — XeLaTeX l'avale sans
écrire une seule ligne d'erreur. Le 29/12 à 15 h 18 les trois options sont
réparées, et le contrôle ne se limite plus au journal : il lit le rectangle
passé à l'opérateur `cm` avant chaque `Do` dans le PDF, qui donne maintenant
12,2 × 5,1 cm pour la figure 5 et 12,6 × 8,9 cm pour les figures 6 et 7.

## Démo

**Une seule commande, sans rien télécharger soi-même** — les poids V3 sont publics
et `app.py` les récupère au premier lancement :

```bash
python app.py --modele v3
```

Sur le poste de l'équipe, les poids sont déjà sur disque, on les pointe directement :

```bash
python app.py --poids E:\ner_test_kaggle\modeles\meilleur_V3 --modele v3 --port 7860
```

La page Gradio s'ouvre sur `http://127.0.0.1:7860`.

La page Streamlit utilise le même dossier si `NER_POIDS` est défini :

```powershell
$env:NER_POIDS = "E:\ner_test_kaggle\modeles\meilleur_V3"
streamlit run deploiement/streamlit_app.py
```

La page Streamlit s'ouvre sur `http://127.0.0.1:8501`. Sans `NER_POIDS`, elle télécharge le V3 retenu depuis le dépôt public `douaeelassal/ner-multinerd-fr-v3` : `model.safetensors` 440 244 732 o, sha256 `2f3269cd…`, et `crf.pt` 6 013 o, sha256 `84ec44fa…`. Les empreintes ont été recalculées après publication et comparées au fichier local : identiques. Contrôle des deux voies consigné dans `resultats/controle_demo_2512.txt`.

La même page est publiée sur Streamlit Community Cloud depuis la branche
`demo` :
`https://ner-multinerd-fr-douaeelassal-aymaneelouazzanitouhami.streamlit.app/`.
La plateforme ne lit que le `requirements.txt` placé à la racine, et elle n'a
pas de GPU : ce fichier déclare donc l'index CPU de PyTorch en première ligne et
`streamlit==1.69.0`. Depuis la fusion du 27/12/2026, `main` porte le même code
de démonstration et le même index CPU à la racine ; l'entraînement sur GPU se
lance avec la version de `torch` installée par la plateforme de carnet, que
`requirements.txt` laisse volontairement non fixée.

La page Streamlit tient dans `deploiement/streamlit_app.py` et présente cinq
rubriques dans cet ordre : Extraction, Recherche, Comptage, Export JSON,
À propos. Les quatre premières traitent le texte, la cinquième donne le modèle,
les chiffres mesurés, qui a fait quoi et les limites. La page Gradio `app.py`
garde ses quatre onglets, décrits plus bas. Les textes tapés passent par
`analyser_saisie`, qui refuse une saisie vide, plus de 4 000 caractères, ou un
caractère de contrôle. Les trois fichiers `articles/article_1.txt` à `article_3.txt` sont lus par la
page (ligne 430) pour l'option « Utiliser les articles fournis, sans rien
téléverser » des rubriques Recherche et Comptage.

## API REST

L'API charge le même V3. Elle refuse un texte vide, un texte de plus de 4 000 caractères, et les caractères de contrôle hors tabulation et retour à la ligne. Les pages Gradio et Streamlit appliquent le même refus aux textes tapés. Chaque requête écrit une ligne dans le journal : date, action, longueur, nombre d'entités, durée, statut. La phrase saisie n'est pas conservée.

```powershell
$env:NER_POIDS = "E:\ner_test_kaggle\modeles\meilleur_V3"
$env:NER_JOURNAL = "E:\tmp\journal_requetes.jsonl"
python deploiement/api.py
```

La page simple s'ouvre sur `http://127.0.0.1:8000`. L'analyse se fait par `POST /predire` avec `{"texte": "..."}`. L'état du service se lit sur `GET /sante`.

Tests automatisés :

```powershell
$env:NER_POIDS = "E:\ner_test_kaggle\modeles\meilleur_V3"
python -m pytest tests/test_api.py
```

## Docker

Une seule commande, après avoir indiqué le dossier des poids :

```powershell
$env:NER_POIDS = "E:\ner_test_kaggle\modeles\meilleur_V3"
docker compose up --build
```

L'API du conteneur s'ouvre sur `http://127.0.0.1:8000`. Les poids restent hors de l'image : le dossier `NER_POIDS` est monté en lecture seule dans `/poids`.

L'image construite est publiée sur Docker Hub sous le nom
`anadouae1/ner-multinerd-fr:latest`, digest
`sha256:a14153c1c791542acee6e6615f37db08a8cd0233c69b8159e47f32822dfd5858`,
522 860 996 octets compressés, plateforme `linux/amd64`, relevé du 25/12/2026
dans `resultats/image_docker.txt`.

Attention depuis le 27/12/2026 : la ligne `COPY` du `Dockerfile` emporte
désormais `en_tete.py`, parce que la version fusionnée de `app.py` l'importe
(ligne 41) et que `deploiement/api.py` passe par `app.py` (ligne 25). L'image
publiée le 25/12 a été construite avant ce changement : elle correspond au code
d'avant la fusion. Une reconstruction depuis `main` produira un autre digest, et
cette reconstruction n'a pas encore été faite ni remesurée.

Quatre onglets dans l'application Gradio (`app.py`) :

- Extraction : une phrase, surlignage, tableau `entite`, `type`, `debut`, `fin`, export CSV, anonymisation.
- Recherche : plusieurs fichiers `.txt`, une entité, tableau `document`, `phrase`, `type`.
- Comptage : comptage des entités et graphique des 10 plus citées.
- Export JSON : texte et entités, accents conservés.

Contrôle rejoué le 25/12 sur les poids V3 corrigés, époque 5. Ce ne sont
pas des scores. « Marie Curie est née à Varsovie en 1867. » a donné
`Marie Curie` = PER aux positions 0–11, `Varsovie` = LOC aux positions 22–30
et `1867` = TIME aux positions 34–38.

Le contrôle du 22/12 au soir, sur les anciens poids
`E:\poids_v3_echelle_complet`, n'avait pas sorti `1867` dans cette phrase.
« Elle est née en 1867. » avait donné `1867` = TIME.
« C'est Pierre qui parle. » avait donné `Pierre` = MYTH.

Le bouton Analyser écrit déjà le fichier CSV. Le bouton Exporter CSV le
réécrit. Les positions sont des indices de caractères, fin exclue.

Aucun contrôle 4 phrases sur 8 n'a été mesuré sur les poids retenus.

`resultats/demo_phrase_plan.txt` reste la sortie du 19/12 sur les poids V2.

## Résultat corrigé du 25/12

Sélection sur la validation, puis test une seule fois.
Preuves : `resultats/eval_v1.txt`, `resultats/eval_v2_corrige.txt`,
`resultats/eval_v3_corrige.txt`, `resultats/iob2_corrige.txt`,
`resultats/v2_metriques.json`, `resultats/v3_metriques.json`.

| Modèle | Époque retenue | F1 validation | Précision test | Rappel test | F1 micro test | F1 macro test |
|---|---|---|---|---|---|---|
| V2 | 7 | 0,9167 | 0,916 | 0,910 | **0,913** | 0,748 |
| V3 | 5 | 0,9187 | 0,914 | 0,909 | **0,912** | 0,741 |

V1 reste à 0,774 en F1 micro de test. Ce chiffre a été rejoué le 25/12 sur
`pred_v1_complet.json`, sortie écrite dans `resultats/eval_v1.txt`.

| Fichier | Transitions IOB2 invalides | Verdict |
|---|---|---|
| `pred_v2_corrige.json` | 207 dans 193 phrases | critère non atteint |
| `pred_v3_corrige.json` | 0 | critère atteint |

## Poids corrigés

Les fichiers `model.safetensors` font environ 440 Mo chacun. Ils restent hors Git.

- V2 retenu : dossier `meilleur_V2`, époque 7, sans `crf.pt`
- V3 retenu : dossier `meilleur_V3`, époque 5, avec `crf.pt`

Ils ont été utilisés depuis le Dataset Kaggle `ner-modeles-corriges` du compte
`douaeelassal`. Une copie locale de travail est dans
`E:\ner_test_kaggle\modeles` sur le poste du projet. Pour rejouer la
prédiction : `predire_test_corrige.py`, puis `eval.py`. Les anciens
`pred_v2.json` et `pred_v3.json` ne doivent pas être écrasés.

Endroits publics du V3 retenu, vérifiés le 25/12/2026 :

| Endroit | Ce qu'il contient |
|---|---|
| [`douaeelassal/ner-multinerd-fr-v3`](https://huggingface.co/douaeelassal/ner-multinerd-fr-v3) | `model.safetensors` 440 244 732 o, `crf.pt` 6 013 o, `config.json`, tokenizer |
| [`anadouae1/ner-multinerd-fr:latest`](https://hub.docker.com/r/anadouae1/ner-multinerd-fr) | image `linux/amd64`, 522 860 996 o compressés, sans les poids |
| [page publique](https://ner-multinerd-fr-douaeelassal-aymaneelouazzanitouhami.streamlit.app/) | démonstration Streamlit, cinq rubriques, poids lus du dépôt Hugging Face |

## Ce qu'Aymane mesure

La note du test corrigé se recalcule avec `eval.py` sur
`pred_v1_complet.json`, `pred_v2_corrige.json` et `pred_v3_corrige.json`.
Les nombres ci-dessus viennent de cette mesure du 25/12/2026. Les notes
du 22/12 restent plus bas, comme ancien essai non retenu.

## Limites connues

1. Dates. Le modèle, pour le type TIME, reconnaît parfois une année seule. Sur les phrases de contrôle du 22/12, « Elle est née en 1867. » a donné `1867` = `B-TIME`, et « La réunion aura lieu en mars 2024. » a donné `2024` = `B-TIME` avec `mars` = `O`. Il n’a pas reconnu la date complète « 14 juillet 1789 » : les trois mots sont restés `O`. Cause constatée dans le corpus, comptée le 22/12 sur les mots de 4 chiffres entre 1000 et 2099, et sur les suites jour + mois + année : dans le train, 32 047 années sur 49 801 sont étiquetées O et 16 557 TIME ; 1 738 dates complètes sur 2 055 sont entièrement O. Dans la validation, 3 632 années sur 6 275 sont étiquetées O et 2 594 TIME ; 102 dates complètes sur 124 sont entièrement O. Le modèle a appris ces annotations. Ce sont des mesures sur le train et la validation, jamais sur le test.

2. Majuscules. Sans majuscule, les noms propres ne sont pas reconnus. Exemple isolé, pas un résultat : « hier j'ai vu emmanuel macron à lyon avec le Titanic de Cameron. » n’a pas donné `emmanuel`, `macron` ni `lyon`. La même phrase avec majuscules, « Hier j'ai vu Emmanuel Macron à Lyon avec le Titanic de Cameron. », a donné `Emmanuel Macron` = PER et `Lyon` = LOC.

3. Domaine. Le modèle a été entraîné sur Wikipédia et Wikinews, donc les textes familiers ou avec fautes sont moins bien traités.

4. Troncature à 128 sous-mots. Un mot rogné reçoit O. Chiffres de `resultats/troncatures.txt`, comptés le 16/12 par `prepare.py` : train, 147 phrases au-dessus de 128 sous-mots, 140 phrases avec au moins un mot perdu, 2 927 mots perdus, 242 étiquettes d’entité détruites ; validation, 26 phrases au-dessus de 128 sous-mots, 26 phrases avec au moins un mot perdu, 424 mots perdus, 13 étiquettes d’entité détruites.

## Licence des données

Le corpus MultiNERD est diffusé sous CC BY-NC-SA 4.0 : usage non commercial,
crédit obligatoire, partage à l'identique.
