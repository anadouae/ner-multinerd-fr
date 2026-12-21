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
python v1_baseline.py                # essai complet V1, à lancer sur GPU (notebooks/colab_run.ipynb, 50 cellules) : écrit resultats/pred_v1.json + v1_journal.txt
python eval.py resultats/pred_v1.json   # rapport seqeval + resultats/erreurs.csv à classer
python controler_iob2.py                # critère du plan pour V3 : aucune transition IOB2 invalide ; code retour 1 sinon
python v2_finetune.py --subset 200 --epochs 1   # mise au point V2 (Colab uniquement, le PC refuse sans GPU) : ne lit jamais le test, n'écrit jamais pred_v2.json
python v2_finetune.py --phrases 20000 --epochs 3 --output_dir /content/drive/MyDrive/ner-multinerd/modeles/v2   # essai complet V2 : GPU obligatoire (section 7 du carnet, cellules 31 à 38)
python v3_crf.py --subset 200 --epochs 1   # mise au point V3 (Colab uniquement) : ne lit jamais le test, n'écrit jamais pred_v3.json
python v3_crf.py --phrases 20000 --epochs 3 --depart /content/drive/MyDrive/ner-multinerd/modeles/v2/meilleur --output_dir /content/drive/MyDrive/ner-multinerd/modeles/v3   # essai complet V3 : GPU obligatoire, part du meilleur V2 (section 8 du carnet, cellules 39 à 47)
python app.py        # démo Gradio : lit modeles/v3/meilleur, puis modeles/v2/meilleur, puis hub_repo — 391 lignes, 16 215 octets, vérifiée le 18/12 (voir DECISIONS.md)
python app.py --test # une phrase de exemples.json affichée dans le terminal, sans serveur
python app.py --modeles /content/drive/MyDrive/ner-multinerd   # poids lus depuis Drive (Colab)
```

`graine.py` n'est pas lancé à la main : les scripts d'entraînement l'importent pour
régler Python, NumPy, PyTorch et les ouvriers du DataLoader sur la même graine.

Sur Kaggle, les mêmes commandes s'écrivent avec les chemins du notebook :
`/kaggle/working/travail` pour les vecteurs et `/kaggle/working/ner-multinerd` à
la place de `/content/drive/MyDrive/ner-multinerd`. Rien d'autre ne change.

## Où travailler

| Travail | Machine |
|---|---|
| code, EDA, mise au point sur 500 phrases | PC local, Jupyter |
| V1 complet (20 000 phrases, vectors gelés) | Colab, GPU T4 — mesuré le 18/12, 862,6 s |
| fine-tuning V2 / V3 (mêmes 20 000 phrases, graine 1) | GPU **obligatoire** : Colab T4, sinon Kaggle T4 |
| essai V2 sur le PC | **impossible** : 1,77 Go réservés par AdamW pour 3 Go libres mesurés le 18/12 |
| poids du modèle entraîné | Google Drive (session éphémère), puis Hugging Face Hub |
| démo, rapport, slides | PC local |

Une session Colab s'efface à la fermeture : rien ne doit rester seulement dans
la session. Sauvegarder à la fin de chaque époque.

**Le quota GPU Colab est épuisé** : le 19/12 à 13:58, Colab a refusé la carte
(« You cannot currently connect to a GPU due to usage limits in Colab »). Le
repli est Kaggle, qui tient un compteur hebdomadaire **séparé** (T4, 30 h).
`notebooks/kaggle_run.ipynb` reprend le même protocole à l'identique — mêmes
scripts, graine 1, 20 000 phrases, batch 16 accumulation 2, lr 3e-5, test lu une
seule fois après la ligne `[gel]`. Sa Cellule 2 déclare `BRANCHE = "v3"` et la
Cellule 3 clone cette branche : le code que Kaggle exécute est donc exactement
celui de la branche de travail, sans aucun téléversement manuel. Seuls les chemins changent
(`/kaggle/working/ner`, `/kaggle/working/travail`, `/kaggle/working/ner-multinerd`).
Trois réglages avant la Cellule 1 : *Accelerator* → `Nvidia T4 GPU`,
*Internet* → `On`, téléphone vérifié sur le compte. Enregistrer avec **Quick
Save**, jamais *Save and Commit* (cela publierait une copie du carnet).

Le carnet se suffit à lui-même : ses 25 cellules portent leur numéro dans leur
titre (Cellule 1 = la carte GPU, Cellule 25 = la comparaison pour le rapport) et
chaque renvoi du texte pointe vers un de ces titres, jamais vers les numéros du
carnet Colab. Sa Cellule 5 importe les poids V2 déjà entraînés depuis un
**Dataset Kaggle privé** (4 clics, recette écrite dans la cellule) et contrôle
l'empreinte SHA-256 des 5 fichiers avant de copier ; V3 part donc du checkpoint
exact qui a produit `pred_v2.json`, sans dépenser de quota à réentraîner V2. Si
aucun Dataset n'est attaché, la cellule le dit et le carnet retombe sur l'essai
V2 complet (Cellules 13 à 16).

## Les branches, une par phase

La section 7 du plan donne une branche par phase. Voici l'état réel du dépôt
`anadouae/ner-multinerd-fr`, contrôlé le 20/12 :

| Branche | Rôle | État |
|---|---|---|
| `main` | version stable, celle qu'un lecteur ouvre | figée sur la répartition de l'équipe |
| `data` | étape 0 : corpus, comptages, figures | branche locale seulement : son commit `c2a8354` est déjà **dans** `v1`, donc dans tout ce qui suit |
| `v1` | CamemBERT gelé + régression logistique | poussée, résultats mesurés |
| `v2` | fine-tuning + démo + carnet Kaggle | poussée le 20/12, V2 entraîné et mesuré |
| `v3` | couche CRF et son essai | **branche de travail en cours**, créée le 20/12 depuis `v2` |
| `eval`, `app` | phases 5-6 (Aymane) et 7 | ouvertes quand ces phases démarrent |

`v3` part de `v2` et non de `v1`, parce que la CRF se pose sur le checkpoint V2 :
l'histoire de la branche garde donc le commit qui a produit `pred_v2.json`. Les
poids, `pred_*.json` et les CSV d'erreurs ne sont dans aucune branche (voir
section suivante), ils passent par le Drive.

## Ce qui reste hors Git

Git ne porte que le code et les petits fichiers de preuve. Trois familles restent
dehors et passent par le Google Drive du projet :

| Famille | Taille | Pourquoi hors Git |
|---|---|---|
| `modeles/**` (poids) | 0,41 Go par checkpoint | section 7 du plan : les poids ne sont jamais poussés |
| `resultats/pred_v1.json`, `pred_v2.json` | 13,7 Mo chacun | fichiers d'échange avec Aymane, régénérables par le script |
| `resultats/erreurs_v1_mesure.csv`, `erreurs_v2_mesure.csv` | 517 Ko et 322 Ko | livrables de la phase 6, produits par `eval.py` |

Le dossier `a_partager_drive/` du poste regroupe ces fichiers plus la fiche de
tâches d'Aymane, prêts à glisser dans le Drive partagé.

| Modèle | Dossier | Fichier | Taille | SHA-256 |
|---|---|---|---|---|
| V2 (meilleur, époque 2) | `modeles/v2/meilleur/` | `model.safetensors` | 440 244 732 o | `befac0cc5149b748a97be8ee8b2d5940d65b106572cb4af2a8a6ed094cb43a90` |
| V3 (meilleur, époque 3, CRF masquée) | `modeles/v3/meilleur/` | `model.safetensors` | 440 244 732 o | `83273624c0b031dc29511fa929fe3d9d1e14786490d0e64ba969d18fb89d5c3f` |
| V3 sur tout le train (essai à part, époque 3, 140 880 phrases) | `modeles/v3_complet/meilleur/` | `model.safetensors` | 440 244 732 o | `770061b026726b6e90e1402e71cdbd72d9d81abf434286f8d4d04d742bc25b74` |

**Dépôt des poids V3 (section 7 du plan : poids hors Git, lien ici).** Depuis le
21/12, le checkpoint V3 est déposé dans le Dataset Kaggle
[`douaeelassal/ner-poids-v3`](https://www.kaggle.com/datasets/douaeelassal/ner-poids-v3) :
`model.safetensors` (440 244 732 o), `crf.pt` (6 013 o), `etat.json` (509 o),
`config.json` (1 882 o), `tokenizer.json` (2 421 183 o) et `tokenizer_config.json`
(431 o). Le dépôt a été relu dans la session qui l'a créé : les six fichiers
retéléchargés depuis le Dataset ont la même empreinte que ceux du disque. Le
Dataset a été créé sans option de publication, donc **privé** : le lien ne
s'ouvre que connecté au compte `douaeelassal` tant qu'il n'est pas rendu public.

**Dépôt des poids de l'essai sur tout le train.** Le 21/12 au soir, le checkpoint
de l'essai à 140 880 phrases (voir « État des résultats ») est déposé à part,
dans le Dataset Kaggle
[`douaeelassal/ner-poids-v3-complet`](https://www.kaggle.com/datasets/douaeelassal/ner-poids-v3-complet) :
`model.safetensors` (440 244 732 o), `crf.pt` (6 013 o,
`efda1fcbfd8e85498550f66989b49420961cb6b1008527e86e386a9a5ca3f082`),
`etat.json` (511 o), `config.json` (1 882 o), `tokenizer.json` (2 421 183 o) et
`tokenizer_config.json` (431 o). `reprise.pt` (880 618 179 o, l'état de
l'optimiseur) n'y est pas : il ne sert qu'à reprendre un entraînement coupé. Le
dépôt a été relu dans la session qui l'a créé, avec `force_download=True` : les
six fichiers retéléchargés ont la même empreinte que ceux du disque. Créé sans
option de publication, comme le précédent : **privé** tant qu'il n'est pas rendu
public, réglage non contrôlé sur la page du Dataset.

`etat.json` garde l'historique : époque 1 perte 0,9371 / F1 val 0,7487, époque 2
perte 0,2622 / F1 val 0,8083. Le lien de partage Drive sera ajouté ici dès que le
dossier sera partagé avec Aymane.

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

`train.py` n'existe pas sous ce nom : l'entraînement V2 est écrit dans
`v2_finetune.py` (422 lignes, 18 381 octets) et **il a tourné**. Les poids du
meilleur checkpoint sont dans `modeles/v2/meilleur/`, les prédictions du test
dans `resultats/pred_v2.json` (17 695 phrases, SHA-256 dans
`resultats/v2_mesure_test.txt`). V3 est écrit dans `v3_crf.py` (523 lignes,
24 396 octets) : la couche CRF est comparée à l'énumération exhaustive des
chaînes **légales** sur 30 tirages — `logZ`, Viterbi, score de l'or — et la
plomberie est testée sur le vrai tokenizer, troncature comprise. **V3 a tourné
quatre fois** le 20 et le 21/12 sur le T4 de Kaggle (3 époques, 20 000 phrases,
effectif 32, graine 1) en partant du checkpoint V2 vérifié par empreinte SHA-256 :
456,7 s sans le masque de légalité, **478,1 s avec**, puis le même essai masqué
relancé dans une session neuve — **473,4 s, pid 199** — et c'est celui-là qui est
retenu, parce que ses fichiers ont quitté Kaggle. Une troisième exécution masquée
a eu lieu le 21/12 : son bloc de lancement a été exécuté deux fois par mégarde,
deux entraînements ont donc tourné en parallèle sur le même T4 (823,6 s et
823,1 s) et rendu 0,8810 puis **0,8809** en validation. Les quatre entraînements
masqués rendent les mêmes nombres. Tout le
reste (chargement, EDA, préparation alignée, V1, évaluation, démo) est déjà
écrit. Les colonnes réelles du jeu `fr` sont `tokens` et `ner_tags`, lues dans la
sortie de `python data.py` du 16/12 ; `baseline.py`, lui, a été supprimé du dépôt
— c'est `v1_baseline.py` qui produit le modèle de comparaison, et
`resultats/pred_v1.json` qui remplit le contrat d'interface.

Le 19/12, un défaut a été corrigé dans `v3_crf.py` avant tout lancement : la
perte CRF était calculée **sous** `torch.autocast`, donc en fp16 sur GPU, alors
que `logsumexp` déborde en demi-précision. Elle est maintenant calculée hors du
bloc, en float32, les émissions restant en fp16 (une ligne déplacée, une ligne de
commentaire). Sans ce correctif, l'essai V3 risquait une perte `nan` dès les
premiers pas.

## État des résultats

V1 est mesuré. Sur la validation (17 610 phrases, alpha réglé sur 9 valeurs) :
**F1 micro 0,749** avec `alpha = 3e-07` (P 0,778 R 0,723), consigné dans
`resultats/v1_journal.txt`. Sur le test, `python eval.py resultats/pred_v1.json`
donne **F1 micro 0,762** (P 0,776 R 0,748, support 28 344) et macro 0,446,
mesure reprise dans `resultats/v1_mesure_test.txt`.

V2 est mesuré. Les poids ont été écrits sur le Drive de la session GPU puis
téléchargés le 19/12 à 15:37 (archive de 403 Mo contenant les 5 fichiers du
checkpoint). `etat.json` garde **2 époques** : perte 0,9371 puis 0,2622, F1 micro
validation 0,7487 puis **0,8083** (retenu), avec lr 3e-5, batch 16, accumulation
2. Le plan et la commande annoncée en prévoient 3 : la troisième n'est pas dans
l'historique. Le journal complet de cet essai n'a pas été rapporté de la session,
donc la cause exacte de cet arrêt n'est pas tracée — c'est le premier point à
vérifier au prochain lancement (le quota GPU Colab a été coupé le 19/12 à 13:58).
Sur le test, `python eval.py resultats/pred_v2.json`
donne **F1 micro 0,831** (P 0,889 R 0,781, support 28 344), macro 0,324,
weighted 0,781 — mesure du 19/12 dans `resultats/v2_mesure_test.txt`, avec
`resultats/erreurs_v2_mesure.csv` (10 359 lignes). L'écart micro/macro vient de
ce que **7 types sur 15** sont prédits (ANIM, EVE, LOC, MEDIA, ORG, PER, TIME) :
les 8 autres n'ont aucune prédiction, donc un F1 à 0,000. V2 gagne sur presque
tous les types fréquents (PER 0,940 → 0,963, LOC 0,852 → 0,940, ORG 0,627 →
0,882, EVE 0,678 → 0,857, MEDIA 0,457 → 0,719) et perd sur TIME (0,481 → 0,400)
et sur les types rares, que V1 atteignait un peu (CEL 0,540 → 0,000, FOOD 0,173
→ 0,000, DIS 0,365 → 0,000, MYTH 0,516 → 0,000, PLANT 0,289 → 0,000, INST 0,250
→ 0,000, VEHI 0,241 → 0,000, ANIM 0,276 → 0,102). Les familles d'erreurs suivent
: entités manquées 7 210 → 5 672, frontières 4 647 → 1 904, fausses alertes
3 283 → 654, mauvais type 1 878 → 2 129.

Un troisième chiffre compte, parce que le plan en fait le critère de réussite de
V3 : les **transitions IOB2 invalides**, c'est-à-dire un `I-X` qui suit un `O` ou
un `B-Y` d'un autre type. `python controler_iob2.py` les compte, sur les
17 695 phrases du test que contiennent les fichiers : V1 en produit
**3 102**, réparties dans 2 514 phrases (14,21 % des phrases), V2 **559** dans
500 phrases (2,83 %), la V3 sans masque **77** dans 74 phrases (0,42 %), la V3
masquée **0** dans 0 phrase, et le gold du corpus **0** — donc toutes viennent des
modèles, pas de l'annotation. Sortie complète dans
`resultats/transitions_iob2.txt`.

Ce chiffre de 77 a changé le code, et c'est la leçon de la phase V3 : les
31×31 transitions de la CRF étaient **libres**, donc Viterbi pouvait encore
choisir `O → I-LOC` quand les émissions du mot le réclamaient — 60 des 77 fautes
sont ce couple-là. Depuis le 20/12 au soir, `construire_masque` ajoute une
pénalité fixe de **-10 000** sur les 435 cases interdites de la matrice et sur
les 15 étiquettes `I-*` en tête de chaîne, dans `score`, `logZ` et `viterbi`.
Le critère devient une propriété du décodage et non plus une tendance mesurée :
2 000 décodages aléatoires sur les 31 étiquettes rendent **0 chaîne invalide**,
les émissions qui réclament `I-PER` partout obtiennent `B-PER I-PER …`, et le
masque n'ajoute **aucun** paramètre appris — 1 023 comme avant, `crf.pt` garde
ses 3 clés. Le journal le prouve avec sa ligne
`[legalite] 435 transitions interdites sur 961 et 15 debuts interdits`, et le
script avec `0 transitions invalides dans 0 phrases (0.00 %)`,
`CRITERE ATTEINT : aucune transition invalide`, `code retour : 0` sur l'essai
masqué du 20/12.

V3 est mesuré — essai Kaggle du 20/12, T4, pid 438, `478.1 s` d'entraînement,
**avec le masque de légalité**. Pertes CRF 1,6977 → 0,9552 → 0,7268 ; F1 micro
**validation** 0,8535 → 0,8754 → **0,8810** (meilleur V2 : 0,8083, soit
**+0,0727**) ; 13 types distincts prédits en validation contre 7 pour V2. Le test
n'est lu qu'après la ligne `[gel]`, une seule fois : `pred_v3.json` fait
13 718 371 octets, 17 695 phrases, 546 mots rognés passés à `O` dans 27 phrases,
et `python eval.py resultats/pred_v3.json` donne **F1 micro 0,880** (P 0,890
R 0,870, support 28 344), **macro 0,578**, weighted 0,870. L'échelle devient
0,762 → 0,831 → **0,880** en micro et 0,446 → 0,324 → **0,578** en macro : le
macro remonte parce que V3 émet 13 types sur 15, seuls `BIO` (5 entités) et
`INST` (98) restant sans prédiction — c'est l'avertissement `no predicted samples`
de seqeval. Le 0,8810 de validation et le 0,880 du test sont quasi identiques : le
modèle ne s'est pas ajusté sur le test. Familles d'erreurs : entités manquées
2 733, fausses alertes 2 233, mauvais type 1 721, frontières 1 137, soit 7 824
lignes dans `resultats/erreurs.csv`.

**La mesure ne tient plus à un écran.** Le run retenu (pid 199) a rendu
`pred_v3.json` **13 718 371 octets** (SHA-256 `521f9482…ca2b0aa`, 17 695 phrases,
88 475 mots), `v3_journal.txt` 1 712 octets, `crf.pt` 6 013, `etat.json` 509 et
`courbes_v3.png` 45 860, téléchargés depuis le volet **Output** de l'éditeur
`/edit`, puis `erreurs.csv` 242 931 octets régénéré dans la même session. Le
contrôle est **rejoué sur le fichier rapatrié**, hors connexion :
`python controler_iob2.py resultats/pred_v3.json` rend à nouveau
`0 transitions invalides dans 0 phrases (0.00 %)`, `CRITERE ATTEINT`,
`code retour : 0`. `etat.json` confirme les trois époques sans passer par le
journal : pertes 1,6977 / 0,9552 / 0,7268, F1 de validation 0,8535 / 0,8754 /
**0,8810**, départ `/kaggle/working/ner-multinerd/modeles/v2/meilleur`. Les
poids complets (~440 Mo de `model.safetensors`) restent hors Git, comme le veut
la section 7 du plan, et ils ne sont toujours **pas** entiers sur le poste : le
fichier refusait de sortir, entier comme en morceaux de 100 Mo. Le 21/12, un
découpage en pièces de 26 214 400 octets a fonctionné — quatre pièces descendues
en deux minutes chacune — et **335 387 132 octets sur 440 244 732 (76,2 %)** sont
sur le disque. Les 104 857 600 octets du milieu manquent : la cellule qui devait
les redécouper est restée sans sortie ni fichier pendant trente minutes, le noyau
Kaggle étant mort. Le corps est donc inutilisable en l'état, et la revalidation de
la démo sur les poids V3 se fera sur Kaggle. Les deux empreintes du corps sont
consignées pour qu'une copie future soit contrôlable :
`83273624c0b031dc29511fa929fe3d9d1e14786490d0e64ba969d18fb89d5c3f` (essai du 20/12)
et `7e890d938bf4838809139190f1ba65e6b3afbeb2795a302ab942b30e5c4f299a` (essai du
21/12), 440 244 732 octets chacune — et le checkpoint se reconstruit avec la même
graine en 473 s.

**Le 21/12, les deux contrôles sont rejoués sur le second fichier.** La relance a
rendu `pred_v3.json` **13 718 432 octets**, soit 61 de plus que la veille pour les
mêmes 17 695 phrases et les mêmes 88 475 mots : les scores se reproduisent, les
octets non, parce que le GPU n'est pas déterministe — c'est pourquoi la preuve est
un contrôle rejoué et non une taille. Le fichier est descendu sur le poste
(SHA-256 `67cec900f18ad44313f2bbbced123bb7ffc0647c43d4ba7ba86b74d4ed9d785a`) et
les deux mesures y sont relues hors connexion, sans GPU et sans réseau :
`python controler_iob2.py resultats/pred_v3_2112.json` rend
`0 transitions invalides dans 0 phrases (0.00 %)`, `CRITERE ATTEINT`,
`code retour : 0` ; `python eval.py resultats/pred_v3_2112.json` rend micro
**0,880** (P 0,890 R 0,870, support 28 344), macro **0,578**, weighted 0,870 et
**7 822** lignes d'erreurs — 2 725 entités manquées, 2 242 fausses alertes,
1 715 mauvais types, 1 140 frontières — soit deux lignes de moins que l'essai du
20/12. La copie est conservée dans `resultats/erreurs_v3_2112.csv`, 242 863 octets,
SHA-256 `2e24218d6ac152b4f1d0b9414972cc9b4d18ed3bcfbd03952ad91e30ccb931ed`.

**Le 21/12 au soir, le corps est refait et mis à l'abri.** Troisième essai, même
commande, même graine, poids V2 pris en Input (`ner-poids-v2`, empreinte
`befac0cc…` contrôlée avant le départ) : pid 246, 466,2 s, validation 0,8535 →
0,8754 → **0,8810**. Le corps rendu a l'empreinte
`83273624c0b031dc29511fa929fe3d9d1e14786490d0e64ba969d18fb89d5c3f`, **celle de
l'essai du 20/12, octet pour octet** ; `pred_v3.json` (13 718 371 o, SHA-256
`521f9482fc91ccd2a1bb2bfb79bbdfcdf107d4354507f2a5b26de9007ca2b0aa`) et
`erreurs.csv` (242 931 o,
`567f848aaa60632984a9adbb04733dd62d288edc6977b201d1aeb34294c1e782`) sont eux
aussi identiques aux fichiers du 20/12 gardés sur le poste. Dans la session,
`controler_iob2.py` rend `0 transitions invalides`, `CRITERE ATTEINT`, et
`eval.py` rend micro **0,880** (P 0,890 R 0,870, support 28 344), macro
**0,578**, weighted 0,870 et 7 824 lignes (2 733 / 2 233 / 1 721 / 1 137). Deux
essais sur trois sont donc identiques à l'octet : la sortie ne change pas à
chaque lancement, et la cause de l'écart du 21/12 après-midi n'est pas
établie. **Les poids déposés sont ceux de l'essai du 20/12** (`pred_v3.json`,
7 824 lignes) ; `pred_v3_2112.json` (7 822 lignes) vient de l'essai du 21/12
après-midi, dont le corps (`7e890d93…299a`) n'existe plus. Les deux fichiers
rendent les mêmes notes arrondies : micro 0,880, macro 0,578.

**L'ablation qui prouve le masque.** Même script, même graine, même départ V2,
**sans** la pénalité de légalité (pid 351, 456,7 s) : validation 0,8367 → 0,8689 →
0,8753, test **micro 0,876** (P 0,891 R 0,861) et **macro 0,530**, 7 961 lignes
d'erreurs, et **77 transitions invalides**. Avec le masque : 0 transition,
+0,004 de micro, +0,048 de macro, +0,0057 en validation, 21,4 s de GPU de plus.
La contrainte ne coûte rien, elle rapporte : le modèle ne dépense plus de gradient
à apprendre ce que la grammaire interdit déjà, et son rappel passe de 0,861 à
0,870. Ce qu'elle change en revanche : 314 entités manquées de moins (3 047 →
2 733) pour 302 fausses alertes de plus (1 931 → 2 233), donc un modèle un peu
plus audacieux — à dire tel quel, pas à cacher.

**V3 sur tout le train : un essai à part, hors de l'échelle.** Le 21/12 au soir,
le même `v3_crf.py` est relancé sur Kaggle (T4, pid 352) avec **toutes** les
phrases d'entraînement au lieu de 20 000 :
`python -u v3_crf.py --phrases 140880 --epochs 3 --batch 16 --accum 2 --graine 1 --depart …/modeles/v2/meilleur --output_dir …/modeles/v3_complet`,
depuis une copie du code (`/kaggle/working/ner_complet`) pour ne rien écraser de
l'essai retenu. Départ : le même dossier V2 que l'essai du soir, donc un V2
appris sur 20 000 phrases. Le journal donne
`[donnees] train 140880 phrases, validation 17610 phrases, test non lu`, puis
pertes CRF 0,8937 → 0,4687 → 0,3639 et F1 micro **validation** 0,9089 → 0,9132 →
**0,9161** (époque 3 retenue), `[phase] entrainement : 2606.2 s`. Le test est lu
une seule fois, après le gel : 17 695 phrases, 546 mots rognés passés à `O` dans
27 phrases, `pred_v3.json` de 13 720 152 octets (SHA-256
`ef4473b1e5c8bdfc469eb4b7622e80326afd3c69192dbd1c1023bea98ef3f309`).
`controler_iob2.py` rend `0 transitions invalides dans 0 phrases (0.00 %)`,
`CRITERE ATTEINT`, `code retour 0`, et `eval.py` rend **F1 micro 0,911**
(P 0,917 R 0,905, support 28 344), **macro 0,736** (P 0,737 R 0,737), weighted
0,909, avec **5 923** lignes d'erreurs — 2 281 entités manquées, 2 026 fausses
alertes, 888 mauvais types, 728 frontières (`erreurs.csv`, 185 121 octets,
`9022b42378b5e1063de3c04a024c70fe6a2b60b38ee97be26bf0c8b7f8a1bf19`).

Par type, dans l'ordre de `eval.py` (précision / rappel / F1 / support) :

| Type | P | R | F1 | Support | F1 à 20 000 phrases |
|---|---|---|---|---|---|
| ANIM | 0,629 | 0,672 | 0,650 | 549 | 0,566 |
| BIO | 0,000 | 0,000 | 0,000 | 5 | 0,000 |
| CEL | 0,845 | 0,797 | 0,820 | 266 | 0,631 |
| DIS | 0,703 | 0,746 | 0,724 | 409 | 0,650 |
| EVE | 0,945 | 0,963 | 0,954 | 676 | 0,912 |
| FOOD | 0,553 | 0,528 | 0,540 | 506 | 0,231 |
| INST | 0,787 | 0,714 | 0,749 | 98 | 0,000 |
| LOC | 0,968 | 0,969 | 0,969 | 9 955 | 0,954 |
| MEDIA | 0,880 | 0,891 | 0,885 | 568 | 0,785 |
| MYTH | 0,795 | 0,810 | 0,802 | 336 | 0,382 |
| ORG | 0,934 | 0,970 | 0,952 | 1 674 | 0,904 |
| PER | 0,985 | 0,984 | 0,985 | 9 162 | 0,975 |
| PLANT | 0,572 | 0,713 | 0,635 | 491 | 0,469 |
| TIME | 0,773 | 0,644 | 0,703 | 3 605 | 0,671 |
| VEHI | 0,690 | 0,659 | 0,674 | 44 | 0,541 |

La dernière colonne est la V3 à 20 000 phrases, recalculée type par type sur
`resultats/pred_v3_2112.json` avec la même règle d'entités que `eval.py`.

Ce que cet essai dit, et ce qu'il ne dit pas :

- **Il ne remplace pas l'échelle 0,762 → 0,831 → 0,880.** V1 et V2 ont vu 20 000
  phrases ; comparer leur note à 0,911 mélangerait deux causes, le modèle et le
  volume de données. L'échelle à protocole constant reste la comparaison du
  projet ; 0,911 se cite à côté, avec son volume.
- **Ce que sept fois plus de données rapporte à la même V3** : micro 0,880 →
  0,911 (+0,031), macro 0,578 → 0,736 (+0,158), 7 824 → 5 923 lignes d'erreurs
  (−1 901, dont −833 mauvais types et −452 entités manquées). Le gain est surtout
  sur les types rares : `INST` 0,000 → 0,749, `MYTH` 0,382 → 0,802, `FOOD`
  0,231 → 0,540. 14 types sur 15 sont prédits ; `BIO` reste à 0,000 avec 5
  entités dans le test.
- **Le critère du plan tient au même prix** : 0 transition invalide, comme à
  20 000 phrases — c'est le masque qui le garantit, pas le volume.
- **Ce qui n'est pas isolé** : aucune V2 n'a été entraînée sur 140 880 phrases,
  donc la part de la CRF à ce volume n'est pas mesurée ; et c'est **un** essai,
  une seule graine.
- Validation 0,9161 et test 0,911 restent proches : la validation a choisi
  l'époque, le test n'a servi qu'à la note finale.

Une réserve de traçabilité, à dire telle quelle, puis l'endroit où sont les
fichiers. La session Kaggle a été
coupée pour inactivité après la fin de l'entraînement (« Are you still there? ») ;
les fichiers, gardés par la persistance *Files only*, ont été relus dans une
session neuve, où `seqeval` a dû être réinstallé avant que `eval.py` ne tourne.
Et les fichiers de cet essai portent un autre nom sur le poste, pour ne pas
écraser ceux de l'essai retenu : `pred_v3.json` et `erreurs.csv` du dossier
Kaggle `/kaggle/working/ner_complet/resultats/` sont descendus le 21/12 au soir
dans l'archive `v3_complet_resultats.zip` (1 846 744 octets, SHA-256
`0bdbe8699e8ab099c9576029107c0e08b8a155fb0a77e21a1d69a46f7a5f7612`) et rangés
sous `resultats/pred_v3_complet.json` (13 720 152 octets) et
`resultats/erreurs_v3_complet.csv` (185 121 octets), hors Git comme les autres
`pred_v*.json`. Leurs empreintes sont celles relevées sur Kaggle, et les deux
contrôles sont rejoués sur le poste, hors connexion :
`python controler_iob2.py resultats/pred_v3_complet.json` rend
`0 transitions invalides dans 0 phrases (0.00 %)`, `CRITERE ATTEINT`,
`code retour : 0`, et le recalcul par type (même règle d'entités que `eval.py`)
rend 28 344 entités attendues, 27 962 prédites, 25 645 justes, soit micro
**0,911** (P 0,917 R 0,905) et macro **0,736**. `eval.py` lui-même n'a pas été
relancé sur le poste pour ce fichier : sa mesure est celle de la session Kaggle.

La démo, elle, est contrôlée **avec les vrais poids V2** : le 19/12,
`python app.py --test` charge `modeles/v2/meilleur` sur le CPU du poste en 16,5 s
et la phrase de validation du plan, « Marie Curie est née à Varsovie en 1867. »,
rend **PER** « Marie Curie » (0,70) et **LOC** « Varsovie » (0,65) — 4,29 s pour la
première phrase, 0,09 s ensuite. « en 1867 » n'est pas détecté, ce qui est
cohérent avec le rappel TIME de 0,305 mesuré sur le test. Sortie complète dans
`resultats/demo_phrase_plan.txt`. Un contrôle antérieur, le 18/12 avec des poids
**fictices**, avait mesuré le serveur : aller-retour HTTP sur les 8 phrases,
2 461 ms par phrase en médiane et 1,00 Go de RAM pour le processus (0,96 Go sans
serveur). Les huit phrases de `exemples.json` viennent du split **validation**
(17 610 phrases, aucune du test, aucune inventée) avec leur annotation ; la démo
les affiche côte à côte pour une comparaison à l'œil, pas comme un score. La voie
V3 de la démo est testée depuis le 20/12 : `app.py` charge
`modeles/v3/meilleur` (199 tenseurs, `sur cuda`) et rend les 8 phrases
d'`exemples.json` — **4 identiques à l'annotation** (Hamas / bande de Gaza,
Veni Creator Spiritus / Pentecôte, Moyen Âge / carpe commune, malaria /
Haute-Volta) et 4 avec une entité en moins (`TIME 1972`, `FOOD baies`,
`MYTH Isis`, `TIME 1861` et `TIME 1865`), cohérent avec le rappel TIME mesuré sur
le test. La chaîne rendue pour « Marie Curie est née à Varsovie. » est
`B-PER I-PER O O O B-LOC O` : légale, donc conforme au critère du plan. Ces
huit phrases avaient été rendues le 20/12 par le checkpoint **sans masque**.

**Le 21/12, la démo est revalidée sur les poids masqués déposés.** Dans la
session Kaggle, les fonctions d'`app.py` (`charger`, `decouper`, `predire_mots`,
`entites`) chargent `modeles/v3/meilleur` — 199 tenseurs, `sur cuda`, empreinte
`83273624c0b031dc29511fa929fe3d9d1e14786490d0e64ba969d18fb89d5c3f` relue sur le
fichier chargé — et rendent de nouveau **4 phrases identiques à l'annotation sur
8** : les quatre mêmes, avec les mêmes entités en moins dans les quatre autres
(`TIME 1972`, `FOOD baies`, `MYTH Isis`, `TIME 1861` et `TIME 1865`).
« Marie Curie est née à Varsovie en 1867. » rend `B-PER I-PER O O O B-LOC O O O` :
chaîne légale, « 1867 » non détecté. Ce contrôle passe par le chargement et la
prédiction d'`app.py`, sans serveur : l'interface Gradio elle-même n'a pas été
relancée sur ces poids.

La note officielle du test reste produite par Aymane avec `eval.py` sur les trois
fichiers `pred_v*.json` (phase 5 du plan) ; les mesures ci-dessus sont les
mesures de contrôle de Douae, obtenues avec le même script et les mêmes fichiers.


## Licence des données

Le corpus MultiNERD est diffusé sous CC BY-NC-SA 4.0 : usage non commercial,
crédit obligatoire, partage à l'identique.
