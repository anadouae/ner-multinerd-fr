# Decisions du projet

Une entree = trois lignes : quoi, pourquoi, date. Le fichier se relit au jury.

## 2026-12-10 — La baseline est CamemBERT gele + regression logistique
Quoi : le modele de comparaison (V1) ne met pas le Transformer a jour, seule la tete apprend.
Pourquoi : la fiche definit V1 ainsi, et le cout est un seul passage.
Effet : tout gain ulterieur est mesure contre ce chiffre, pas contre du vide.

## 2026-12-10 — max_len fixe a 128
Quoi : les phrases sont tronquees a 128 sous-mots.
Pourquoi : 147 phrases sur 140 880 depassent 128 sous-mots CamemBERT (recompte du 13/12). La fiche annonce 21 : c'est le meme seuil mesure en mots entiers, pas en sous-mots.
Effet : 140 phrases du train perdent au moins un mot (2 927 mots, dont 242 qui portaient une entité, soit 0,11 % des 221 925 entités du train) ; la mémoire reste tenue. Compte fait le 16/12 par `prepare.py`, consigné dans `resultats/troncatures.txt`.

## 2026-12-10 — Une graine pour la baseline, trois seulement si le temps reste
Quoi : la baseline est jouee une fois.
Pourquoi : trois graines multiplient le temps GPU par trois sans rien apprendre de plus.
Effet : le budget GPU est garde pour les variantes comparees.

## 2026-12-10 — Le split test reste ferme jusqu'a la fin
Quoi : aucun reglage ne se decide sur le test.
Pourquoi : la fiche prevoit une evaluation unique du test.
Effet : le score rendu le 4 janvier n'est pas un score optimise sur la mesure.

## 2026-12-16 — Les graines vivent dans graine.py
Quoi : une seule fonction regle Python, NumPy, PyTorch et les ouvriers du DataLoader.
Pourquoi : chaque script qui oublie une graine rend son essai rejouable en apparence seulement.
Effet : `--graine 1` veut dire la meme chose dans V1, V2 et V3.

## 2026-12-16 — Versions minimales, torch jamais fige
Quoi : requirements.txt passe en `>=`, sans epingle sur torch.
Pourquoi : Colab impose son torch et son CUDA ; un `==` casse l'installation du carnet. La mesure du 16/12 montre que Python 3.14 fait tout tourner, le retour a 3.13 n'est plus justifie.
Effet : le meme fichier sert au poste local (torch 2.14.1+cpu) et au carnet GPU.

## 2026-12-16 — Poids et caches restent hors du Git
Quoi : `.gitignore` ajoute `modeles/` et `cache/`.
Pourquoi : les checkpoints et les vecteurs float16 pesent des gigaoctets, pas une preuve.
Effet : seuls le code, les JSON de prediction et les sorties texte voyagent dans le depot.

## 2026-12-16 — Chaque fichier de prediction porte tokens et mots
Quoi : `pred_v1.json`, `pred_v2.json`, `pred_v3.json` contiennent `id`, `tokens`, `mots` (liste identique), `gold`, `pred`.
Pourquoi : le contrat de l'etape demande `tokens`, le `eval.py` d'Aymen lit `mots` ; ses fichiers ne sont pas a modifier.
Effet : une seule sortie nourrit les deux scripts, personne n'a a renommer le travail de l'autre.

## 2026-12-16 — Un mot rogne recoit O et reste dans le score
Quoi : un mot qui ne possede aucun sous-mot dans la fenetre de 128 recoit l'etiquette O, la phrase n'est pas retiree du jeu.
Pourquoi : supprimer la phrase changerait les effectifs annonces, et la masquer sortirait du contrat qui demande une etiquette par mot.
Effet : les 293 etiquettes detruites par la fenetre comptent comme faux negatifs, le score n'est pas gonfle.

## 2026-12-16 — V1 regle alpha sur la validation, sans class_weight
Quoi : la tete de V1 est un `SGDClassifier(loss="log_loss", penalty="l2")` entraine sur 20 000 phrases du train (graine 1, 482 889 mots comptes le 16/12) ; cinq alpha, de 1e-5 a 1e-3, sont compares sur le F1 micro au niveau entite de la VALIDATION ; aucun class_weight.
Pourquoi : log-loss + penalite L2 est exactement la regression logistique de la fiche, mais la version stochastique lit les lots un a la fois au lieu de copier 1,38 Go de vecteurs en float64 dans un solveur lbfgs. Le `class_weight="balanced"` de l'ancienne baseline.py est retire : il sur-repondait les classes rares, et ni V2 ni V3 n'en emploieront, donc V1 cesserait d'etre comparable.
Effet : la mise au point locale du 16/12 (500 phrases de validation, `resultats/v1_journal_mise_a_u_point.txt`) donne F1 micro 0,602 a alpha 3e-4, 0,599 a 1e-4, 0,524 a 1e-5 — lus sur le meme petit ensemble qui a regle alpha, donc une preuve de pipeline, pas le score V1. L'essai complet sur 20 000 phrases est NON EXECUTE sur ce poste : il se lance dans Colab.

## 2026-12-16 — Les vecteurs de V1 vivent en float16, un .npy par lot
Quoi : v1_baseline.py ecrit ses vecteurs dans `cache/v1` (ou `--workdir`, ou `$PROJET_DIR`), un fichier par lot de 2 000 phrases, nomme `v1_{split}_n{phrases}_g{graine}_lot{k}.npy`, accompagne d'un `.json` jumeau qui porte les decalages par phrase et le compte de mots rognes.
Pourquoi : une session Colab se coupe. Le nom porte la selection et la graine, donc la reprise relit les lots deja ecrits sans jamais melanger deux essais ; et 482 889 mots × 768 nombres tiennent en 0,69 Go en float16 la ou le float32 en demanderait 1,38.
Effet : relancer la meme cellule ne recalcule rien ; un cache produit avec un autre modele, une autre fenetre ou une autre dimension est refuse au lieu d'etre lu en silence.

## 2026-12-16 — pred_v1.json refuse d'etre reecrit
Quoi : si `resultats/pred_v1.json` existe deja, l'essai complet s'arrete avant de predire au lieu d'ecraser ; `--forcer` existe mais reste volontairement visible.
Pourquoi : la fiche laisse le split test pour une mesure unique. Relancer un entrainement qui a deja produit ses predictions relirait le test, et le score ne voudrait plus rien dire.
Effet : la regle « le test ne sert qu'une fois » est ecrite dans le code, pas seulement dans la procedure ; `--subset` ne peut pas la contourner non plus, il s'arrete avant de charger le test.

## 2026-12-16 — compter_types.py relit data.py et se compare a la reference
Quoi : le script ne recopie plus ni les noms d'etiquettes ni un chemin Windows ; il importe `REVUE`, `FICHIERS` et `COLONNE_ETIQUETTES` de data.py, reconstruit le fichier du cache avec `os.path.join`, puis compare ses 51 nombres a `resultats/chiffres_corpus.txt`.
Pourquoi : tant que les chiffres etaient ecrits a la main, une revue differente du corpus donnait un chiffre faux sans le dire. Le controle rend l'erreur visible.
Effet : `python compter_types.py` termine par « les 51 nombres affiches sont identiques a la reference » (16/12, 7,8 s) ; verifie en coupant sciemment 1 a PER du train, ce qui fait sortir le script sur `ECART avec la reference : PER : reference 71786, calcul 71787`.

## 2026-12-16 — Deux chiffres de troncature, pas un
Quoi : prepare.py separe « phrase au-dessus de 128 sous-mots » (147 dans le train) et « phrase perdant au moins un mot » (140).
Pourquoi : la fenetre de 128 compte aussi `<s>` et `</s>`. Une phrase de 129 sous-mots ne perd donc que son `</s>` : elle est bien comptee dans 147 et absente de 140. Verifie le 16/12 sur les 140 880 phrases du train (106,6 s) : les 7 ecarts font tous exactement 129 sous-mots, perdent tous un seul token — `</s>` — et se terminent tous par un mot « . » deja etiquete O (indices 25611, 32153, 40019, 62230, 114722, 119840, 136317).
Effet : 147 mesure la fenetre, 140 mesure la perte de contenu ; c'est 140 qui se payera en faux negatifs au F1. Le journal donne 147 et 140 (train), 26 et 26 (validation), 28 et 27 (test).
