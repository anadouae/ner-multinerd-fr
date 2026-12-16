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
Pourquoi : le contrat de l'etape demande `tokens`, le `eval.py` d'Aymane lit `mots` ; ses fichiers ne sont pas a modifier.
Effet : une seule sortie nourrit les deux scripts, personne n'a a renommer le travail de l'autre.

## 2026-12-16 — Un mot rogne recoit O et reste dans le score
Quoi : un mot qui ne possede aucun sous-mot dans la fenetre de 128 recoit l'etiquette O, la phrase n'est pas retiree du jeu.
Pourquoi : supprimer la phrase changerait les effectifs annonces, et la masquer sortirait du contrat qui demande une etiquette par mot.
Effet : les 293 etiquettes detruites par la fenetre comptent comme faux negatifs, le score n'est pas gonfle.

## 2026-12-16 — V1 regle alpha sur la validation, sans class_weight
Quoi : la tete de V1 est un `SGDClassifier(loss="log_loss", penalty="l2")` entraine sur 20 000 phrases du train (graine 1, 482 889 mots comptes le 16/12) ; neuf alpha, de 1e-7 a 1e-3, un point par demi-decade, sont compares sur le F1 micro au niveau entite de la VALIDATION ; aucun class_weight.
Pourquoi : log-loss + penalite L2 est exactement la regression logistique de la fiche, mais la version stochastique lit les lots un a la fois au lieu d'empiler 1,38 Go de vecteurs en float32 dans un solveur lbfgs. Le `class_weight="balanced"` de l'ancienne baseline.py est retire : il sur-repondait les classes rares, et ni V2 ni V3 n'en emploieront, donc V1 cesserait d'etre comparable.
Effet : le reglage se lit dans `resultats/v1_journal_mise_a_u_point.txt`, jamais dans une tete de chapitre. L'essai complet sur 20 000 phrases est NON EXECUTE sur ce poste : il se lance dans Colab.

## 2026-12-16 — Une grille d'alpha doit dire quand son optimum est un bord
Quoi : le premier reglage local (cinq alpha de 1e-5 a 1e-3, 500 phrases) donnait 3e-4 devant 1e-4, et rien ne distinguait un vrai optimum d'un bord de grille ; le bas de la plage n'avait jamais ete regarde. `ALPHAS` couvre desormais 1e-7 a 1e-3 en neuf valeurs, et `avertir_bord()` ecrit une ligne `[alerte]` quand le meilleur alpha est le premier ou le dernier cran.
Pourquoi : 3e-4 avait ete annonce comme « valeur retenue » alors qu'il sortait de 500 phrases de validation, un ensemble dix fois plus petit que celui de la fiche. Une grille sans temoin de bord transforme une extrapolation en resultat.
Effet : mesure du 16/12 sur 500 phrases, vecteurs bruts — 1e-7 : 0,473 ; 3e-7 : 0,527 ; 1e-6 : 0,494 ; 3e-6 : 0,519 ; 1e-5 : 0,524 ; 3e-5 : 0,595 ; 1e-4 : 0,599 — et l'alerte part effectivement : `[alerte] alpha retenu 1e-04 est le plus GRAND de la grille`. Avec la standardisation, les neuf crans mesures du 16/12 a 21:10 donnent 1e-7 : 0,531 ; 3e-7 : 0,547 ; 1e-6 : 0,543 ; 3e-6 : 0,568 ; 1e-5 : 0,622 ; 3e-5 : 0,583 ; 1e-4 : 0,570 ; 3e-4 : 0,561 ; 1e-3 : 0,508 — l'optimum tombe a 1e-5, le cinquieme cran sur neuf, encadre de valeurs plus basses, donc sans alerte de bord. Monter jusqu'a 1e-3 etait necessaire : sur 500 phrases l'allure peut remonter, et un huitieme ou neuvieme cran gagnant aurait declenche l'alerte pour rien sur les 20 000 phrases de l'essai Colab. La valeur retenue sur la validation complete (17 610 phrases) est NON MESUREE : elle viendra de `resultats/v1_journal.txt`, apres l'essai Colab.

## 2026-12-16 — Les vecteurs de V1 sont standardises, calibres sur le train seul
Quoi : un `StandardScaler` ajuste par `partial_fit` sur les lots du train uniquement est applique aux vecteurs avant la tete ; la validation et le test rejouent le meme `transform`. `--normaliser aucun` revient aux vecteurs bruts, et le cache float16 reste brut sur disque, donc changer de mode ne recalcule aucun vecteur.
Pourquoi : reponse a une mesure, pas a une habitude. Les vecteurs de CamemBERT gelé n'ont pas la meme echelle selon la dimension — le 16/12, l'ecart-type par dimension va de 0,0626 a 1,5469 — et une descente de gradient a pas fixe converge moins bien sur des coordonnees desordonnees. calibre ailleurs que sur le train, le scaler importerait l'evaluation dans l'entree : c'est pour ca qu'il ne voit jamais la validation.
Effet : sur la meme mise au point (500 phrases de train, 500 de validation, graine 1, deux passes), F1 micro validation 0,622 a alpha 1e-5 avec standardisation contre 0,599 a 1e-4 sans, soit +0,023, et l'optimum quitte le bord de la grille. Ces deux chiffres viennent du meme petit ensemble : ils reglent le pipeline, pas le score V1. Le gain sur 20 000 phrases est NON MESURE.

## 2026-12-16 — La tete est un un-contre-tous, et sklearn garde le float32
Quoi : `SGDClassifier` entraine 31 classifieurs binaires independants (`coef_` fait 31 × 768) et l'etiquette rendue est celle qui marque le plus fort, ce n'est pas un softmax partage. Le dtype reellement employe, verifie le 16/12 avec scikit-learn 1.8.0 : `partial_fit` conserve le float32 recu. Les 482 889 vecteurs du train representent donc 1,38 Go s'ils sont empiles, 2,76 Go en float64, et la tete n'en manipule qu'un lot de 2 000 phrases a la fois.
Pourquoi : annoncer « float64, 3 Go » sans avoir regarde le dtype que la bibliotheque rend, c'etait un chiffre invente. Le script affiche desormais `coef_.dtype`, le volume correspondant et le pic reel par lot.
Effet : deux consequences consignees ligne par ligne. (1) `n_iter_` vaut 1 meme apres deux passes : seul `fit()` l'incremente, `partial_fit` empile les lots sans compter de tour ; le compteur verifiable est `t_`, 24 085 mises a jour pour 12 042 vecteurs vus deux fois. (2) avec `tol=None` aucun test de convergence n'est execute, donc `ConvergenceWarning` ne peut pas partir de la ; le script capte neanmoins les avertissements et ecrit le compte (0 mesure) pour que la ligne soit verifiee et pas supposee. Le un-contre-tous se retrouvera en V2, ou la tete affinee emploie un softmax multi-classes : la comparaison portera aussi la-dessus.

## 2026-12-16 — Le split test n'est charge qu'apres la ligne [gel]
Quoi : dans l'essai complet, `v1_baseline.py` ne lit plus les colonnes du test avant le reglage ; la premiere lecture intervient apres la ligne `[gel]`, chaque etape est chronometree (`[phase]`), et `resultats/v1_journal.txt` porte ces temps.
Pourquoi : la version du 16/12 affichait l'estimation memoire du test en chargeant `mots_test` et `etq_test` avant meme de regler alpha. Le contrat dit que le test ne sert qu'une fois : ouvrir ses etiquettes pour un affichage comptait deja comme une lecture.
Effet : le journal porte « [test] premiere et unique lecture des colonnes du split test, apres le gel d'alpha ». Le cache du tableau d'alpha (`v1_reglage_*.json`) et celui des poids (`v1_tete_*.npz`) font la meme chose pour les calculs : un alpha deja mesure n'est pas refait, et la ligne `[controle]` exige que la tete rechargee reproduise son F1 journalise — 0,5988 contre 0,5988 le 16/12 — sinon le script s'arrete au lieu de predire avec un cache louche.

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
