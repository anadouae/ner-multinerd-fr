# Decisions du projet

Une entree = trois lignes : quoi, pourquoi, date. Le fichier se relit au jury.

## 2026-12-10 — La baseline est CamemBERT gele + regression logistique
Quoi : le modele de comparaison (V1) ne met pas le Transformer a jour, seule la tete apprend.
Pourquoi : la fiche definit V1 ainsi, et le cout est un seul passage.
Effet : tout gain ulterieur est mesure contre ce chiffre, pas contre du vide.

## 2026-12-10 — max_len fixe a 128
Quoi : les phrases sont tronquees a 128 sous-mots.
Pourquoi : 147 phrases sur 140 880 depassent 128 sous-mots CamemBERT (recompte du 13/12). La fiche annonce 21 : c'est le meme seuil mesure en mots entiers, pas en sous-mots.
Effet : aucune information notable n'est perdue, et la memoire reste tenue.

## 2026-12-10 — Une graine pour la baseline, trois seulement si le temps reste
Quoi : la baseline est jouee une fois.
Pourquoi : trois graines multiplient le temps GPU par trois sans rien apprendre de plus.
Effet : le budget GPU est garde pour les variantes comparees.

## 2026-12-10 — Le split test reste ferme jusqu'a la fin
Quoi : aucun reglage ne se decide sur le test.
Pourquoi : le fiche prevoit une evaluation unique du test.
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
