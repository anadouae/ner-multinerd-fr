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
