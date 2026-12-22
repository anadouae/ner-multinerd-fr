# Passation

## Limites connues

1. Dates. Le modèle, pour le type TIME, reconnaît parfois une année seule. Sur les phrases de contrôle du 22/12, « Elle est née en 1867. » a donné `1867` = `B-TIME`, et « La réunion aura lieu en mars 2024. » a donné `2024` = `B-TIME` avec `mars` = `O`. Il n’a pas reconnu la date complète « 14 juillet 1789 » : les trois mots sont restés `O`. Cause constatée dans le corpus, comptée le 22/12 sur les mots de 4 chiffres entre 1000 et 2099, et sur les suites jour + mois + année : dans le train, 32 047 années sur 49 801 sont étiquetées O et 16 557 TIME ; 1 738 dates complètes sur 2 055 sont entièrement O. Dans la validation, 3 632 années sur 6 275 sont étiquetées O et 2 594 TIME ; 102 dates complètes sur 124 sont entièrement O. Le modèle a appris ces annotations. Ce sont des mesures sur le train et la validation, jamais sur le test.

2. Majuscules. Sans majuscule, les noms propres ne sont pas reconnus. Exemple isolé, pas un résultat : « hier j'ai vu emmanuel macron à lyon avec le Titanic de Cameron. » n’a pas donné `emmanuel`, `macron` ni `lyon`. La même phrase avec majuscules, « Hier j'ai vu Emmanuel Macron à Lyon avec le Titanic de Cameron. », a donné `Emmanuel Macron` = PER et `Lyon` = LOC.

3. Domaine. Le modèle a été entraîné sur Wikipédia et Wikinews, donc les textes familiers ou avec fautes sont moins bien traités.

4. Troncature à 128 sous-mots. Un mot rogné reçoit O. Chiffres de `resultats/troncatures.txt`, comptés le 16/12 par `prepare.py` : train, 147 phrases au-dessus de 128 sous-mots, 140 phrases avec au moins un mot perdu, 2 927 mots perdus, 242 étiquettes d’entité détruites ; validation, 26 phrases au-dessus de 128 sous-mots, 26 phrases avec au moins un mot perdu, 424 mots perdus, 13 étiquettes d’entité détruites.
