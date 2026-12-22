# Passation

Document pour Aymane. Les chiffres viennent de fichiers déjà mesurés. Les
exemples de phrases sont des contrôles isolés, pas des scores.

## Formats des fichiers

CSV d'extraction : colonnes `entite`, `type`, `debut`, `fin`. Encodage UTF-8
avec BOM (`utf-8-sig`). Le bouton Analyser écrit déjà ce fichier. Exporter CSV
le réécrit.

JSON : un objet avec `texte` et `entites`. Chaque entité a `texte`, `type`,
`debut`, `fin`. Les accents sont conservés (`ensure_ascii=False`).

Positions : indices de caractères dans le texte d'origine, début inclus, fin
exclue. Exemple rejoué le 22/12 au soir : dans « Marie Curie est née à Varsovie
en 1867. », `Marie Curie` occupe 0–11 et `Varsovie` occupe 22–30.

Recherche : la clé est le texte en minuscules, espaces multiples réduits à un
seul. La forme d'origine reste affichée. Les fichiers lus sont des `.txt`.
Un fichier qui n'est pas en UTF-8 est lu en latin-1 et un message le dit.

Cache : la clé est le texte de la phrase. La console écrit
`cache : N succès / M appels`.

## Commandes pour relancer

Ne pas relire le test. Un `pred_v*.json` déjà présent arrête le script.

```bash
python labels.py
python data.py
python eda.py
python compter_types.py
python prepare.py
python v1_baseline.py --graine 1 --batch 32 --passes 2 --normaliser standard
python v2_finetune.py --epochs 3 --output_dir modeles/v2_complet
python v3_crf.py --epochs 3 --depart modeles/v2_complet/meilleur --output_dir modeles/v3_echelle_complet
python eval.py resultats/pred_v1.json
python eval.py resultats/pred_v2.json
python eval.py resultats/pred_v3.json
python controler_iob2.py resultats/pred_v1.json resultats/pred_v2.json resultats/pred_v3.json
python app.py --poids CHEMIN --modele v3 --test
python app.py --poids CHEMIN --modele v3 --port 7860
```

Sur ce poste, le 22/12 au soir, la démo a été lancée avec
`--poids E:\poids_v3_echelle_complet --modele v3`. Les poids V2 du 22/12 ne
sont pas sur le poste : la commande `--modele v2` n'a pas été rejouée ce soir.
`non testé` pour un relancement V2 avec les poids du 22/12.

Les commandes V1, V2 et V3 ci-dessus décrivent l'échelle du 22/12. Elles n'ont
pas été relancées ce soir : les modèles ne sont pas réentraînés.

## Temps mesurés

Uniquement les temps écrits dans les journaux de l'échelle du 22/12.

| Essai | Journal | Temps |
|---|---|---|
| V1, réglage d'alpha sur la validation | `resultats/v1_journal_echelle_complet.txt` | 3965.7 s |
| V1, total de l'essai | même journal | 4041.5 s |
| V2, entraînement | `resultats/v2_journal_echelle_complet.txt` | 2143.6 s |
| V3, entraînement | `resultats/v3_journal_echelle_complet.txt` | 2602.8 s |

Aucun autre temps n'est ajouté ici.

## Problèmes rencontrés

- Le disque C: a été trop juste pour y poser les poids. Les poids V3 de la
  démo sont sur `E:\poids_v3_echelle_complet`. Les caches de la démo vont aussi
  sur E:.
- `modeles/v3/meilleur` du dépôt n'a pas `model.safetensors`.
- `modeles/v2/meilleur` est l'ancien V2 à 20 000 phrases. Il ne sert pas à
  comparer avec le V3 du 22/12.
- Les poids V2 du 22/12 ne sont pas sur le poste.
- La copie Drive des poids du 22/12 n'est pas confirmée.
- La démo n'est pas publiée sur Hugging Face. La phase D n'est pas faite.
- Le bouton Analyser écrit le CSV tout de suite. Le fichier apparaît donc
  avant le clic sur Exporter CSV.
- Dans la phrase de la soutenance, `1867` n'est pas détecté. Voir les
  observations ci-dessous.

## Limites connues

1. Dates. Le modèle, pour le type TIME, reconnaît parfois une année seule. Sur les phrases de contrôle du 22/12, « Elle est née en 1867. » a donné `1867` = `B-TIME`, et « La réunion aura lieu en mars 2024. » a donné `2024` = `B-TIME` avec `mars` = `O`. Il n’a pas reconnu la date complète « 14 juillet 1789 » : les trois mots sont restés `O`. Cause constatée dans le corpus, comptée le 22/12 sur les mots de 4 chiffres entre 1000 et 2099, et sur les suites jour + mois + année : dans le train, 32 047 années sur 49 801 sont étiquetées O et 16 557 TIME ; 1 738 dates complètes sur 2 055 sont entièrement O. Dans la validation, 3 632 années sur 6 275 sont étiquetées O et 2 594 TIME ; 102 dates complètes sur 124 sont entièrement O. Le modèle a appris ces annotations. Ce sont des mesures sur le train et la validation, jamais sur le test.

2. Majuscules. Sans majuscule, les noms propres ne sont pas reconnus. Exemple isolé, pas un résultat : « hier j'ai vu emmanuel macron à lyon avec le Titanic de Cameron. » n’a pas donné `emmanuel`, `macron` ni `lyon`. La même phrase avec majuscules, « Hier j'ai vu Emmanuel Macron à Lyon avec le Titanic de Cameron. », a donné `Emmanuel Macron` = PER et `Lyon` = LOC.

3. Domaine. Le modèle a été entraîné sur Wikipédia et Wikinews, donc les textes familiers ou avec fautes sont moins bien traités.

4. Troncature à 128 sous-mots. Un mot rogné reçoit O. Chiffres de `resultats/troncatures.txt`, comptés le 16/12 par `prepare.py` : train, 147 phrases au-dessus de 128 sous-mots, 140 phrases avec au moins un mot perdu, 2 927 mots perdus, 242 étiquettes d’entité détruites ; validation, 26 phrases au-dessus de 128 sous-mots, 26 phrases avec au moins un mot perdu, 424 mots perdus, 13 étiquettes d’entité détruites.

## Observations à vérifier par Aymane

Exemples isolés, pas des résultats. Rejoués le 22/12 au soir sur la démo V3,
poids `E:\poids_v3_echelle_complet`.

- « 1867 » non détecté dans la phrase de Marie Curie : « Marie Curie est née à Varsovie en 1867. » a donné `Marie Curie` = PER et `Varsovie` = LOC. `1867` est absent du tableau.
- « Pierre » étiqueté MYTH dans « C'est Pierre qui parle. » : le tableau a donné `Pierre` = MYTH, positions 6–12.

La même soirée, « Elle est née en 1867. » a donné `1867` = TIME. Une année
seule est donc parfois reconnue, pas toujours.
