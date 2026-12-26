Rapport écrit — dossier `rapport/`

Mini-projet Deep Learning GI3 — NER MultiNERD fr — 2026-2027.
Équipe deux : Douae Elassal, Aymane Elouazzani Touhami.
Encadrant : Pr. Y. EL YOUNOUSSI.

LA RÉDACTION CONTINUE. Cet état est un instantané du 26/12/2026 à 22 h 21 :
`rapport_NER.tex` fait 69 323 octets, sha256
`62660233166d4161300e408a730162d2aa70f645cd67e63485d620549a0bc9aa`.
La version rendue le 04/01/2027 sera poussée par-dessus.

## Contenu

| Fichier | Rôle |
|---|---|
| `rapport_NER.tex` | la source unique, 568 lignes, aucun `\input` |
| `img/` | les 12 images du bundle (10 insérées, 2 non insérées : `docker.png`, `p19_0.png`) |
| `rapport_NER.pdf` | la compilation de cette source, 25 pages |

Les sorties de compilation (`.aux`, `.log`, `.out`, `.toc`) ne sont pas dans
Git : elles se régénèrent.

## Recompiler

Le préambule charge `fontspec` : il faut **XeLaTeX**, pas pdfLaTeX. Les polices
demandées sont TeX Gyre Termes et Latin Modern, livrées avec MiKTeX et TeX
Live. Aucune police système n'est requise.

```bash
cd rapport
xelatex rapport_NER.tex
xelatex rapport_NER.tex
xelatex rapport_NER.tex
```

Le premier passage écrit `rapport_NER.toc`, les deux suivants stabilisent le
sommaire et les renvois. Le contrôle fait ici : trois passages, code de sortie
0, aucune ligne `!` dans le journal, `Output written on rapport_NER.pdf
(25 pages)`.

Le PDF poussé dans ce dossier a été produit comme ci-dessus le 26/12/2026 à
22 h 24 (411 195 octets). Son texte a été comparé page à page à celui du
fichier `rapport_NER_latex_corrige_2612.pdf` (411 199 octets, sha256
`6818378c94695cdda613272aac57ed5d473dc83d21c9edba99cb8e3a0414ce8b`,
25 pages) : identique sur les 25 pages. L'écart de 4 octets vient de
l'horodatage interne du PDF.

Les chemins d'images sont relatifs à ce dossier, donc la compilation se lance
depuis `rapport/`, pas depuis la racine du dépôt.

## Structure

Couverture institutionnelle, résumé, sommaire, puis 7 sections (Introduction,
Données, Méthodologie, Résultats, Analyse et discussion, Déploiement,
Conclusion) et les annexes : répartition des tâches, déclaration d'usage des
outils d'IA générative (exigence 5.7 du sujet), commandes de reproduction,
inventaire des fichiers de preuve, références.

## Reprendre les chiffres cités

Aucune valeur du rapport n'est inventée. Chaque nombre se relit dans un fichier
déjà présent sur `main` :

| Ce que dit le rapport | Où le vérifier |
|---|---|
| V1 micro 0,774 (P 0,802 / R 0,749), macro 0,479 | `resultats/eval_v1.txt` |
| V2 micro 0,913 (P 0,916 / R 0,910), macro 0,748 | `resultats/eval_v2_corrige.txt` |
| V3 micro 0,912 (P 0,914 / R 0,909), macro 0,741 | `resultats/eval_v3_corrige.txt` |
| V2 207 transitions invalides, V3 0, V1 3 138 | `resultats/iob2_corrige.txt` |
| 8 époques V2, 6 époques V3, pertes et F1 | `resultats/v2_metriques.json`, `resultats/v3_metriques.json` |
| troncatures à 128 sous-mots | `resultats/troncatures.txt` |
| latence CPU | `resultats/latence.txt` |
| intégrité du corpus, empreintes | `resultats/integrite_corpus.txt` |
| grille d'alpha V1 (0,762 au meilleur cran) | `resultats/v1_journal.txt` |

Les 5 915 lignes d'erreurs V2, 6 006 V3 et 16 853 V1 viennent des fichiers
`erreurs_v1.csv`, `erreurs_v2.csv`, `erreurs_v3.csv` produits par
`aymane.py`. Ces CSV restent hors Git (livrables de la phase 6, ~185 ko
chacun) : leur compte de lignes est rejouable depuis les `pred_v*_*.json`.

Les poids (`model.safetensors`, `crf.pt`) et les `pred_v*.json` ne sont pas
dans Git, volontairement. Voir la section « Poids corrigés » du README à la
racine.
