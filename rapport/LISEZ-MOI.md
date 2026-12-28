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
| `rapport_NER.tex` | la source unique, 571 lignes, aucun `\input` |
| `img/` | les 12 images du bundle (10 insérées, 2 non insérées : `docker.png`, `p19_0.png`) |
| `rapport_NER.pdf` | la compilation de cette source, 22 feuilles, annexes sur les feuilles 20 à 22 |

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
0, aucune ligne `!` dans le journal, aucune « Reference … undefined »,
`Output written on rapport_NER.pdf (22 pages)`.

Le PDF poussé dans ce dossier a été produit comme ci-dessus le 27/12/2026 à
21 h 36 (412 367 octets, sha256
`beebb35fdcd9bd4fb6fd414326946a3ebbed8f9e5ac3fd2a25a3762a56b83dcc`). Il
remplace le PDF du 26/12 (411 195 octets, 25 pages), dont le texte n'avait pas
été corrigé. pagination mesurée feuille par feuille avec `pypdf` : 22 feuilles
au total, le titre « 8 Annexes » tombe sur la feuille 20 (le sommaire l'annonce
en 19, parce que la couverture n'est pas numérotée), donc les annexes occupent
les feuilles 20 à 22 et le corps en occupe 19 — dans la fourchette 15-20 de
l'exigence 6.1. Quatre réglages purement typographiques ont été
nécessaires pour y tenir, aucun texte retiré : marges verticales 2,1 cm →
1,95 cm, interligne 1 → 0,96, hauteur de lignes de tableau 1,25 → 1,06, et
cinq figures plafonnées à 0,46 `textheight` (deux courbes à 0,5). Les faits de
développement se lisent dans l'historique Git et dans les journaux de
`resultats/`.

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
`aymane.py`. Depuis le 28/12/2026, ces CSV et les images de confusion ne sont plus
suivis dans `main` (environ 185 ko chacun) : la branche `eval`, qui lance les
commandes, les produit, les commite et les pousse, puis ils rentrent dans `main`
par sa fusion. Leur compte de lignes reste rejouable depuis les
`pred_v*_*.json`.

Les poids (`model.safetensors`, `crf.pt`) et les `pred_v*.json` ne sont pas
dans Git, volontairement. Voir la section « Poids corrigés » du README à la
racine.
