Rapport écrit — dossier `rapport/`

Mini-projet Deep Learning GI3 — NER MultiNERD fr — 2026-2027.
Équipe deux : Douae Elassal, Aymane Elouazzani Touhami.
Encadrant : Pr. Y. EL YOUNOUSSI.

Cet état est l'instantané du 29/12/2026 à 11 h 55. `rapport_NER.tex` n'a pas
bougé depuis 09 h 40 : 79 029 octets, 598 lignes, sha256
`af060c0ab2a9fb9a59a6457af2fe0c073a68cb12d437c531da1a92c05aedf32a`. Le PDF
recompilé fait 754 417 octets, sha256
`9e7b0eac9821ca66ac43102562f059649bd2c243744fb60011b0bf22bb39fa78`. La source
part de la version réécrite du Résumé par l'équipe : quatre paragraphes séparés
par un `\vspace{0.3cm}`, un seul bloc `Table des matières`, et le §8.4 aligné sur
la fusion de la branche `eval` dans `main` du 28/12/2026. Quatre corrections de
présentation ont été ajoutées le 29/12, sans toucher à un seul chiffre : les
quatre tableaux de la section Déploiement ont reçu une légende (un `longtable`
sans `\caption` consomme quand même un numéro de tableau, ce qui faisait sauter
14 à 17 et numérotait les annexes 18 et 19 derrière un corps qui s'arrêtait à
13) ; la légende de la figure 2 dit que l'histogramme s'arrête à 128 mots ; la
commande `python tracer_alpha.py` rejoint le bloc de reproduction 8.3 ; et les
neuf images insérées sont maintenant les copies octet pour octet des fichiers
suivis de `figures/`, alors que huit d'entre elles en étaient des copies
redimensionnées. La version rendue le 04/01/2027 sera poussée par-dessus.

## Contenu

| Fichier | Rôle |
|---|---|
| `rapport_NER.tex` | la source unique, 598 lignes, aucun `\input` |
| `img/` | les 12 images du bundle (10 insérées, 2 non insérées : `docker.png`, `p19_0.png`) |
| `rapport_NER.pdf` | la compilation de cette source, 754 417 octets, 23 feuilles |
| `CONTENU.txt` | le sha256 des 15 autres fichiers de l'archive, lui-même exclu |

Pagination mesurée sur le PDF ci-joint : la couverture ne porte pas de numéro,
`Résumé` porte le numéro 1, et la section `Annexes` commence page 20 (feuille
21). Le corps hors annexes tient donc 19 pages numérotées, dans la fourchette
« 15 à 20 pages, hors annexes » du §6.1 du sujet. Le remplacement des images n'a
déplacé aucune page : les neuf fichiers ont le même rapport hauteur sur largeur
que les copies qu'ils remplacent, à 0,001 près.

## D'où viennent les neuf figures

Chaque image insérée est la copie exacte, octet pour octet, d'un fichier suivi
dans `main`. Le contrôle est le sha256 des deux fichiers, pas une ressemblance
visuelle.

| Figure | dans `img/` | fichier suivi | écrit par |
|---|---|---|---|
| 1 | `p5_0.png` | `figures/types.png` | `eda.py` |
| 2 | `p6_0.png` | `figures/longueurs.png` | `eda.py` |
| 3 | `p7_0.png` | `figures/equilibre.png` | `eda.py` |
| 4 | `p9_0.png` | `figures/alpha_v1.png` | `tracer_alpha.py` |
| 5 | `p12_0.png` | `figures/f1_par_categorie.png` | `aymane.py` |
| 6 | `p13_0.png` | `figures/courbes_v2_completes.png` | `v2_finetune.py` |
| 7 | `p14_0.png` | `figures/courbes_v3_completes.png` | `v3_crf.py` |
| 8 | `p16_0.png` | `figures/confusion_v3.png` | `aymane.py` |
| 9 | `p17_0.png` | `figures/confusion_v2.png` | `aymane.py` |

Sept des neuf se régénèrent sur un simple CPU : `eda.py` relit le corpus,
`tracer_alpha.py` relit les neuf lignes `[reglage] alpha=` de
`resultats/v1_journal.txt`, et `aymane.py` relit les trois
`resultats/pred_v*.json` suivis dans `main`. Les figures 6 et 7 demandent le T4,
puisque `v2_finetune.py` et `v3_crf.py` rejoueraient l'entraînement.
`aymane.py` nomme ses deux matrices par `f"confusion_{modele.lower()}.png"`, ce
qui échappe à une recherche sur le nom littéral du fichier. Aucune des neuf
images n'est dessinée à la main ni capturée à l'écran.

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
sommaire et les renvois. Le contrôle fait le 29/12/2026 à 11 h 55 avec MiKTeX
25.12 : trois passages, code de sortie 0 à chaque fois, aucune ligne `!` dans le
journal, aucune référence croisée indéfinie, `Tableau 1` à `Tableau 19` et
`Figure 1` à `Figure 9` continus dans le texte rendu, et
`Output written on rapport_NER.pdf (23 pages)`. Un seul avertissement subsiste,
`Font shape TU/lmmono10-regular.otf(0)/b/n undefined` : le `\textbf` posé sur du
`\texttt` retombe sur la forme normale, sans débordement visible. Le journal
signale 12 `Overfull \hbox`, tous inférieurs à 3,61766 pt (1,3 mm) et situés dans
les alignements de tableaux ou sur des noms de fichiers `texttt` : aucun ne
dépasse de la marge de façon visible, et aucun `Overfull \vbox`.

Les sorties de compilation (`.aux`, `.log`, `.out`, `.toc`, `passe_*.txt`) ne
sont pas dans Git : elles se régénèrent.
