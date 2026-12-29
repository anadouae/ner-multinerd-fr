Rapport écrit — dossier `rapport/`

Mini-projet Deep Learning GI3 — NER MultiNERD fr — 2026-2027.
Équipe deux : Douae Elassal, Aymane Elouazzani Touhami.
Encadrant : Pr. Y. EL YOUNOUSSI.

Cet état est l'instantané du 29/12/2026 à 09 h 40 : `rapport_NER.tex` fait
79 029 octets, 598 lignes, sha256
`af060c0ab2a9fb9a59a6457af2fe0c073a68cb12d437c531da1a92c05aedf32a`. La source
part de la version réécrite du Résumé par l'équipe : quatre paragraphes séparés
par un `\vspace{0.3cm}`, un seul bloc `Table des matières`, et le §8.4 aligné sur
la fusion de la branche `eval` dans `main` du 28/12/2026. Trois corrections de
présentation ont été ajoutées le 29/12 au matin, sans toucher à un seul chiffre :
les quatre tableaux de la section Déploiement ont reçu une légende (un
`longtable` sans `\caption` consomme quand même un numéro de tableau, ce qui
faisait sauter 14 à 17 et numérotait les annexes 18 et 19 derrière un corps qui
s'arrêtait à 13) ; la légende de la figure 2 dit que l'histogramme s'arrête à
128 mots ; la commande `python tracer_alpha.py` rejoint le bloc de reproduction
8.3. La version rendue le 04/01/2027 sera poussée par-dessus.

## Contenu

| Fichier | Rôle |
|---|---|
| `rapport_NER.tex` | la source unique, 598 lignes, aucun `\input` |
| `img/` | les 12 images du bundle (10 insérées, 2 non insérées : `docker.png`, `p19_0.png`) |
| `rapport_NER.pdf` | la compilation de cette source, 459 307 octets, 23 feuilles |
| `CONTENU.txt` | le sha256 des 15 autres fichiers de l'archive, lui-même exclu |

Pagination mesurée sur le PDF ci-joint : la couverture ne porte pas de numéro,
`Résumé` porte le numéro 1, et la section `Annexes` commence page 20 (feuille
21). Le corps hors annexes tient donc 19 pages numérotées, dans la fourchette
« 15 à 20 pages, hors annexes » du §6.1 du sujet.

## D'où viennent les neuf figures

Huit se régénèrent depuis un script suivi dans `main` : `eda.py` pour les
figures 1 à 3, `v2_finetune.py` et `v3_crf.py` pour 6 et 7, `aymane.py` pour 5,
8 et 9. La figure 4 (courbe d'alpha) vient de `tracer_alpha.py`, à la racine du
dépôt : le script relit les neuf points de `resultats/v1_journal.txt`, écrit
`figures/alpha_v1.png`, et `img/p9_0.png` en est une copie octet pour octet.
Aucune des neuf images n'est dessinée à la main.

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
sommaire et les renvois. Le contrôle fait le 29/12/2026 à 09 h 40 avec MiKTeX
25.12 : trois passages, code de sortie 0 à chaque fois, aucune ligne `!` dans le
journal, aucune référence croisée indéfinie, et
`Output written on rapport_NER.pdf (23 pages)`. Un seul avertissement subsiste,
`Font shape TU/lmmono10-regular.otf/b/n undefined` : le `LaTeX\textbf{...}` en
`\texttt` retombe sur la police normale, sans débordement visible. Le journal
signale 12 `Overfull \hbox`, tous inférieurs à 3,62 pt (1,3 mm) et situés dans
les alignements de tableaux ou sur des noms de fichiers `texttt` : aucun ne
dépasse de la marge de façon visible, et aucun `Overfull \vbox`. Le PDF rendu
porte le sha256
`e756c8af9ab7d9f70b2e023b7f146797b6313816ef09130f3152abc057757044`.

Les sorties de compilation (`.aux`, `.log`, `.out`, `.toc`) ne sont pas dans
Git : elles se régénèrent.
