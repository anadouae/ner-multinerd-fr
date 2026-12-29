Rapport écrit — dossier `rapport/`

Mini-projet Deep Learning GI3 — NER MultiNERD fr — 2026-2027.
Équipe deux : Douae Elassal, Aymane Elouazzani Touhami.
Encadrant : Pr. Y. EL YOUNOUSSI.

Cet état est l'instantané du 29/12/2026 après la correction des commandes,
du manifeste CPU et du contrôle des saisies. `rapport_NER.tex` fait
79 399 octets, 603 lignes, sha256
`35a0a1657952098727e0efc17eec086d990514c5e4634bb791cc846e7b17423f`. Le PDF
recompilé fait 755 540 octets, sha256
`7935134fc01e9af67e3d6104911ebbcf93c21ce5b2ca7ef130207c31bd7e4810`, soit 24
feuilles. La source
part de la version réécrite du Résumé par l'équipe : quatre paragraphes séparés
par un `\vspace{0.3cm}`, un seul bloc `Table des matières`, et le §8.4 aligné sur
la fusion de la branche `eval` dans `main` du 28/12/2026. Cinq corrections de
présentation ont été ajoutées le 29/12, sans toucher à un seul chiffre : les
quatre tableaux de la section Déploiement ont reçu une légende (un `longtable`
sans `\caption` consomme quand même un numéro de tableau, ce qui faisait sauter
14 à 17 et numérotait les annexes 18 et 19 derrière un corps qui s'arrêtait à
13) ; la légende de la figure 2 dit que l'histogramme s'arrête à 128 mots ; la
commande `python tracer_alpha.py` rejoint le bloc de reproduction 8.3 ; les
neuf images insérées sont maintenant les copies octet pour octet des fichiers
suivis de `figures/`, alors que huit d'entre elles en étaient des copies
redimensionnées ; et trois options `height` abîmées ont été réparées.

## La réparation des figures 5, 6 et 7

Sur les lignes 299, 320 et 334, l'option s'écrivait `height=.44` suivi d'un
**tabulateur** puis `extheight`, au lieu de `height=.44\textheight`. Un
tabulateur à la place de `\` : la commande LaTeX `\t` avait été avalée par une
écriture de fichier en chaîne Python non brute, ailleurs préservée sur six des
neuf figures. XeLaTeX ne signale rien (0 ligne `!`), accepte une hauteur d'environ
2 points, et dessine donc l'image. La lecture de la matrice de placement dans le
PDF a donné la mesure exacte du dégât : 5,2 × 2,2 pt pour la figure 5 et
3,5 × 2,5 pt pour les figures 6 et 7, soit 1,8 mm de large, tandis que les six
autres figures se dessinent entre 318 et 356 pt. Après réparation, les mêmes
matrices lisent 12,2 × 5,1 cm pour la figure 5 et 12,6 × 8,9 cm pour les figures
6 et 7, avec le rapport hauteur sur largeur des PNG (2,400 et 1,406).
Conséquence mesurée : le document passe de 23 à 24 feuilles, la figure 7
occupant sa propre page. Le corps reste à 19 pages numérotées, l'allongement
tombe dans les annexes, qui passent de trois feuilles à quatre.

## Contenu

| Fichier | Rôle |
|---|---|
| `rapport_NER.tex` | la source unique, 603 lignes, aucun `\input` |
| `img/` | les 12 images du bundle (10 insérées, 2 non insérées : `docker.png`, `p19_0.png`) |
| `rapport_NER.pdf` | la compilation de cette source, 755 540 octets, 24 feuilles |
| `CONTENU.txt` | le sha256 des 15 autres fichiers de l'archive, lui-même exclu |

Pagination mesurée feuille par feuille sur le PDF ci-joint, pied de page lu avec
`pypdf` : la couverture ne porte pas de numéro, `Résumé` porte le numéro 1, le
titre `8 Annexes` est porté par la feuille 21 (numéro 20), et les annexes courent
ensuite jusqu'à la feuille 24 (numéro 23). Le corps avant les annexes tient 19
pages numérotées. Le remplacement des images n'avait déplacé aucune page (les
neuf fichiers ont le même rapport hauteur sur largeur que les copies qu'ils
remplacent, à 0,001 près) ; c'est la réparation des trois `height` qui a ajouté
une feuille, la figure 7 ne tenant plus avec sa voisine.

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
sommaire et les renvois. Le contrôle fait le 29/12/2026 à 15 h 18 avec MiKTeX
25.12 : trois passages, code de sortie 0 à chaque fois, aucune ligne `!` dans le
journal, aucune référence croisée indéfinie, `Tableau 1` à `Tableau 19` et
`Figure 1` à `Figure 9` continus dans le texte rendu, et
`Output written on rapport_NER.pdf (24 pages)`. Un seul avertissement subsiste,
`Font shape TU/lmmono10-regular.otf(0)/b/n undefined` : le `\textbf` posé sur du
`\texttt` retombe sur la forme normale, sans débordement visible. Le journal
signale 12 `Overfull \hbox`, tous inférieurs à 3,61766 pt (1,3 mm) et situés dans
les alignements de tableaux ou sur des noms de fichiers `texttt` : aucun ne
dépasse de la marge de façon visible, et aucun `Overfull \vbox`.

Un journal propre ne prouve pas qu'une figure est lisible : XeLaTeX dessinait les
figures 5, 6 et 7 à 2 points sans écrire une seule ligne d'erreur. Le contrôle qui
voit ça lit, dans chaque page du PDF, le rectangle passé à l'opérateur `cm` avant
`Do` (10 images placées, entre 141 et 356 pt de large) et compare ce rapport aux
pixels du PNG.

Les sorties de compilation (`.aux`, `.log`, `.out`, `.toc`, `passe_*.txt`) ne
sont pas dans Git : elles se régénèrent.
