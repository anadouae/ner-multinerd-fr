"""Calque anime de fond de la demonstration Streamlit.

L'animation reprend la demo CSS 3D « gates » d'Ana Tudor (codepen.io/thebabydino).
Le Pug et le SCSS d'origine sont compiles a la main dans ce module : aucune
dependance, aucun JavaScript, aucune requete reseau.

Trois ecarts assumés avec la demo d'origine, qui sont incompatibles avec une
page Streamlit :
- le corps de page n'est plus touche (pas de overflow:hidden ni de 100vh,
  sans quoi la page ne defilerait plus) ;
- le fond bleu plein #319eea et les deux phrases commemorative sont retires ;
- les flous (filter: blur) sont supprimes, ils coutent cher en CPU et ne se
  voient plus a l'opacite du calque.
"""

import random

N = 5
OPACITE = 0.16
TAILLE_EM = 12

# Tires au sort figes : le fond est identique a chaque chargement, donc les
# captures d'ecran de la soutenance restent reproductibles.
HASARD = random.Random(20261226)


def _tirages():
    """Une entree par case : (animee, (tr, dt, to, cx) ou None)."""
    unites = []
    for _ in range(N * N):
        animee = bool(HASARD.getrandbits(1))
        reglage = None
        if animee:
            tr = round(5 + 3 * HASARD.random(), 2)
            dt = round(-tr * HASARD.random(), 2)
            to = round(1 + HASARD.random(), 2)
            cx = round(0.25 + 0.75 * HASARD.random(), 2)
            reglage = (tr, dt, to, cx)
        unites.append((animee, reglage))
    return unites


UNITES = _tirages()


def html_fond():
    """Les 25 portiques, plus les cubes pour les cases animees."""
    cases = []
    for animee, _ in UNITES:
        cube = (
            '<div class="cube shdw"><div class="half"></div>'
            '<div class="half"></div></div>'
            if animee
            else ""
        )
        cases.append(
            f'<div class="unit{" anim" if animee else ""}">{cube}'
            '<div class="gate shdw"><div class="inner later">'
            '<div class="side"></div><div class="side"></div>'
            '<div class="side"></div></div><div class="front"></div>'
            '<div class="outer later"></div></div></div>'
        )
    return (
        '<div class="ner-fond"><div class="a3d" aria-hidden="true">'
        + "".join(cases)
        + "</div></div>"
    )


_GRILLE = "\n".join(
    f".ner-fond .unit:nth-child({N}n + {i + 1}) {{ --i: {i} }}\n"
    f".ner-fond .unit:nth-child(n + {N * i + 1}) {{ --j: {i} }}"
    for i in range(N)
)

_REGLAGES = "\n".join(
    ".ner-fond .unit:nth-child({0}) {{ --tr: {1}s; --dt: {2}s; "
    "--to: {3}s; --cx: {4} }}".format(position, *reglage)
    for position, (_, reglage) in enumerate(UNITES, start=1)
    if reglage
)

OMBRE = (
    "--int: Max(0, calc(var(--sum) - .5));\n"
    "  --mod: calc(var(--sum) - var(--int));\n"
    "  --abs: Max(calc(.5 - var(--mod)), calc(var(--mod) - .5));\n"
    "  --k: calc(1 - 2*var(--abs));\n"
    "  color: hsl(200, var(--sat, 75%), calc(63% - var(--k, -.1)*50%));\n"
    "  background: currentcolor;"
)

FACE = (
    "transform: rotate3d(var(--vi), var(--vj), 0, calc(var(--s)*.5turn)) "
    "translatez(var(--z, 1em));"
)

CSS_FOND = f"""
@property --d {{ syntax: '<length>'; initial-value: 0px; inherits: true }}
@property --p {{ syntax: '<number>'; initial-value: 0; inherits: true }}
@property --int {{ syntax: '<integer>'; initial-value: 0; inherits: true }}
@property --f {{ syntax: '<number>'; initial-value: 0; inherits: true }}

.ner-fond {{
  position: fixed;
  inset: 0;
  z-index: -1;
  display: grid;
  overflow: hidden;
  pointer-events: none;
  opacity: {OPACITE};
}}
.ner-fond div {{ display: grid; --vi: 0; --vj: calc(1 - var(--vi)); transform-style: preserve-3d }}
.ner-fond div, .ner-fond *::before, .ner-fond *::after {{ grid-area: 1/ 1 }}
.ner-fond .side, .ner-fond *::before, .ner-fond *::after {{
  --not-s: calc(1 - var(--s));
  --sgn-s: calc(2*var(--s) - 1);
  backface-visibility: hidden;
}}
.ner-fond .side:nth-child(1), .ner-fond *::before {{ --s: 0 }}
.ner-fond .side:nth-child(3), .ner-fond *::after {{ --s: 1 }}
.ner-fond .a3d {{
  --n: {N};
  font-size: {TAILLE_EM}px;
  grid-gap: 9em;
  grid-template: 6em/ repeat(var(--n), 6em);
  place-self: center;
  transform: rotatex(-35deg) rotatey(45deg);
}}
.ner-fond .unit {{
  --f: .5;
  --m: calc(.5*(var(--n) - 1));
  grid-area: 1/ calc(var(--i) + 1);
  transform: translatez(calc((var(--j) - var(--m))*15em)) rotatey(calc(var(--p, 0)*1turn));
}}
{_GRILLE}
{_REGLAGES}
.ner-fond .anim {{
  animation: ner-p var(--tr) cubic-bezier(var(--cx), calc(-1*var(--cx)), calc(1 - var(--cx)), calc(1 + var(--cx))) var(--dt) infinite alternate,
    ner-osc var(--to) ease-in-out infinite alternate;
}}
@keyframes ner-p {{ 0%, 25% {{ --p: 0 }} 75%, 100% {{ --p: .5 }} }}
@keyframes ner-osc {{ 0%, 35% {{ --d: -3em }} 65%, 100% {{ --d: 3em }} }}
.ner-fond .shdw::before {{
  transform: translatey(3.75em) rotatex(90deg);
  background: radial-gradient(rgba(0, 0, 0, .5), transparent);
  content: '';
}}
.ner-fond .cube {{ --vi: 1; --sat: 62%; place-self: center; width: 2em; height: 2em; transform: translatez(var(--d)) }}
.ner-fond .half {{ --dir: 0; transform: rotatey(calc(var(--dir)*90deg)) }}
.ner-fond .half:nth-child(2) {{ --dir: 1 }}
.ner-fond .cube::after {{ --s: .5; {FACE} {OMBRE} content: '' }}
.ner-fond .half::before, .ner-fond .half::after {{
  --sum: calc(var(--p) + .5*var(--s) + .25*var(--dir) + 1);
  {FACE}
  {OMBRE}
  content: '';
}}
.ner-fond .gate {{ animation: ner-f calc(.5*var(--to)) ease-in-out infinite alternate }}
@keyframes ner-f {{ 0%, 35% {{ --f: .35 }} 100% {{ --f: .75 }} }}
.ner-fond .gate::before {{ align-self: center; height: 1.5em }}
.ner-fond .later {{
  --lat-w: 6em;
  --sgn-e: calc(2*var(--e) - 1);
  grid-auto-flow: column;
  justify-content: center;
  place-self: center;
  width: var(--lat-w);
  height: 1.5em;
  transform: translatey(calc(-.5*var(--sgn-e)*var(--lat-w))) rotatex(90deg);
  {OMBRE}
}}
.ner-fond .outer {{ --e: 1; grid-gap: 6em }}
.ner-fond .outer::before, .ner-fond .outer::after {{ content: '' }}
.ner-fond .front::before, .ner-fond .front::after {{
  --z: .75em;
  --sum: calc(var(--p) + var(--s)*.5 + 1);
  {FACE}
  {OMBRE}
  border: solid calc(.5*(1 - var(--f))*6em) currentcolor;
  background: transparent;
  content: '';
}}
.ner-fond .inner {{ --e: 0; --lat-w: calc(var(--f)*6em) }}
.ner-fond .later .side, .ner-fond .later::before, .ner-fond .later::after {{
  --sum: calc(var(--p) + .25 + .5*(var(--e) - var(--sgn-e)*var(--s)) + 1);
  grid-area: initial;
  width: inherit;
  transform-origin: calc(var(--not-s)*100%);
  transform: rotatey(calc(var(--sgn-s)*var(--sgn-e)*90deg));
  {OMBRE}
}}
.ner-fond .side {{ --sum: calc(var(--p) + .25 + .5*var(--s) + 1) }}
.ner-fond .anim .side:nth-child(2) {{ overflow: hidden }}
.ner-fond .anim .side:nth-child(2)::after {{
  place-self: center;
  width: 2em;
  height: 2em;
  transform: translatey(var(--d));
  background: radial-gradient(#000, transparent);
  content: '';
}}
.ner-fond .anim .side::before {{
  margin: 3px 0;
  background: linear-gradient(45deg, hotpink 15%, gainsboro, gold 85%);
  animation: ner-glow calc(.5*var(--to)) ease-out infinite alternate;
  content: '';
}}
@keyframes ner-glow {{ 0%, 35% {{ opacity: 0 }} 70%, 100% {{ --f: .75 }} }}

/* ".stApp" ne doit pas etre positionne ici : stAppViewContainer est en position
   absolute, sa hauteur se resoudrait contre .stApp, qui retombe a 0 et masque
   toute la page derriere le calque. */
/* Sans ces fonds transparents, un conteneur Streamlit repeint par-dessus le calque. */
.stApp,
[data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stMainBlockContainer"], .block-container,
[data-testid="stVerticalBlock"] {{ background: transparent }}
/* Le conteneur Streamlit qui porte le calque ne doit rien reserver dans la page. */
.stHtml:has(> .ner-fond),
.stHtml:has(> div > .ner-fond) {{ display: contents }}
div[data-testid="stElementContainer"]:has(.ner-fond) {{ margin: 0; padding: 0; height: 0 }}
@media (prefers-reduced-motion: reduce) {{ .ner-fond {{ display: none }} }}
"""
