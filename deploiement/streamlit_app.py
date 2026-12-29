"""Page Streamlit de la demonstration NER francaise.

Le modele charge est V3, avec la CRF de v3_crf.py.
Au demarrage, les poids sont telecharges depuis le depot Hugging Face public
douaeelassal/ner-multinerd-fr-v3, comme la demo Gradio sur un Space.

Tout le HTML et tout le CSS de la page sont ici. Cloud recharge le script
d'entree a chaque session mais garde parfois un module importe perime : un style
place dans app.py ou en_tete.py peut ne jamais arriver au navigateur.

Les positions sont des indices de caracteres, fin exclue.
Le journal des requetes garde la longueur du texte, pas la phrase.
"""

import base64
import csv
import io
import os
import sys
import tempfile
import time
from html import escape as echapper
from pathlib import Path

import streamlit as st

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from labels import TYPES  # noqa: E402
from app import (  # noqa: E402
    DEPOT_V3,
    FICHIERS_V3,
    analyser,
    anonymiser,
    compter_veille,
    export_json,
    graphique_veille,
    indexer,
    lire_documents,
    note_analyse,
    surligner,
    tableau,
)
from deploiement.entree import controler_texte  # noqa: E402
from deploiement.journal import journaliser  # noqa: E402


def analyser_texte(texte, poids):
    """Controle la saisie ici : Cloud peut garder un app.py perime, sans analyser_saisie."""
    ok, message, _vide = controler_texte(texte)
    if not ok:
        return {
            "vide": True,
            "message": message,
            "entites": [],
            "rognes": 0,
            "alertes": [],
            "lignes": [],
            "phrases": [],
        }
    return analyser(texte, poids, "v3")

DEPOT_HF_V3 = "douaeelassal/ner-multinerd-fr-v3"
FICHIER_LOGO = RACINE / "deploiement" / "logo.png"

SECTIONS = (
    ("Extraction", "extraction"),
    ("Recherche", "recherche"),
    ("Comptage", "comptage"),
    ("Export JSON", "json"),
    ("À propos", "apropos"),
)

SOUS_TITRES = {
    "Extraction": "Collez un texte français et repérez les personnes, les lieux "
    "et les autres noms.",
    "Recherche": "Chargez vos fichiers .txt, .pdf ou .docx, choisissez un type et "
    "voyez les entités, les phrases et les fichiers.",
    "Comptage": "Comptez les entités dans plusieurs fichiers et gardez les 10 "
    "formes les plus citées.",
    "Export JSON": "Le même résultat en JSON : le texte, chaque entité, son type "
    "et ses positions.",
    "À propos": "Le modèle, les chiffres mesurés, qui a fait quoi et les limites "
    "connues.",
}

# Ordre et couleurs de la maquette. Le nom francais est affiche, le code du
# corpus reste a cote : c'est lui qu'on retrouve dans les journaux d'evaluation.
CATEGORIES = (
    ("PER", "Personne", "#fbd5e0", "#f2789f"),
    ("LOC", "Lieu", "#c9efdb", "#4cb782"),
    ("ORG", "Organisation", "#d9e2fb", "#7f9ce6"),
    ("TIME", "Date et temps", "#fdeeb5", "#e0b12e"),
    ("ANIM", "Animal", "#ffe2cc", "#f19a56"),
    ("BIO", "Biologie", "#d7f5f2", "#5fc4bb"),
    ("CEL", "Corps céleste", "#e6e0fb", "#9c82e0"),
    ("DIS", "Maladie", "#ffd9d9", "#ef8f8f"),
    ("EVE", "Événement", "#fce0f0", "#dd7cbb"),
    ("FOOD", "Aliment", "#f3e6c8", "#c9a94f"),
    ("INST", "Instrument", "#e3e8ef", "#8f9fb5"),
    ("MEDIA", "Média", "#d9f0ff", "#57aee0"),
    ("MYTH", "Mythologie", "#efe0d4", "#bd8f5f"),
    ("PLANT", "Plante", "#e2f3cf", "#8fbb53"),
    ("VEHI", "Véhicule", "#f0dcd6", "#c98a72"),
)

FONDS = {code: fond for code, nom, fond, pointe in CATEGORIES}
POINTES = {code: pointe for code, nom, fond, pointe in CATEGORIES}

CONSEILS = (
    "Mettez une majuscule aux noms propres.",
    "Une date complète est souvent manquée.",
    "Modèle entraîné sur Wikipédia et Wikinews.",
    "Recherche et Comptage acceptent .txt, .pdf et .docx (pas les PDF image).",
)

# Sorties mesurées le 26/12 sur le V3 retenu (époque 5), chargement CPU local.
PHRASES_VITESSE = (
    ("Marie Curie est née à Varsovie en 1867.", "PER + LOC + TIME"),
    ("Victor Hugo est né en 1802 à Besançon.", "PER + TIME + LOC"),
    ("Nadia Benali est née en 2004 à Rabat.", "PER + TIME + LOC"),
    ("Il rencontre Richard Nixon en 1972 à la Maison-Blanche.", "phrase du corpus, 3 entités"),
    ("Le Hamas prend le contrôle de la bande de Gaza.", "phrase du corpus, 2 entités"),
    ("Leila est née en 2004.", "une seule entité : la limite des prénoms rares"),
    ("le 3 décembre 1985", "aucune entité : le corpus n'étiquette pas les dates complètes"),
)

# Libelles courts des pastilles, dans l'ordre des phrases ci-dessus.
ETIQUETTES_COURTES = (
    "Marie Curie à Varsovie",
    "Victor Hugo à Besançon",
    "Nadia Benali à Rabat",
    "Nixon à la Maison-Blanche",
    "Hamas et bande de Gaza",
    "Leila, née en 2004",
    "le 3 décembre 1985",
)

# Huit phrases du corpus qui, ensemble, couvrent les 15 catégories. Le libelle de
# la pastille donne les types reellement sortis par le V3, mesure le 26/12.
PHRASES_TYPES = (
    (
        "C’est en 1946 qu’Orson Welles, désirant faire la connaissance de Raimu, "
        "vient à Toulon, ville natale du célèbre acteur provençal.",
        "BIO + LOC + PER + TIME",
    ),
    (
        'Son hymne national est "La Marseillaise", chant patriotique hérité de '
        "la Révolution française.",
        "EVE + MEDIA",
    ),
    (
        "Déesse guerrière personnifiant la puissance destructrice du Soleil, "
        "elle est l’instrument de la vengeance de Rê.",
        "CEL + MYTH",
    ),
    (
        "En 1587 - 1588, une épidémie de peste éclate dans le Morvan.",
        "DIS + LOC + TIME",
    ),
    (
        "Même les fidèles clients du 747 comme Qantas, Virgin Atlantic ou "
        "Singapore Airlines ont acquis des A 380.",
        "ORG + VEHI",
    ),
    (
        "Traditionnellement, il s’agissait d’un œuf de poule cuit dur coloré.",
        "ANIM + FOOD",
    ),
    (
        "L’agriculture fournit du blé et du lin, d’après Pline l’Ancien.",
        "PER + PLANT",
    ),
    (
        "Dans les années 1980, HP sort de nouveaux disques, plus performants, "
        "les HP-7933 et HP-7935 à pack amovible.",
        "INST + ORG",
    ),
)

EXEMPLES_VITESSE = tuple(
    (phrase, libelle, f"Attendu : {info}")
    for (phrase, info), libelle in zip(PHRASES_VITESSE, ETIQUETTES_COURTES)
)
EXEMPLES_TYPES = tuple((phrase, info, phrase) for phrase, info in PHRASES_TYPES)

A_PROPOS = """
### Ce que fait cette application

Elle envoie ton texte au modèle **V3** (CamemBERT affiné + couche CRF,
110,1 M paramètres) et elle rend les entités nommées avec leur type et
leur position dans le texte. Quatre usages, une par rubrique : surligner un
texte, chercher un type dans tes documents, compter les entités les plus
citées, exporter le résultat en JSON.

### Ce qu'il y a derrière

| Repère | Valeur mesurée |
| --- | --- |
| Corpus | MultiNERD français : 140 880 phrases d'entraînement, 17 610 de validation, 17 695 de test |
| Entités du test | 28 344 |
| Types reconnus | 15, codés en 31 étiquettes IOB2 |
| F1 micro sur le test | V1 0,774 · V2 0,913 · V3 0,912 |
| Transitions IOB2 invalides | V1 3 138 · V2 207 · V3 0 |
| Époque retenue | V2 époque 7 (validation 0,9167), V3 époque 5 (validation 0,9187) |

### Pourquoi la couche CRF

V2 choisit chaque étiquette une par une, sans regarder la précédente :
il lui arrive de sortir un `I-PER` juste après un `O`, ce que le codage
IOB2 interdit. La CRF apprend les transitions autorisées entre les 31
étiquettes et le décodage de Viterbi ne rend qu'une séquence légale.
C'est ce qui fait passer les transitions invalides de 207 à 0.

### Qui a fait quoi

- Données, exploration, V1 : travail commun, poussé par Douae.
- Fine-tuning V2 et V3 : Douae, journaux relus par Aymane.
- Évaluation : Aymane avec `eval.py`, Douae compare au contrôle.
- Analyse des erreurs : Aymane, Douae relit une famille sur deux.
- Application web : Douae, testée par Aymane.

### Limites connues

Le modèle a appris sur des articles de Wikipédia et de Wikinews. Il rate
les noms écrits sans majuscule, les dates complètes comme « 14 juillet
1789 », et les types rares du corpus. Le test n'a été lu qu'une seule
fois, après le gel du protocole.

**Code** : [github.com/anadouae/ner-multinerd-fr](https://github.com/anadouae/ner-multinerd-fr) ·
**Poids V3** : [huggingface.co/douaeelassal/ner-multinerd-fr-v3](https://huggingface.co/douaeelassal/ner-multinerd-fr-v3)
"""

# __ACTIF__ est remplace par la cle de la rubrique affichee. Les classes st-key-
# sont le seul repere sur : les testid des boutons changent d'une version a
# l'autre de Streamlit, la classe du key reste.
CSS = """
html { background: #edeefb; }
.stApp { background: transparent; color: #1e1b4b; }
#MainMenu, .stDeployButton, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; box-shadow: none; }
[data-testid="stMainBlockContainer"] { padding: 1.5rem 2.1rem 3rem; max-width: 1440px; }

/* ---------- Rail de navigation ---------- */
[data-testid="stSidebar"], [data-testid="stSidebarContent"] { background: #1b1747; }
[data-testid="stSidebarContent"] { padding: 1.5rem .95rem 1.1rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
  display: flex; flex-direction: column; gap: .42rem; min-height: calc(100vh - 4.4rem);
}
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapseButton"] svg { color: #8f89c4; }
[data-testid="stSidebar"] [class*="st-key-nav_"] button {
  background: transparent; border: none; box-shadow: none; color: #b9b4dd;
  justify-content: flex-start; text-align: left; border-radius: 12px;
  padding: .5rem .95rem; min-height: 0; width: 100%;
}
[data-testid="stSidebar"] [class*="st-key-nav_"] button p {
  color: inherit; font-size: .98rem; font-weight: 500; margin: 0;
}
[data-testid="stSidebar"] [class*="st-key-nav_"] button:hover {
  background: rgba(255, 255, 255, .08); color: #ffffff;
}
[data-testid="stSidebar"] [class*="st-key-__ACTIF__"] button {
  background: #5b5bd6; color: #ffffff; border-radius: 15px;
  box-shadow: 0 8px 20px rgba(91, 91, 214, .38); padding: .58rem 1rem;
}
[data-testid="stSidebar"] [class*="st-key-__ACTIF__"] button p {
  color: #ffffff; font-weight: 700;
}
.ner-marque { display: flex; align-items: center; gap: 10px; margin: 0 0 1.5rem .25rem; }
.ner-marque img { border-radius: 9px; display: block; }
.ner-marque span { color: #ffffff; font-size: 1.32rem; font-weight: 800; }
.ner-signature { color: #8f89c4; font-size: .82rem; line-height: 1.6; padding-left: .25rem; }
.ner-signature b { display: block; color: #dedaf3; font-weight: 700; font-size: .86rem; }
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.ner-signature) { margin-top: auto; }

/* ---------- En-tete de page ---------- */
.ner-titre { font-size: 2.1rem; font-weight: 800; letter-spacing: -.02em; color: #171338;
  line-height: 1.15; }
.ner-sous-titre { color: #5f5b83; font-size: 1.02rem; margin-top: .35rem; }
.ner-puce { display: inline-flex; align-items: center; gap: .5rem; background: #ffffff;
  border: 1px solid #e7e5f4; border-radius: 999px; padding: .5rem 1rem; font-size: .9rem;
  font-weight: 700; color: #1e1b4b; box-shadow: 0 6px 18px rgba(27, 23, 71, .08);
  white-space: nowrap; }
.ner-point { width: .58rem; height: .58rem; border-radius: 50%; background: #22c55e;
  display: inline-block; }
.ner-puce-droite { display: flex; justify-content: flex-end; padding-top: .3rem; }

/* ---------- Cartes ---------- */
[data-testid="stCard"] { background: #ffffff; border: 1px solid #e9e7f6; border-radius: 20px;
  box-shadow: 0 8px 26px rgba(27, 23, 71, .07); }
[data-testid="stCardHeader"] { padding: .9rem 1.15rem .2rem; }
[data-testid="stCardLabel"] { font-size: 1.02rem; font-weight: 800; color: #171338; }
[data-testid="stCardScrollBody"] { padding: .4rem 1.15rem 1.15rem; }
[data-testid="stCard"] [data-testid="stVerticalBlock"] { gap: .7rem; }
.ner-panneau { background: #ffffff; border: 1px solid #e9e7f6; border-radius: 20px;
  box-shadow: 0 8px 26px rgba(27, 23, 71, .07); padding: 1.05rem 1.15rem 1.15rem; }
.ner-panneau-titre { font-size: 1.02rem; font-weight: 800; color: #171338; margin-bottom: .7rem; }
.ner-rubrique { font-size: .95rem; font-weight: 800; color: #171338; margin: 1.15rem 0 .55rem; }
.ner-intro { color: #5f5b83; font-size: .95rem; line-height: 1.55; margin: 0; }
.ner-note { color: #6f6b8f; font-size: .86rem; line-height: 1.5; }
.ner-vide { color: #8b87ab; font-size: .95rem; }

/* ---------- Saisie et boutons ---------- */
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input {
  border: 1.5px solid #dedcf0 !important; border-radius: 14px !important;
  color: #1e1b4b; font-size: 1.03rem; background: #ffffff;
}
[data-testid="stTextArea"] textarea { padding: .9rem 1rem; }
[data-testid="stTextArea"] textarea:focus {
  border-color: #5b5bd6 !important; box-shadow: 0 0 0 3px rgba(91, 91, 214, .13);
}
[class*="st-key-bouton_"] button, [data-testid="stDownloadButton"] button {
  border-radius: 12px; min-height: 0; padding: .52rem 1.05rem;
}
[class*="st-key-bouton_"] button p, [data-testid="stDownloadButton"] button p {
  font-size: .93rem; margin: 0; color: inherit;
}
[class*="st-key-bouton_analyser"] button, [class*="st-key-bouton_voir"] button,
[class*="st-key-bouton_compter"] button, [class*="st-key-bouton_exporter"] button {
  background: #5b5bd6; color: #ffffff; border: none;
  box-shadow: 0 8px 18px rgba(91, 91, 214, .28);
}
[class*="st-key-bouton_analyser"] button:hover, [class*="st-key-bouton_voir"] button:hover,
[class*="st-key-bouton_compter"] button:hover, [class*="st-key-bouton_exporter"] button:hover {
  background: #4a4ac6; color: #ffffff;
}
[class*="st-key-bouton_anonymiser"] button, [class*="st-key-bouton_effacer"] button,
[class*="st-key-bouton_apercu"] button, [data-testid="stDownloadButton"] button {
  background: #ffffff; color: #1e1b4b; border: 1.5px solid #dedcf0; box-shadow: none;
}
.ner-compteur { color: #8b87ab; font-size: .86rem; text-align: right; }
.ner-total { color: #6f6b8f; font-size: .9rem; text-align: right; white-space: nowrap; }
/* Rangées fluides (boutons, pastilles) : les enfants gardent leur largeur. */
[data-testid="stHorizontalBlock"] > [data-testid="stElementContainer"] { flex: 0 1 auto; }
[data-testid="stHorizontalBlock"] > [data-testid="stElementContainer"] button { width: auto; }
/* Le compteur de caracteres est le seul element qui s'etire, il reste a droite. */
[data-testid="stHorizontalBlock"] > [data-testid="stElementContainer"]:has(.ner-compteur) {
  flex: 1 1 auto;
}

/* ---------- Pastilles d'exemple ---------- */
[class*="st-key-exemple_"] button { background: #ffffff; border: 1px solid #e4e2f2;
  box-shadow: 0 3px 10px rgba(27, 23, 71, .05); border-radius: 999px; color: #4a4766;
  padding: .42rem .95rem; min-height: 0; width: auto; }
[class*="st-key-exemple_"] button p { font-size: .86rem; color: #4a4766; font-weight: 500; margin: 0; }
[class*="st-key-exemple_"] button:hover { border-color: #c9c5e8; background: #f7f6ff; }

/* ---------- Surlignage ---------- */
.ner-surligne { font-size: 1.1rem; line-height: 2.4; color: #2a2652; }
.ner-ent { border: 1px solid; border-radius: 9px; padding: .16rem .5rem; margin: 0 .1rem;
  display: inline-block; }
.ner-badge { background: #ffffff; border-radius: 6px; font-size: .65rem; font-weight: 800;
  letter-spacing: .05em; padding: .08rem .34rem; margin-left: .4rem; vertical-align: middle; }

/* ---------- Panneau des categories ---------- */
.ner-categorie { display: flex; align-items: center; gap: .6rem; padding: .4rem 0;
  border-bottom: 1px solid #f2f1fa; }
.ner-categorie:last-of-type { border-bottom: none; }
.ner-pastille { width: .7rem; height: .7rem; border-radius: 50%; flex: 0 0 .7rem; }
.ner-nom { color: #2a2652; font-size: .95rem; font-weight: 600; flex: 1 1 auto; }
.ner-code { color: #9d99bd; font-size: .7rem; font-weight: 700; letter-spacing: .06em; }
.ner-n { color: #171338; font-weight: 800; font-size: .95rem; min-width: 1.7rem; text-align: right; }
.ner-zer .ner-nom, .ner-zer .ner-n { color: #a9a5c4; font-weight: 600; }
.ner-source { color: #9d99bd; font-size: .78rem; margin-top: .75rem; }
.ner-conseils { background: #fdf0cf; border-radius: 20px; padding: 1.05rem 1.15rem 1.1rem;
  color: #4a3b12; box-shadow: 0 8px 26px rgba(27, 23, 71, .06); }
.ner-conseils .ner-panneau-titre { color: #3c3010; }
.ner-conseils ul { margin: 0 0 0 1.05rem; padding: 0; }
.ner-conseils li { font-size: .9rem; line-height: 1.5; margin-bottom: .4rem; }

/* ---------- Tableaux, JSON, fichiers ---------- */
table.ner-table { width: 100%; border-collapse: collapse; background: #ffffff; font-size: .92rem; }
table.ner-table th { text-align: left; padding: .55rem .6rem; color: #6f6b8f; font-weight: 700;
  border-bottom: 1.5px solid #e4e2f2; }
table.ner-table td { padding: .5rem .6rem; border-bottom: 1px solid #f2f1fa; color: #2a2652; }
/* st.code est le seul bloc qui preserve les sauts de ligne du JSON. */
[data-testid="stCode"] { background: #f7f6ff; border: 1px solid #e4e2f2;
  border-radius: 14px; max-height: 460px; overflow: auto; }
[data-testid="stCode"] code { font-size: .84rem; line-height: 1.55; }
[data-testid="stCaptionContainer"] { color: #8b87ab; }
[data-testid="stFileUploaderDropzone"] { border: 1.5px dashed #d4d1ea; border-radius: 16px;
  background: #fbfbff; }
[data-testid="stFileUploader"] section p { color: #6f6b8f; }
[data-testid="stCheckbox"] label p { color: #4a4766; font-size: .92rem; }
[data-testid="stCard"] h3, .ner-panneau h3 { color: #171338; font-size: 1.05rem; margin-top: 1.1rem; }
[data-testid="stCard"] h4, .ner-panneau h4 { color: #171338; font-size: .98rem; margin-top: 1rem; }
[data-testid="stCard"] hr, .ner-panneau hr { border-color: #ecebf7; }

/* ---------- Mobile ---------- */
@media (max-width: 1000px) {
  /* Le rail de droite descend sous la colonne : 15 categories et conseils lisibles. */
  [data-testid="stColumn"]:has(.ner-puce-droite) { min-width: 100%; }
}
@media (max-width: 860px) {
  [data-testid="stMainBlockContainer"] { padding: 1rem .85rem 2.5rem; }
  .ner-titre { font-size: 1.6rem; }
  .ner-sous-titre { font-size: .95rem; }
  .ner-puce-droite { justify-content: flex-start; padding-top: 0; }
  .ner-compteur, .ner-total { text-align: left; }
  [data-testid="stSidebar"] { min-width: 232px; }
  [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { min-height: 0; }
  [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.ner-signature) {
    margin-top: 1.4rem;
  }
}
"""


def lancer_exemple(phrase):
    st.session_state["texte_extraction"] = phrase
    st.session_state["lancer_extraction"] = True


def lancer_exemple_json(phrase):
    st.session_state["texte_json"] = phrase
    st.session_state["lancer_json"] = True


def effacer_extraction():
    """Seul un callback a le droit d'ecrire dans la cle d'un widget."""
    st.session_state["texte_extraction"] = ""
    st.session_state.pop("extraction", None)
    st.session_state.pop("anonyme", None)


def choisir(nom):
    st.session_state["section"] = nom


def pastilles(triplets, prefixe, callback):
    """Pastilles alignees dans un rang qui se replie : (phrase, libelle, bulle)."""
    with st.container(horizontal=True, gap="small"):
        for position, (phrase, libelle, aide) in enumerate(triplets):
            st.button(
                libelle,
                key=f"{prefixe}{position}",
                help=aide,
                on_click=callback,
                args=(phrase,),
            )


ARTICLES = tuple(sorted((RACINE / "articles").glob("article_*.txt")))


def lire_articles():
    """Les trois articles fournis, au format de lire_documents."""
    return [
        {
            "nom": chemin.name,
            "texte": chemin.read_text(encoding="utf-8"),
            "encodage": "utf-8",
        }
        for chemin in ARTICLES
    ], []


@st.dialog("Contenu du fichier", width="large")
def montrer(documents, messages):
    for message in messages:
        st.caption(message)
    for document in documents:
        st.markdown(f"**{document['nom']}** · {len(document['texte'])} caractères")
        st.text(document["texte"][:1800])


@st.dialog("Export JSON", width="large")
def montrer_json(brut):
    st.code(brut, language="json")


def apercu_televerse(position, cle):
    fichiers = st.session_state.get(cle) or []
    if position >= len(fichiers):
        return
    documents, messages = lire_documents(sauver_uploads([fichiers[position]]))
    montrer(documents, messages or ["Aucun texte lisible dans ce fichier."])


def apercu_article(position):
    documents, _ = lire_articles()
    if position < len(documents):
        montrer(documents[position:position + 1], [])


def apercu_json():
    paquet = st.session_state.get("json")
    if paquet and not paquet["vide"]:
        montrer_json(paquet["brut"])


def dossier_poids():
    """Telecharge le V3 public au demarrage. NER_POIDS reste un dossier local optionnel."""
    local = os.environ.get("NER_POIDS")
    if local:
        return local
    from huggingface_hub import snapshot_download

    depot = os.environ.get("NER_HF_DEPOT") or DEPOT_HF_V3 or DEPOT_V3
    jeton = os.environ.get("HF_TOKEN") or None
    return snapshot_download(
        repo_id=depot,
        allow_patterns=list(FICHIERS_V3),
        token=jeton,
    )


@st.cache_resource(show_spinner="Chargement du modele V3...")
def preparer():
    from app import charger

    poids = dossier_poids()
    charger(poids, "v3")
    return poids


def sauver_uploads(fichiers):
    if not fichiers:
        return []
    dossier = Path(tempfile.mkdtemp(prefix="ner_txt_"))
    chemins = []
    for fichier in fichiers:
        chemin = dossier / Path(fichier.name).name
        chemin.write_bytes(fichier.getvalue())
        chemins.append(chemin)
    return chemins


def fichiers_gardes(cle_widget, cle_persistee):
    """Les televersements survivent au changement de rubrique sous une cle libre."""
    envoyes = st.session_state.get(cle_widget) or []
    if envoyes:
        st.session_state[cle_persistee] = list(envoyes)
    return st.session_state.get(cle_persistee, [])


def html_logo():
    if not FICHIER_LOGO.exists():
        return ""
    b64 = base64.b64encode(FICHIER_LOGO.read_bytes()).decode("ascii")
    return f'<img src="data:image/png;base64,{b64}" alt="" width="34" height="34">'


def html_marque():
    return f'<div class="ner-marque">{html_logo()}<span>NER FR</span></div>'


def html_signature():
    return (
        '<div class="ner-signature"><b>Douae El Assal</b>'
        "<b>Aymane El Ouazzani Touhami</b>ENSA Tétouan<br>2026-2027</div>"
    )


def html_titre(rubrique):
    return (
        "<div class=\"ner-titre\">Reconnaissance d'entités nommées</div>"
        f'<div class="ner-sous-titre">{echapper(SOUS_TITRES[rubrique])}</div>'
    )


def html_puce():
    return '<div class="ner-puce"><span class="ner-point"></span>Modèle V3 chargé</div>'


def html_compteur(n):
    return f'<div class="ner-compteur">{n} caractère{"s" if n > 1 else ""}</div>'


def html_total(n):
    fin = "e" if n == 1 else "ées"
    return f'<div class="ner-total">{n} entité{"s" if n > 1 else ""} trouv{fin}</div>'


def html_categories(comptes, source):
    lignes = []
    for code, nom, _fond, pointe in CATEGORIES:
        n = comptes.get(code, 0)
        lignes.append(
            f'<div class="ner-categorie{" ner-zer" if not n else ""}">'
            f'<span class="ner-pastille" style="background:{pointe}"></span>'
            f'<span class="ner-nom">{nom}</span>'
            f'<span class="ner-code">{code}</span>'
            f'<span class="ner-n">{n}</span></div>'
        )
    return (
        '<div class="ner-panneau"><div class="ner-panneau-titre">Les 15 catégories</div>'
        + "".join(lignes)
        + f'<div class="ner-source">{echapper(source)}</div></div>'
    )


def html_conseils():
    points = "".join(f"<li>{echapper(c)}</li>" for c in CONSEILS)
    return (
        '<div class="ner-conseils"><div class="ner-panneau-titre">Avant de tester</div>'
        f"<ul>{points}</ul></div>"
    )


def html_surligne(texte, entites):
    morceaux = []
    for bout, type_ in surligner(texte, entites):
        safe = echapper(bout).replace("\n", "<br>")
        if type_ is None:
            morceaux.append(safe)
            continue
        fond = FONDS.get(type_, "#e3e8ef")
        pointe = POINTES.get(type_, "#6f6b8f")
        morceaux.append(
            f'<span class="ner-ent" style="background:{fond};border-color:{pointe}">'
            f'{safe}<span class="ner-badge" style="color:{pointe}">'
            f"{echapper(type_)}</span></span>"
        )
    return f'<div class="ner-surligne">{"".join(morceaux)}</div>'


def html_table(colonnes, lignes, colonne_type=None):
    entete = "".join(f"<th>{echapper(c)}</th>" for c in colonnes)
    corps = []
    for ligne in lignes:
        cellules = []
        for index, valeur in enumerate(ligne):
            style = ""
            if index == colonne_type:
                style = f' style="color:{POINTES.get(valeur, "#6f6b8f")};font-weight:700"'
            cellules.append(f"<td{style}>{echapper(str(valeur))}</td>")
        corps.append("<tr>" + "".join(cellules) + "</tr>")
    return (
        '<table class="ner-table"><thead><tr>'
        + entete
        + "</tr></thead><tbody>"
        + "".join(corps)
        + "</tbody></table>"
    )


def comptes_et_source(actif):
    """Compteurs du panneau de droite, pris dans les vrais resultats affiches."""
    comptes_recherche = st.session_state.get("comptes_types")
    if actif == "Recherche" and comptes_recherche:
        return comptes_recherche, "Fichiers chargés, rubrique Recherche."
    extraction = st.session_state.get("extraction")
    if extraction is not None and not extraction[1]["vide"]:
        comptes = {type_: 0 for type_ in TYPES}
        for entite in extraction[1]["entites"]:
            if entite["type"] in comptes:
                comptes[entite["type"]] += 1
        return comptes, "Dernier texte analysé, rubrique Extraction."
    if comptes_recherche:
        return comptes_recherche, "Fichiers chargés, rubrique Recherche."
    return {type_: 0 for type_ in TYPES}, "Aucune analyse lancée pour l'instant."


def section_extraction(poids):
    carte = st.card("Votre texte", key="carte_texte", height="content")
    with carte:
        texte = st.text_area(
            "Texte",
            height=118,
            key="texte_extraction",
            label_visibility="collapsed",
            placeholder="Marie Curie est née à Varsovie en 1867.",
        )
        with st.container(
            horizontal=True, gap="small", vertical_alignment="center", key="rang_extraction"
        ):
            clic = st.button("Analyser le texte", type="primary", key="bouton_analyser")
            clic_anonyme = st.button("Anonymiser", key="bouton_anonymiser")
            st.button("Effacer", key="bouton_effacer", on_click=effacer_extraction)
            st.markdown(html_compteur(len(texte or "")), unsafe_allow_html=True)
        auto = st.session_state.pop("lancer_extraction", False)
        if clic or auto:
            debut = time.perf_counter()
            resultat = analyser_texte(texte, poids)
            duree = int((time.perf_counter() - debut) * 1000)
            journaliser(
                "extraction",
                len(texte or ""),
                len(resultat["entites"]),
                duree,
                resultat["vide"],
            )
            st.session_state["extraction"] = (texte, resultat)
        if clic_anonyme:
            debut = time.perf_counter()
            resultat = analyser_texte(texte, poids)
            duree = int((time.perf_counter() - debut) * 1000)
            journaliser(
                "anonymiser",
                len(texte or ""),
                len(resultat["entites"]),
                duree,
                resultat["vide"],
            )
            if resultat["vide"]:
                st.session_state["anonyme"] = {"vide": True, "texte": resultat["message"]}
            else:
                st.session_state["anonyme"] = {
                    "vide": False,
                    "texte": anonymiser(texte, resultat["entites"]),
                }

    st.markdown('<div class="ner-rubrique">Essayer un exemple</div>', unsafe_allow_html=True)
    pastilles(EXEMPLES_VITESSE, "exemple_", lancer_exemple)
    st.markdown(
        '<div class="ner-rubrique">Les 15 catégories en phrases</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Chaque pastille est une phrase du corpus où le V3 sort vraiment les types "
        "affichés ; la phrase complète apparait en survolant."
    )
    pastilles(EXEMPLES_TYPES, "exemple_types_", lancer_exemple)

    extraction = st.session_state.get("extraction")
    carte = st.card("Résultat", key="carte_resultat", height="content")
    with carte.header_extras:
        if extraction is not None and not extraction[1]["vide"]:
            st.markdown(html_total(len(extraction[1]["entites"])), unsafe_allow_html=True)
    with carte:
        if extraction is None:
            st.markdown(
                "<div class=\"ner-vide\">Aucune analyse pour l'instant. Écris ou "
                "choisis une phrase, puis clique sur <b>Analyser le texte</b>.</div>",
                unsafe_allow_html=True,
            )
        else:
            texte_vu, resultat = extraction
            if resultat["vide"]:
                st.markdown(
                    f'<div class="ner-vide">{echapper(resultat["message"])}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(html_surligne(texte_vu, resultat["entites"]), unsafe_allow_html=True)
                st.markdown(
                    f'<div class="ner-note">{echapper(note_analyse(resultat))}</div>',
                    unsafe_allow_html=True,
                )
                if resultat["entites"]:
                    st.markdown(
                        html_table(
                            ["entité", "type", "début", "fin"],
                            tableau(resultat["entites"]),
                            colonne_type=1,
                        ),
                        unsafe_allow_html=True,
                    )
                    tampon = io.StringIO()
                    plume = csv.writer(tampon)
                    plume.writerow(["entite", "type", "debut", "fin"])
                    for entite in resultat["entites"]:
                        plume.writerow(
                            [entite["texte"], entite["type"], entite["debut"], entite["fin"]]
                        )
                    st.download_button(
                        "Exporter CSV",
                        data=tampon.getvalue().encode("utf-8-sig"),
                        file_name="extraction_entites.csv",
                        mime="text/csv",
                        key="bouton_csv",
                    )

    anonyme = st.session_state.get("anonyme")
    if anonyme is not None:
        carte = st.card("Texte anonymisé", key="carte_anonyme", height="content")
        with carte:
            if anonyme["vide"]:
                st.markdown(
                    f'<div class="ner-vide">{echapper(anonyme["texte"])}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.text_area(
                    "Texte anonymisé",
                    anonyme["texte"],
                    height=96,
                    key="champ_anonyme",
                    label_visibility="collapsed",
                )


def section_recherche(poids):
    carte = st.card("Vos fichiers", key="carte_recherche", height="content")
    with carte:
        fichiers = st.file_uploader(
            "Fichiers .txt, .pdf ou .docx",
            type=["txt", "pdf", "docx"],
            accept_multiple_files=True,
            key="fichiers_recherche",
        )
        gardes = fichiers_gardes("fichiers_recherche", "uploads_recherche")
        if gardes and not fichiers:
            st.caption(
                "Fichiers déjà chargés : "
                + ", ".join(f.name for f in gardes)
                + ". Relancez la recherche, ou remplacez-les."
            )
        fournir = st.checkbox(
            "Utiliser les articles fournis, sans rien téléverser",
            key="articles_recherche",
            disabled=bool(gardes),
        )
        if gardes:
            for position, colonne in enumerate(st.columns(len(gardes))):
                with colonne:
                    st.caption(gardes[position].name)
                    st.button(
                        "Aperçu",
                        key=f"bouton_apercu_recherche_{position}",
                        on_click=apercu_televerse,
                        args=(position, "uploads_recherche"),
                    )
        elif fournir:
            for position, colonne in enumerate(st.columns(len(ARTICLES))):
                with colonne:
                    st.caption(ARTICLES[position].name)
                    st.button(
                        "Aperçu",
                        key=f"bouton_apercu_article_{position}",
                        on_click=apercu_article,
                        args=(position,),
                    )
        if st.button("Voir les entités", type="primary", key="bouton_voir"):
            debut = time.perf_counter()
            if fournir:
                documents, messages = lire_articles()
            elif gardes:
                documents, messages = lire_documents(sauver_uploads(gardes))
            else:
                documents, messages = [], []
            if not documents:
                st.session_state.pop("lignes_par_type", None)
                st.session_state.pop("comptes_types", None)
                st.session_state["recherche_vide"] = (
                    messages[0] if messages else "Aucun fichier n'est chargé."
                )
                journaliser(
                    "recherche", 0, 0, int((time.perf_counter() - debut) * 1000), True
                )
            else:
                index = indexer(documents, poids, "v3")
                comptes = {type_: 0 for type_ in TYPES}
                lignes_par_type = {type_: [] for type_ in TYPES}
                for entrees in index.values():
                    for document, phrase, type_, forme in entrees:
                        if type_ not in lignes_par_type:
                            continue
                        comptes[type_] += 1
                        lignes_par_type[type_].append(
                            {"entite": forme, "phrase": phrase, "document": document}
                        )
                st.session_state.pop("recherche_vide", None)
                st.session_state["comptes_types"] = comptes
                st.session_state["lignes_par_type"] = lignes_par_type
                st.session_state["messages_recherche"] = messages
                duree = int((time.perf_counter() - debut) * 1000)
                journaliser(
                    "recherche",
                    sum(len(d["texte"]) for d in documents),
                    sum(comptes.values()),
                    duree,
                    False,
                )
        if st.session_state.get("recherche_vide"):
            st.markdown(
                '<div class="ner-vide">'
                f'{echapper(st.session_state["recherche_vide"])}</div>',
                unsafe_allow_html=True,
            )

    comptes = st.session_state.get("comptes_types")
    if comptes is not None:
        carte = st.card("Entités par type", key="carte_types", height="content")
        with carte:
            messages = st.session_state.get("messages_recherche") or []
            if messages:
                st.markdown(
                    f'<div class="ner-note">{echapper(" ".join(messages))}</div>',
                    unsafe_allow_html=True,
                )
            labels = [f"{type_} ({comptes[type_]})" for type_ in TYPES]
            label = st.selectbox("Type à chercher", labels, key="selecteur_type")
            type_choisi = label.split(" ", 1)[0]
            lignes = st.session_state["lignes_par_type"][type_choisi]
            st.markdown(html_total(len(lignes)), unsafe_allow_html=True)
            if not lignes:
                st.markdown(
                    '<div class="ner-vide">Aucune entité de ce type dans ces fichiers.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    html_table(
                        ["entité", "type", "phrase", "fichier"],
                        [
                            [l["entite"], type_choisi, l["phrase"], l["document"]]
                            for l in lignes
                        ],
                        colonne_type=1,
                    ),
                    unsafe_allow_html=True,
                )


def section_comptage(poids):
    carte = st.card("Comptage multi-fichiers", key="carte_comptage", height="content")
    with carte:
        fichiers = st.file_uploader(
            "Fichiers .txt, .pdf ou .docx",
            type=["txt", "pdf", "docx"],
            accept_multiple_files=True,
            key="fichiers_veille",
        )
        gardes = fichiers_gardes("fichiers_veille", "uploads_veille")
        if gardes and not fichiers:
            st.caption(
                "Fichiers déjà chargés : "
                + ", ".join(f.name for f in gardes)
                + ". Relancez le comptage, ou remplacez-les."
            )
        fournir = st.checkbox(
            "Utiliser les articles fournis, sans rien téléverser",
            key="articles_veille",
            disabled=bool(gardes),
        )
        if gardes:
            for position, colonne in enumerate(st.columns(len(gardes))):
                with colonne:
                    st.caption(gardes[position].name)
                    st.button(
                        "Aperçu",
                        key=f"bouton_apercu_veille_{position}",
                        on_click=apercu_televerse,
                        args=(position, "uploads_veille"),
                    )
        elif fournir:
            for position, colonne in enumerate(st.columns(len(ARTICLES))):
                with colonne:
                    st.caption(ARTICLES[position].name)
                    st.button(
                        "Aperçu",
                        key=f"bouton_apercu_article_veille_{position}",
                        on_click=apercu_article,
                        args=(position,),
                    )
        if st.button("Compter", type="primary", key="bouton_compter"):
            debut = time.perf_counter()
            if fournir:
                documents, messages = lire_articles()
            elif gardes:
                documents, messages = lire_documents(sauver_uploads(gardes))
            else:
                documents, messages = [], []
            if not documents:
                st.session_state["comptage"] = {
                    "message": messages[0] if messages else "Aucun fichier n'est chargé.",
                    "lignes": None,
                }
                journaliser(
                    "veille", 0, 0, int((time.perf_counter() - debut) * 1000), True
                )
            else:
                lignes = compter_veille(documents, poids, "v3")
                duree = int((time.perf_counter() - debut) * 1000)
                journaliser(
                    "veille",
                    sum(len(d["texte"]) for d in documents),
                    len(lignes),
                    duree,
                    False,
                )
                message = " ".join(messages)
                if not lignes:
                    message = (message + " Aucune entité trouvée.").strip()
                st.session_state["comptage"] = {"message": message, "lignes": lignes}

    comptage = st.session_state.get("comptage")
    if comptage is not None:
        carte = st.card("Les 10 plus citées", key="carte_classement", height="content")
        with carte:
            if comptage["message"]:
                st.markdown(
                    f'<div class="ner-note">{echapper(comptage["message"])}</div>',
                    unsafe_allow_html=True,
                )
            if comptage["lignes"] is not None:
                st.pyplot(graphique_veille(comptage["lignes"]))
                if comptage["lignes"]:
                    st.markdown(
                        html_table(
                            ["entité", "type", "occurrences", "fichiers"],
                            comptage["lignes"][:10],
                            colonne_type=1,
                        ),
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        f"{len(comptage['lignes'])} formes distinctes dans ces fichiers ; "
                        "le graphique et le tableau montrent les 10 plus citées."
                    )
                    tampon = io.StringIO()
                    plume = csv.writer(tampon)
                    plume.writerow(["entite", "type", "occurrences", "fichiers"])
                    plume.writerows(comptage["lignes"])
                    st.download_button(
                        "Exporter le classement CSV",
                        data=tampon.getvalue().encode("utf-8-sig"),
                        file_name="veille_classement.csv",
                        mime="text/csv",
                        key="bouton_csv_veille",
                    )


def section_json(poids):
    carte = st.card("Texte à exporter", key="carte_json", height="content")
    with carte:
        texte = st.text_area(
            "Texte",
            height=118,
            key="texte_json",
            label_visibility="collapsed",
            placeholder="Le modèle rend le texte, chaque entité, son type et ses positions.",
        )
        with st.container(
            horizontal=True, gap="small", vertical_alignment="center", key="rang_json"
        ):
            clic = st.button("Exporter JSON", type="primary", key="bouton_exporter")
            st.markdown(html_compteur(len(texte or "")), unsafe_allow_html=True)
        st.markdown('<div class="ner-rubrique">Essayer un exemple</div>', unsafe_allow_html=True)
        pastilles(EXEMPLES_VITESSE, "exemple_json_", lancer_exemple_json)
        pastilles(EXEMPLES_TYPES, "exemple_json_types_", lancer_exemple_json)
        auto = st.session_state.pop("lancer_json", False)
        if clic or auto:
            debut = time.perf_counter()
            resultat = analyser_texte(texte or "", poids)
            duree = int((time.perf_counter() - debut) * 1000)
            journaliser(
                "json",
                len(texte or ""),
                len(resultat["entites"]),
                duree,
                resultat["vide"],
            )
            if resultat["vide"]:
                st.session_state["json"] = {"vide": True, "message": resultat["message"]}
            else:
                st.session_state["json"] = {
                    "vide": False,
                    "brut": export_json(texte, resultat["entites"]),
                }

    paquet = st.session_state.get("json")
    if paquet is not None:
        carte = st.card("Résultat JSON", key="carte_json_resultat", height="content")
        with carte:
            if paquet["vide"]:
                st.markdown(
                    f'<div class="ner-vide">{echapper(paquet["message"])}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.code(paquet["brut"], language="json")
                with st.container(horizontal=True, gap="small", key="rang_telechargement"):
                    st.button(
                        "Aperçu en popup",
                        key="bouton_apercu_json",
                        on_click=apercu_json,
                    )
                    st.download_button(
                        "Télécharger le JSON",
                        data=paquet["brut"].encode("utf-8"),
                        file_name="extraction_entites.json",
                        mime="application/json",
                        key="bouton_telecharger_json",
                    )


def section_apropos():
    carte = st.card("Le modèle et les chiffres", key="carte_apropos", height="content")
    with carte:
        st.markdown(A_PROPOS)


def page():
    st.set_page_config(
        page_title="Reconnaissance d'entités nommées en français",
        page_icon=str(FICHIER_LOGO) if FICHIER_LOGO.exists() else None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    if "section" not in st.session_state:
        st.session_state["section"] = "Extraction"
    actif = st.session_state["section"]
    cle_actuelle = f"nav_{dict(SECTIONS)[actif]}"
    style = "<style>" + CSS.replace("__ACTIF__", cle_actuelle) + "</style>"
    st.markdown(style, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown(html_marque(), unsafe_allow_html=True)
        for nom, cle in SECTIONS:
            st.button(nom, key=f"nav_{cle}", on_click=choisir, args=(nom,))
        st.markdown(html_signature(), unsafe_allow_html=True)

    poids = preparer()
    gauche, droite = st.columns([2.55, 1.05])
    with gauche:
        st.markdown(html_titre(actif), unsafe_allow_html=True)
        if actif == "Extraction":
            section_extraction(poids)
        elif actif == "Recherche":
            section_recherche(poids)
        elif actif == "Comptage":
            section_comptage(poids)
        elif actif == "Export JSON":
            section_json(poids)
        else:
            section_apropos()
    with droite:
        st.markdown(f'<div class="ner-puce-droite">{html_puce()}</div>', unsafe_allow_html=True)
        comptes, source = comptes_et_source(actif)
        st.markdown(html_categories(comptes, source), unsafe_allow_html=True)
        st.markdown(html_conseils(), unsafe_allow_html=True)


page()
