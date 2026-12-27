"""Page Streamlit de la demonstration NER francaise.

Le modele charge est V3, avec la CRF de v3_crf.py.
Au demarrage, les poids sont telecharges depuis le depot Hugging Face public
douaeelassal/ner-multinerd-fr-v3, comme la demo Gradio sur un Space.
Si NER_POIDS est defini, ce dossier local est utilise a la place.
Les positions sont des indices de caracteres, fin exclue.
Le journal des requetes garde la longueur du texte, pas la phrase.
"""

import os
import sys
import tempfile
import time
from pathlib import Path

import streamlit as st

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from labels import TYPES  # noqa: E402
from app import (  # noqa: E402
    DEPOT_V3,
    FICHIERS_V3,
    PIED,
    TEXTE_COMPTAGE,
    TEXTE_JSON,
    TEXTE_RECHERCHE,
    analyser,
    anonymiser,
    compter_veille,
    export_json,
    graphique_veille,
    html_json,
    html_surlignage,
    indexer,
    lire_documents,
    note_analyse,
    tableau,
    tableau_colore,
)
from deploiement.fond import CSS_FOND, html_fond  # noqa: E402
from deploiement.journal import journaliser  # noqa: E402
from en_tete import entete_html  # noqa: E402

DEPOT_HF_V3 = "douaeelassal/ner-multinerd-fr-v3"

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

# Huit phrases du corpus qui, ensemble, couvert les 15 categories. Le libelle de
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


def lancer_exemple(phrase):
    st.session_state["texte_extraction"] = phrase
    st.session_state["lancer_extraction"] = True


def lancer_exemple_json(phrase):
    st.session_state["texte_json"] = phrase
    st.session_state["lancer_json"] = True


def pastilles(paires, prefixe, callback, libelle_est_un_type=False):
    """Rangees de 4 pastilles. Une phrase du corpus est inseree au clic.

    Avec libelle_est_un_type, le bouton affiche les types sortis par le V3 et
    la phrase complete apparait a la souris ; sinon c'est l'inverse.
    """
    for depart in range(0, len(paires), 4):
        rang = paires[depart:depart + 4]
        colonnes = st.columns(4)
        for position, (phrase, info) in enumerate(rang):
            with colonnes[position]:
                st.button(
                    info if libelle_est_un_type else phrase,
                    key=f"{prefixe}{depart + position}",
                    help=phrase if libelle_est_un_type else f"Attendu : {info}",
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


def page():
    st.set_page_config(
        page_title="Reconnaissance d'entités nommées en français",
        layout="centered",
    )
    st.markdown(
        """
        <style>
        html { background: #f4f8fc; }
        .stApp { background: transparent; color: #16324f; }
        .block-container { max-width: 920px; }
        h1, h2, h3, p, label, li { color: #16324f; }
        #MainMenu { visibility: hidden; }
        header[data-testid="stHeader"] { visibility: hidden; height: 0; }
        footer { visibility: hidden; }
        .stDeployButton { display: none; }
        .ner-entete {
          background: rgba(255, 255, 255, 0.88);
          border: 1px solid #dbe6f2;
          border-radius: 14px;
          padding: 12px 16px;
          box-shadow: 0 2px 10px rgba(16, 50, 79, 0.06);
        }
        .ner-auteurs {
          flex: 0 0 auto;
          text-align: right;
          color: #5f6b7a;
          font-size: 0.86rem;
          line-height: 1.45;
        }
        [data-testid="stTabs"] [role="tablist"] {
          position: sticky;
          top: 0;
          z-index: 5;
          gap: 2px;
          background: rgba(255, 255, 255, 0.96);
          border: 1px solid #dbe6f2;
          border-radius: 12px;
          padding: 5px;
          box-shadow: 0 2px 10px rgba(16, 50, 79, 0.07);
        }
        [data-testid="stTab"] {
          border-radius: 8px;
          padding: 7px 18px;
          color: #5f6b7a;
          font-weight: 600;
        }
        [data-testid="stTab"][data-selected="true"] {
          background: #16324f;
          color: #ffffff;
        }
        [data-testid="stTab"] p { color: inherit; font-size: 0.94rem; margin: 0; }
        .react-aria-SelectionIndicator { display: none; }
        [class*="st-key-exemple_"] button {
          background: #eceff3;
          border: none;
          box-shadow: none;
          border-radius: 999px;
          color: #5f6b7a;
          font-weight: 400;
          padding: 6px 15px;
          min-height: 0;
          line-height: 1.3;
          width: auto;
        }
        [class*="st-key-exemple_"] button p {
          font-size: 0.82rem;
          color: #5f6b7a;
          font-weight: 400;
          margin: 0;
        }
        [class*="st-key-exemple_"] button:hover,
        [class*="st-key-exemple_"] button:focus {
          background: #e0e6ed;
          color: #37465a;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<style>" + CSS_FOND + "</style>", unsafe_allow_html=True)
    st.html(html_fond())
    # st.markdown et non st.html : le chemin st.html retire les balises svg et
    # img, celui de st.markdown les garde.
    st.markdown(entete_html(), unsafe_allow_html=True)

    poids = preparer()
    onglet1, onglet2, onglet3, onglet4, onglet5 = st.tabs(
        ["Extraction", "Recherche", "Comptage", "Export JSON", "À propos"]
    )

    with onglet1:
        texte = st.text_area("Texte", height=96, key="texte_extraction")
        st.caption("Exemples prêts. Un clic remplit le texte et lance l'analyse.")
        pastilles(PHRASES_VITESSE, "exemple_", lancer_exemple)
        st.caption(
            "Les 15 catégories. Chaque pastille est une phrase du corpus où le "
            "V3 sort vraiment les types affichés ; la phrase complète apparait "
            "en survolant."
        )
        pastilles(PHRASES_TYPES, "exemple_types_", lancer_exemple, True)
        auto = st.session_state.pop("lancer_extraction", False)
        if st.button("Analyser", type="primary") or auto:
            debut = time.perf_counter()
            resultat = analyser(texte, poids, "v3")
            duree = int((time.perf_counter() - debut) * 1000)
            journaliser(
                "extraction",
                len(texte or ""),
                len(resultat["entites"]),
                duree,
                resultat["vide"],
            )
            st.session_state["extraction"] = (texte, resultat)
        if "extraction" in st.session_state:
            texte_vu, resultat = st.session_state["extraction"]
            if resultat["vide"]:
                st.write(resultat["message"])
            else:
                st.markdown("**Entités détectées**")
                st.html(html_surlignage(texte_vu, resultat["entites"]))
                st.caption(note_analyse(resultat))
                if resultat["entites"]:
                    # tableau_colore([]) renvoie "" et st.html refuse un corps vide.
                    st.html(
                        tableau_colore(
                            [
                                {
                                    "entite": ligne[0],
                                    "type": ligne[1],
                                    "debut": ligne[2],
                                    "fin": ligne[3],
                                }
                                for ligne in tableau(resultat["entites"])
                            ]
                        )
                    )
                import csv
                import io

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
                )
        if st.button("Anonymiser"):
            debut = time.perf_counter()
            resultat = analyser(texte, poids, "v3")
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
        anonyme = st.session_state.get("anonyme")
        if anonyme is not None:
            if anonyme["vide"]:
                st.write(anonyme["texte"])
            else:
                st.text_area("Texte anonymisé", anonyme["texte"], height=96)

    with onglet2:
        st.write(TEXTE_RECHERCHE)
        fichiers = st.file_uploader(
            "Fichiers .txt, .pdf ou .docx",
            type=["txt", "pdf", "docx"],
            accept_multiple_files=True,
            key="fichiers_recherche",
        )
        fournir = st.checkbox(
            "Utiliser les articles fournis, sans rien téléverser",
            key="articles_recherche",
            disabled=bool(fichiers),
        )
        if fichiers:
            for position, colonne in enumerate(st.columns(len(fichiers))):
                with colonne:
                    st.caption(fichiers[position].name)
                    st.button(
                        "Aperçu",
                        key=f"apercu_recherche_{position}",
                        on_click=apercu_televerse,
                        args=(position, "fichiers_recherche"),
                    )
        elif fournir:
            for position, colonne in enumerate(st.columns(len(ARTICLES))):
                with colonne:
                    st.caption(ARTICLES[position].name)
                    st.button(
                        "Aperçu",
                        key=f"apercu_article_{position}",
                        on_click=apercu_article,
                        args=(position,),
                    )
        if st.button("Voir les entités"):
            debut = time.perf_counter()
            if fournir:
                documents, messages = lire_articles()
            else:
                documents, messages = lire_documents(sauver_uploads(fichiers))
            if not documents:
                st.session_state.pop("lignes_par_type", None)
                st.session_state.pop("comptes_types", None)
                st.session_state["recherche_vide"] = (
                    messages[0] if messages else "Aucun fichier n'est chargé."
                )
                journaliser("recherche", 0, 0, int((time.perf_counter() - debut) * 1000), True)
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
            st.write(st.session_state["recherche_vide"])
        comptes = st.session_state.get("comptes_types")
        if comptes is not None:
            messages = st.session_state.get("messages_recherche") or []
            if messages:
                st.write(" ".join(messages))
            labels = [f"{type_} ({comptes[type_]})" for type_ in TYPES]
            label = st.selectbox("Type à chercher", labels)
            type_choisi = label.split(" ", 1)[0]
            lignes = st.session_state["lignes_par_type"][type_choisi]
            detail = f"{type_choisi} : {len(lignes)} occurrence(s)."
            if not lignes:
                detail += " Aucune entité de ce type dans ces fichiers."
            st.write(detail)
            if lignes:
                colorees = [
                    {
                        "entite": ligne["entite"],
                        "type": type_choisi,
                        "phrase": ligne["phrase"],
                        "document": ligne["document"],
                    }
                    for ligne in lignes
                ]
                st.html(tableau_colore(colorees))

    with onglet3:
        st.write(TEXTE_COMPTAGE)
        fichiers = st.file_uploader(
            "Fichiers .txt, .pdf ou .docx",
            type=["txt", "pdf", "docx"],
            accept_multiple_files=True,
            key="fichiers_veille",
        )
        fournir_veille = st.checkbox(
            "Utiliser les articles fournis, sans rien téléverser",
            key="articles_veille",
            disabled=bool(fichiers),
        )
        if fichiers:
            for position, colonne in enumerate(st.columns(len(fichiers))):
                with colonne:
                    st.caption(fichiers[position].name)
                    st.button(
                        "Aperçu",
                        key=f"apercu_veille_{position}",
                        on_click=apercu_televerse,
                        args=(position, "fichiers_veille"),
                    )
        elif fournir_veille:
            for position, colonne in enumerate(st.columns(len(ARTICLES))):
                with colonne:
                    st.caption(ARTICLES[position].name)
                    st.button(
                        "Aperçu",
                        key=f"apercu_article_veille_{position}",
                        on_click=apercu_article,
                        args=(position,),
                    )
        if st.button("Compter"):
            debut = time.perf_counter()
            if fournir_veille:
                documents, messages = lire_articles()
            else:
                documents, messages = lire_documents(sauver_uploads(fichiers))
            if not documents:
                st.session_state["comptage"] = {
                    "message": messages[0] if messages else "Aucun fichier n'est chargé.",
                    "lignes": None,
                }
                journaliser("veille", 0, 0, int((time.perf_counter() - debut) * 1000), True)
            else:
                lignes = compter_veille(documents, poids, "v3")
                duree = int((time.perf_counter() - debut) * 1000)
                journaliser("veille", sum(len(d["texte"]) for d in documents), len(lignes), duree, False)
                message = " ".join(messages)
                if not lignes:
                    message = (message + " Aucune entité trouvée.").strip()
                st.session_state["comptage"] = {"message": message, "lignes": lignes}
        comptage = st.session_state.get("comptage")
        if comptage is not None:
            if comptage["message"]:
                st.write(comptage["message"])
            if comptage["lignes"] is not None:
                st.pyplot(graphique_veille(comptage["lignes"]))
                if comptage["lignes"]:
                    st.html(
                        tableau_colore(
                            [
                                {
                                    "entite": ligne[0],
                                    "type": ligne[1],
                                    "occurrences": ligne[2],
                                    "documents": ligne[3],
                                }
                                for ligne in comptage["lignes"]
                            ]
                        )
                    )

    with onglet4:
        st.write(TEXTE_JSON)
        texte = st.text_area("Texte", height=96, key="texte_json")
        st.caption("Exemples prêts. Un clic remplit le texte et lance l'export.")
        pastilles(PHRASES_VITESSE, "exemple_json_", lancer_exemple_json)
        pastilles(PHRASES_TYPES, "exemple_json_types_", lancer_exemple_json, True)
        auto_json = st.session_state.pop("lancer_json", False)
        if st.button("Exporter JSON", type="primary") or auto_json:
            debut = time.perf_counter()
            resultat = analyser(texte or "", poids, "v3")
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
            if paquet["vide"]:
                st.write(paquet["message"])
            else:
                st.html(html_json(paquet["brut"]))
                st.button(
                    "Aperçu en popup",
                    key="apercu_json",
                    on_click=apercu_json,
                )
                st.download_button(
                    "Télécharger le JSON",
                    data=paquet["brut"].encode("utf-8"),
                    file_name="extraction_entites.json",
                    mime="application/json",
                )

    with onglet5:
        st.markdown(
            """
            ### Ce que fait cette application

            Elle envoie ton texte au modèle **V3** (CamemBERT affiné + couche CRF,
            110,6 M paramètres) et elle rend les entités nommées avec leur type et
            leur position dans le texte. Quatre usages, un par onglet : surligner un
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
        )

    st.caption(PIED)


page()
