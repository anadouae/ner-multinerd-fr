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
    entete_html,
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
from deploiement.journal import journaliser  # noqa: E402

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


def lancer_exemple(phrase):
    st.session_state["texte_extraction"] = phrase
    st.session_state["lancer_extraction"] = True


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
        .stApp { background: #f4f8fc; color: #16324f; }
        .block-container { max-width: 920px; }
        h1, h2, h3, p, label, li { color: #16324f; }
        #MainMenu { visibility: hidden; }
        header[data-testid="stHeader"] { visibility: hidden; height: 0; }
        footer { visibility: hidden; }
        .stDeployButton { display: none; }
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
    st.markdown(entete_html(), unsafe_allow_html=True)

    poids = preparer()
    onglet1, onglet2, onglet3, onglet4 = st.tabs(
        ["Extraction", "Recherche", "Comptage", "Export JSON"]
    )

    with onglet1:
        texte = st.text_area("Texte", height=96, key="texte_extraction")
        st.caption("Exemples prêts. Un clic remplit le texte et lance l'analyse.")
        for depart in range(0, len(PHRASES_VITESSE), 4):
            rang = PHRASES_VITESSE[depart:depart + 4]
            colonnes = st.columns(4)
            for position, (phrase, attendu) in enumerate(rang):
                with colonnes[position]:
                    st.button(
                        phrase,
                        key=f"exemple_{depart + position}",
                        help=f"Attendu : {attendu}",
                        on_click=lancer_exemple,
                        args=(phrase,),
                    )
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
        if st.button("Voir les entités"):
            debut = time.perf_counter()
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
        if st.button("Compter"):
            debut = time.perf_counter()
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
        if st.button("Exporter JSON"):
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
                st.download_button(
                    "Télécharger le JSON",
                    data=paquet["brut"].encode("utf-8"),
                    file_name="extraction_entites.json",
                    mime="application/json",
                )

    st.caption(PIED)


page()
