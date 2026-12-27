"""En-tete partage par la page Gradio et la page Streamlit.

Le logo est le PNG fourni, encode en data URI, pour que la page reste
autonome apres le chargement de la feuille de style.
"""

import base64
from pathlib import Path

SOUS_TITRE = "Colle un texte. Le modèle marque les personnes, les lieux et les autres noms."

AIDE_TEST = (
    "Écris les noms propres avec une majuscule. Sans majuscule, le modèle les manque souvent.",
    "Une année seule, comme 1985, est parfois reconnue. Une date complète, comme 14 juillet 1789, est souvent manquée.",
    "Le modèle a appris sur des textes de Wikipédia et de Wikinews.",
    "Dans Recherche et Comptage, charge un fichier .txt, .pdf ou .docx. Un PDF qui est seulement une image ne peut pas être lu.",
)

FICHIER_LOGO = Path(__file__).resolve().parent / "deploiement" / "logo.png"

LOGO_HTML = (
    "<img src=\"data:image/png;base64,"
    + base64.b64encode(FICHIER_LOGO.read_bytes()).decode("ascii")
    + "\" alt=\"Logo NER\" style=\"flex:0 0 58px;height:58px;width:auto;"
    "object-fit:contain;\">"
)


def entete_html():
    """Meme en-tete pour la page Gradio et la page Streamlit."""
    points = "".join(f"<li>{phrase}</li>" for phrase in AIDE_TEST)
    return (
        "<div class=\"ner-entete\" style=\"display:flex;gap:14px;align-items:center;\">"
        + LOGO_HTML
        + "<div><div style=\"font-size:1.7rem;font-weight:750;line-height:1.2;color:#16324f;\">"
        "Reconnaissance d'entités nommées en français</div>"
        "<div style=\"margin-top:4px;font-size:1.02rem;color:#16324f;\">"
        + SOUS_TITRE
        + "</div></div></div>"
        "<div class=\"ner-aide\" style=\"font-family:Georgia, 'Times New Roman', serif;"
        "max-width:620px;font-size:0.84rem;line-height:1.5;background:#eaf5ff;"
        "border-left:3px solid #3b82f6;padding:8px 12px;border-radius:6px;color:#37465a;\">"
        "<strong>À lire avant de tester</strong>"
        "<ul style=\"margin:4px 0 0 16px;padding:0;\">"
        + points
        + "</ul></div>"
    )
