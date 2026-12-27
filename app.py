"""Demo Gradio : extraction, recherche, veille et export JSON.

Le texte est coupe en phrases, chaque phrase en mots, puis le modele predit
une etiquette BIO par mot. Les mots au-dela de 128 sous-mots recoivent O.
Les positions sont des indices de caracteres dans le texte d'origine, fin exclue.
Les couleurs des types sont dans COULEURS, partagees par le surlignage et la veille.

Usage :
    python app.py --poids CHEMIN --modele v3
    python app.py --poids CHEMIN --modele v2 --port 7860
    python app.py --poids CHEMIN --modele v3 --test
    python app.py --poids CHEMIN --modele v3 --share

Sur un Space Hugging Face, sans argument : le V3 est telecharge depuis
douaeelassal/ner-multinerd-fr-v3. Un jeton n'est lu que dans HF_TOKEN.
"""

import argparse
import base64
import csv
import html
import json
import os
import re
import sys
import tempfile
from pathlib import Path

# ZeroGPU exige cet import avant torch. En local, le paquet spaces est absent.
if os.environ.get("SPACE_ID") or os.environ.get("HF_SPACE_ID"):
    try:
        import spaces
    except ImportError:
        spaces = None
else:
    spaces = None

RACINE = Path(os.environ.get("PROJET_DIR", Path(__file__).resolve().parent))
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

MOT = re.compile(r"[\w]+(?:[-'’,.][\w]+)*['’]?|[-'’]|[^\w\s]")
SRC = None
CACHE = {}
CACHE_SUCCES = 0
CACHE_APPELS = 0

# Un seul dictionnaire : surlignage de l'onglet 1 et barres de l'onglet 3.
COULEURS = {
    "PER": "#4e79a7",
    "ORG": "#f28e2b",
    "LOC": "#59a14f",
    "ANIM": "#e15759",
    "BIO": "#76b7b2",
    "CEL": "#edc948",
    "DIS": "#b07aa1",
    "EVE": "#ff9da7",
    "FOOD": "#9c755f",
    "INST": "#bab0ac",
    "MEDIA": "#86bcb6",
    "MYTH": "#8cd17d",
    "PLANT": "#b6992d",
    "TIME": "#499894",
    "VEHI": "#d37295",
}

NOTE = (
    "Écris les noms propres avec une majuscule. "
    "Les dates complètes, comme 14 juillet 1789, sont souvent non reconnues. "
    "Le modèle a été entraîné sur Wikipédia et Wikinews."
)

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
        "<div class=\"ner-entete\" style=\"display:flex;gap:14px;"
        "align-items:center;justify-content:space-between;\">"
        "<div style=\"display:flex;gap:14px;align-items:center;\">"
        + LOGO_HTML
        + "<div><div style=\"font-size:1.7rem;font-weight:750;line-height:1.2;color:#16324f;\">"
        "Reconnaissance d'entités nommées en français</div>"
        "<div style=\"margin-top:4px;font-size:1.02rem;color:#16324f;\">"
        + SOUS_TITRE
        + "</div></div></div>"
        "<div class=\"ner-auteurs\">Douae El Assal · Aymane El Ouazzani Touhami"
        "<br>ENSA Tétouan · 2026-2027</div>"
        "</div>"
        "<div class=\"ner-aide\" style=\"font-family:Georgia, 'Times New Roman', serif;"
        "font-size:1.05rem;background:#d7efff;border-left:4px solid #3b82f6;"
        "padding:12px 16px;border-radius:6px;color:#16324f;\">"
        "<strong>À lire avant de tester</strong>"
        "<ul style=\"margin:8px 0 0 18px;padding:0;\">"
        + points
        + "</ul></div>"
    )


TEXTE_RECHERCHE = (
    "Charge un ou plusieurs fichiers .txt, .pdf ou .docx. "
    "Tu ouvres la liste des types, avec le nombre d'occurrences. "
    "Tu choisis un type pour voir les entités, les phrases et les fichiers."
)
TEXTE_COMPTAGE = "Le comptage compte les entités dans plusieurs fichiers et montre les 10 plus citées."
TEXTE_JSON = "L'export JSON donne le texte et chaque entité avec son type et ses positions."
PIED = "Modèle chargé : V3"


def html_surlignage(texte, entites):
    """Meme surlignage colore sur la page Gradio et la page Streamlit."""
    morceaux = []
    for bout, type_ in surligner(texte, entites):
        safe = html.escape(bout)
        if type_ is None:
            morceaux.append(safe)
            continue
        couleur = COULEURS.get(type_, "#bab0ac")
        morceaux.append(
            "<span style=\"background:"
            + couleur
            + ";color:#ffffff;padding:1px 6px;border-radius:4px;font-weight:600;\">"
            + safe
            + " <small>"
            + html.escape(type_)
            + "</small></span>"
        )
    return (
        "<p style=\"line-height:1.9;font-size:1.05rem;color:#16324f;\">"
        + "".join(morceaux)
        + "</p>"
    )


def tableau_colore(lignes):
    """Meme tableau. Chaque entite et chaque type prennent la couleur du type."""
    if not lignes:
        return ""
    colonnes = list(lignes[0].keys())
    morceaux = [
        "<table style=\"width:100%;border-collapse:collapse;background:#ffffff;\">",
        "<tr>",
    ]
    for colonne in colonnes:
        morceaux.append(
            "<th style=\"text-align:left;padding:8px;border-bottom:1px solid #d5e2ef;color:#16324f;\">"
            + html.escape(str(colonne))
            + "</th>"
        )
    morceaux.append("</tr>")
    for ligne in lignes:
        type_ = ligne.get("type")
        couleur = COULEURS.get(type_, "#16324f")
        morceaux.append("<tr>")
        for colonne in colonnes:
            valeur = html.escape(str(ligne[colonne]))
            if colonne in ("entite", "type"):
                valeur = (
                    "<span style=\"color:"
                    + couleur
                    + ";font-weight:700;\">"
                    + valeur
                    + "</span>"
                )
            morceaux.append(
                "<td style=\"padding:8px;border-bottom:1px solid #e6eef6;color:#16324f;\">"
                + valeur
                + "</td>"
            )
        morceaux.append("</tr>")
    morceaux.append("</table>")
    return "".join(morceaux)


def html_lignes(lignes, colonnes):
    if not lignes:
        return ""
    return tableau_colore([dict(zip(colonnes, ligne)) for ligne in lignes])


def html_json(brut):
    return (
        "<pre style=\"background:#ffffff;padding:12px;border-radius:6px;"
        "overflow:auto;color:#16324f;white-space:pre-wrap;\">"
        + html.escape(brut)
        + "</pre>"
    )


def phrases(texte):
    """Decoupe le texte en phrases. Chaque phrase garde son debut dans le texte."""
    sorties = []
    debut = 0
    i = 0
    n = len(texte)
    while i < n:
        if texte[i] in ".!?…":
            j = i + 1
            while j < n and texte[j] in ".!?…":
                j += 1
            while j < n and texte[j] in " \t":
                j += 1
            if texte[debut:j].strip():
                sorties.append((debut, texte[debut:j]))
            debut = j
            i = j
            continue
        if texte[i] == "\n":
            if texte[debut:i].strip():
                sorties.append((debut, texte[debut:i]))
            debut = i + 1
            i += 1
            continue
        i += 1
    if debut < n and texte[debut:].strip():
        sorties.append((debut, texte[debut:]))
    return sorties


def mots_positions(phrase, decalage):
    """Mots et positions absolues (debut, fin), fin exclue."""
    mots, spans = [], []
    for trouve in MOT.finditer(phrase):
        mots.append(trouve.group())
        spans.append((decalage + trouve.start(), decalage + trouve.end()))
    return mots, spans


DEPOT_V3 = "douaeelassal/ner-multinerd-fr-v3"
FICHIERS_V3 = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "crf.pt",
)


def sur_space():
    return bool(os.environ.get("SPACE_ID") or os.environ.get("HF_SPACE_ID"))


def telecharger_poids(depot):
    """Telecharge les poids V3 publics. Le jeton, s'il existe, vient seulement de HF_TOKEN."""
    from huggingface_hub import snapshot_download

    jeton = os.environ.get("HF_TOKEN") or None
    return snapshot_download(
        repo_id=depot,
        allow_patterns=list(FICHIERS_V3),
        token=jeton,
    )


def charger(poids, modele):
    """Charge V2 ou V3 depuis le dossier passe en argument. Arret si un fichier manque."""
    global SRC
    if SRC is not None:
        return SRC
    dossier = Path(poids)
    manquants = [nom for nom in ("config.json", "model.safetensors", "tokenizer.json")
                 if not (dossier / nom).exists()]
    if modele == "v3" and not (dossier / "crf.pt").exists():
        manquants.append("crf.pt")
    if manquants:
        raise SystemExit(
            "ARRET : poids incomplets dans "
            + str(dossier)
            + " : "
            + ", ".join(manquants)
        )

    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(dossier))
    reseau = AutoModelForTokenClassification.from_pretrained(str(dossier))
    if modele == "v3":
        from v3_crf import CRF, ModeleCRF

        crf = CRF()
        crf.load_state_dict(torch.load(dossier / "crf.pt", map_location="cpu", weights_only=True))
        reseau = ModeleCRF(reseau, crf)
        tete = reseau.transformeur
    else:
        tete = reseau
    appareil = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reseau.to(appareil).eval()
    SRC = {
        "version": modele,
        "dossier": str(dossier),
        "tok": tok,
        "reseau": reseau,
        "tete": tete,
        "appareil": appareil,
    }
    print(f"[source] {modele} depuis {dossier} sur {appareil}")
    return SRC


def predire_mots(src, mots):
    """Une etiquette par mot. Un mot hors de la fenetre de 128 sous-mots recoit O."""
    import torch
    from labels import NOMS

    if not mots:
        return [], 0
    if src["version"] == "v3":
        from v3_crf import coller_crf

        lot = coller_crf([(mots, [0] * len(mots), ["O"] * len(mots))], src["tok"])
        ids = lot["input_ids"].to(src["appareil"])
        masque = lot["attention_mask"].to(src["appareil"])
        with torch.no_grad():
            emissions = src["reseau"].emissions(
                ids, masque, lot["idx"].to(src["appareil"])
            ).float()
            chemin = src["reseau"].crf.viterbi(
                emissions, lot["masque_chaine"].to(src["appareil"])
            )[0]
        etiquettes = []
        n = 0
        for pos in lot["positions"][0]:
            if pos < 0:
                etiquettes.append("O")
                continue
            etiquettes.append(NOMS[int(chemin[n])])
            n += 1
    else:
        from v2_finetune import coller

        lot = coller([(mots, [0] * len(mots))], src["tok"])
        ids = lot["input_ids"].to(src["appareil"])
        masque = lot["attention_mask"].to(src["appareil"])
        with torch.no_grad():
            logits = src["tete"](input_ids=ids, attention_mask=masque).logits
        pred = logits.argmax(dim=-1)[0]
        etiquettes = []
        for pos in lot["positions"][0]:
            etiquettes.append("O" if pos < 0 else NOMS[int(pred[pos])])
    return etiquettes, int(lot["rognes"][0])


def predire_phrase(src, phrase, mots):
    """Predit une phrase. La cle du cache est le texte de la phrase."""
    global CACHE_SUCCES, CACHE_APPELS
    CACHE_APPELS += 1
    if phrase in CACHE:
        CACHE_SUCCES += 1
        etiquettes, rognes = CACHE[phrase]
    else:
        etiquettes, rognes = predire_mots(src, mots)
        CACHE[phrase] = (list(etiquettes), rognes)
    print(f"cache : {CACHE_SUCCES} succès / {CACHE_APPELS} appels")
    return etiquettes, rognes


def entites_phrase(texte, mots, spans, etiquettes):
    """Regroupe B-/I- . debut et fin sont des indices du texte d'origine, fin exclue."""
    trouvees, alertes = [], []
    i = 0
    while i < len(mots):
        etiquette = etiquettes[i]
        if etiquette == "O":
            i += 1
            continue
        tete, type_ = etiquette.split("-", 1)
        if tete == "I":
            alertes.append(f"I-{type_} sans B-{type_} devant « {mots[i]} »")
        debut_mot = i
        i += 1
        while i < len(etiquettes) and etiquettes[i] == f"I-{type_}":
            i += 1
        debut = spans[debut_mot][0]
        fin = spans[i - 1][1]
        trouvees.append({
            "texte": texte[debut:fin],
            "type": type_,
            "debut": debut,
            "fin": fin,
        })
    return trouvees, alertes


def analyser(texte, poids, modele):
    """Phrases, mots, etiquettes, entites. Le texte vide est refuse poliment."""
    texte = texte or ""
    if not texte.strip():
        return {
            "vide": True,
            "message": "Le texte est vide. Ecris une phrase, puis relance l'analyse.",
            "entites": [],
            "rognes": 0,
            "alertes": [],
            "lignes": [],
            "phrases": [],
        }
    src = charger(poids, modele)
    entites, alertes, lignes, rognes, phrases_lues = [], [], [], 0, []
    for decalage, phrase in phrases(texte):
        mots, spans = mots_positions(phrase, decalage)
        etiquettes, n_rognes = predire_phrase(src, phrase, mots)
        rognes += n_rognes
        for mot, (debut, fin), etiquette in zip(mots, spans, etiquettes):
            lignes.append((mot, etiquette, debut, fin))
        trouvees, alertes_phrase = entites_phrase(texte, mots, spans, etiquettes)
        for entite in trouvees:
            entite["phrase"] = phrase.strip()
        entites.extend(trouvees)
        alertes.extend(alertes_phrase)
        phrases_lues.append(phrase)
    controler_positions(texte, entites)
    return {
        "vide": False,
        "message": "",
        "entites": entites,
        "rognes": rognes,
        "alertes": alertes,
        "lignes": lignes,
        "phrases": phrases_lues,
    }


def surligner(texte, entites):
    """Segments du texte d'origine pour HighlightedText."""
    if not entites:
        return [(texte, None)] if texte else [("", None)]
    morceaux = []
    index = 0
    for entite in entites:
        if entite["debut"] > index:
            morceaux.append((texte[index:entite["debut"]], None))
        morceaux.append((texte[entite["debut"]:entite["fin"]], entite["type"]))
        index = entite["fin"]
    if index < len(texte):
        morceaux.append((texte[index:], None))
    return [(m, t) for m, t in morceaux if m]


def tableau(entites):
    return [[e["texte"], e["type"], e["debut"], e["fin"]] for e in entites]


def controler_positions(texte, entites):
    for entite in entites:
        if texte[entite["debut"]:entite["fin"]] != entite["texte"]:
            raise SystemExit(
                "ARRET : position fausse pour "
                + entite["texte"]
                + f" [{entite['debut']}:{entite['fin']}]"
            )


def normaliser(texte):
    """Minuscules et espaces nettoyes. La forme d'origine reste affichee ailleurs."""
    return " ".join((texte or "").lower().split())


def dossier_temporaire():
    return Path(tempfile.gettempdir())


def ecrire_csv(entites):
    chemin = dossier_temporaire() / "extraction_entites.csv"
    with chemin.open("w", encoding="utf-8-sig", newline="") as fichier:
        plume = csv.writer(fichier)
        plume.writerow(["entite", "type", "debut", "fin"])
        for entite in entites:
            plume.writerow([entite["texte"], entite["type"], entite["debut"], entite["fin"]])
    return str(chemin)


def export_json(texte, entites):
    paquet = {
        "texte": texte,
        "entites": [
            {
                "texte": entite["texte"],
                "type": entite["type"],
                "debut": entite["debut"],
                "fin": entite["fin"],
            }
            for entite in entites
        ],
    }
    return json.dumps(paquet, ensure_ascii=False, indent=2)


def ecrire_json(texte, entites):
    chemin = dossier_temporaire() / "extraction_entites.json"
    chemin.write_text(export_json(texte, entites), encoding="utf-8")
    return str(chemin)


def anonymiser(texte, entites):
    """Remplace chaque entite par [TYPE], en partant de la fin."""
    sortie = texte
    for entite in sorted(entites, key=lambda e: e["debut"], reverse=True):
        sortie = sortie[:entite["debut"]] + "[" + entite["type"] + "]" + sortie[entite["fin"]:]
    return sortie


def chemin_fichier(fichier):
    if fichier is None:
        return None
    if isinstance(fichier, (str, Path)):
        return Path(fichier)
    nom = getattr(fichier, "name", None)
    return Path(nom) if nom else None


def lire_texte_fichier(chemin):
    brut = chemin.read_bytes()
    try:
        return brut.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return brut.decode("latin-1"), "latin-1"


def lire_pdf(chemin):
    """Extrait le texte d'un PDF. Un PDF scanne, sans texte, rend une chaine vide."""
    from pypdf import PdfReader

    lecteur = PdfReader(str(chemin))
    pages = []
    for page in lecteur.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def lire_docx(chemin):
    """Extrait les paragraphes et les tableaux d'un fichier DOCX."""
    from docx import Document

    document = Document(str(chemin))
    morceaux = [paragraphe.text for paragraphe in document.paragraphs]
    for tableau_doc in document.tables:
        for ligne in tableau_doc.rows:
            morceaux.append(" ".join(cellule.text for cellule in ligne.cells))
    return "\n".join(morceaux)


def noms_documents(chemins):
    """Garde le nom du fichier. Si deux fichiers ont le meme nom, ajoute un numero."""
    vus = {}
    noms = []
    for chemin in chemins:
        base = chemin.name
        vus[base] = vus.get(base, 0) + 1
        noms.append(base if vus[base] == 1 else f"{base} ({vus[base]})")
    return noms


def lire_documents(fichiers):
    """Lit plusieurs .txt, .pdf ou .docx. Retourne (documents, messages)."""
    if not fichiers:
        return [], ["Aucun fichier n'est chargé."]
    chemins = []
    for fichier in fichiers:
        chemin = chemin_fichier(fichier)
        if chemin is not None and chemin.exists():
            chemins.append(chemin)
    if not chemins:
        return [], ["Aucun fichier n'est chargé."]
    messages = []
    if len(chemins) >= 5:
        messages.append(f"Analyse de {len(chemins)} fichiers en cours. Cela peut prendre un moment.")
        print(messages[-1])
    documents = []
    for nom, chemin in zip(noms_documents(chemins), chemins):
        suffixe = chemin.suffix.lower()
        try:
            if suffixe == ".pdf":
                texte, encodage = lire_pdf(chemin), "pdf"
            elif suffixe == ".docx":
                texte, encodage = lire_docx(chemin), "docx"
            elif suffixe in (".txt", ""):
                texte, encodage = lire_texte_fichier(chemin)
            else:
                messages.append(f"{nom} n'est pas un fichier .txt, .pdf ou .docx.")
                continue
        except Exception:
            messages.append(f"{nom} n'a pas pu être lu.")
            continue
        if encodage == "latin-1":
            messages.append(f"{nom} n'est pas en UTF-8. Lecture faite en latin-1.")
        if not texte.strip():
            if suffixe == ".pdf":
                messages.append(f"{nom} ne contient pas de texte lisible.")
            else:
                messages.append(f"{nom} est vide.")
            continue
        documents.append({"nom": nom, "texte": texte, "encodage": encodage})
    return documents, messages


def indexer(documents, poids, modele):
    """Index {entite normalisee: [(document, phrase, type, forme d'origine)]}."""
    index = {}
    for document in documents:
        resultat = analyser(document["texte"], poids, modele)
        for entite in resultat["entites"]:
            cle = normaliser(entite["texte"])
            index.setdefault(cle, []).append((
                document["nom"],
                entite["phrase"],
                entite["type"],
                entite["texte"],
            ))
    return index


def chercher(index, requete, contient):
    cle = normaliser(requete)
    if not cle:
        return [], "Ecris une entité à chercher."
    lignes = []
    formes = []
    for nom, entrees in index.items():
        if (contient and cle in nom) or ((not contient) and cle == nom):
            for document, phrase, type_, forme in entrees:
                lignes.append([document, phrase, type_])
                formes.append(forme)
    if not lignes:
        return [], "Aucune phrase ne contient cette entité."
    return lignes, "Forme trouvée : " + ", ".join(dict.fromkeys(formes))


def compter_veille(documents, poids, modele):
    """Compte les entites. Le regroupement utilise la forme normalisee."""
    comptes = {}
    for document in documents:
        resultat = analyser(document["texte"], poids, modele)
        vus_ici = set()
        for entite in resultat["entites"]:
            cle = (normaliser(entite["texte"]), entite["type"])
            if cle not in comptes:
                comptes[cle] = {
                    "forme": entite["texte"],
                    "type": entite["type"],
                    "occurrences": 0,
                    "documents": set(),
                }
            comptes[cle]["occurrences"] += 1
            comptes[cle]["documents"].add(document["nom"])
            vus_ici.add(cle)
    lignes = []
    for item in comptes.values():
        lignes.append([
            item["forme"],
            item["type"],
            item["occurrences"],
            len(item["documents"]),
        ])
    lignes.sort(key=lambda ligne: (-ligne[2], ligne[0]))
    return lignes


def graphique_veille(lignes):
    """Barres des 10 entites les plus citees, une couleur par type, avec legende."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    top = lignes[:10]
    figure, ax = plt.subplots(figsize=(8, 4.2))
    if not top:
        ax.set_axis_off()
        ax.set_title("Aucune entité à afficher")
        figure.tight_layout()
        return figure
    noms = [ligne[0] for ligne in top][::-1]
    valeurs = [ligne[2] for ligne in top][::-1]
    couleurs = [COULEURS.get(ligne[1], "#bab0ac") for ligne in top][::-1]
    ax.barh(noms, valeurs, color=couleurs)
    ax.set_xlabel("Occurrences")
    presents = []
    for ligne in top:
        if ligne[1] not in presents:
            presents.append(ligne[1])
    ax.legend(
        handles=[Patch(facecolor=COULEURS.get(type_, "#bab0ac"), label=type_) for type_ in presents],
        title="Type",
    )
    figure.tight_layout()
    return figure


def note_analyse(resultat):
    if resultat["vide"]:
        return resultat["message"]
    if not resultat["entites"]:
        note = "Aucune entite dans ce texte."
    else:
        note = f"{len(resultat['entites'])} entite(s)."
    if resultat["rognes"]:
        note += (
            f" Fenetre de 128 sous-mots : {resultat['rognes']} mot(s) "
            "hors fenetre, etiquetes O."
        )
    if resultat["alertes"]:
        note += " " + " ".join(resultat["alertes"])
    return note


def construire(poids, modele):
    try:
        import gradio as gr
    except Exception as exc:
        raise SystemExit(
            f"ARRET : import gradio echoue ({type(exc).__name__} : {exc}).\n"
            "Sur ce PC, si NO_PROXY contient [::1] :\n"
            '  PowerShell : $env:NO_PROXY="localhost,127.0.0.1"; python app.py --poids CHEMIN --modele v3'
        ) from exc

    def extraire(texte):
        resultat = analyser(texte, poids, modele)
        if resultat["vide"]:
            return (
                gr.update(visible=False),
                gr.update(value="<p>" + html.escape(resultat["message"]) + "</p>", visible=True),
                gr.update(value="", visible=False),
                gr.update(value="", visible=False),
                gr.update(value=None, visible=False),
            )
        lignes = [
            {
                "entite": ligne[0],
                "type": ligne[1],
                "debut": ligne[2],
                "fin": ligne[3],
            }
            for ligne in tableau(resultat["entites"])
        ]
        return (
            gr.update(visible=True),
            gr.update(value=html_surlignage(texte, resultat["entites"]), visible=True),
            gr.update(value=tableau_colore(lignes), visible=True),
            gr.update(value=note_analyse(resultat), visible=True),
            gr.update(value=ecrire_csv(resultat["entites"]), visible=True),
        )

    def faire_csv(texte):
        resultat = analyser(texte or "", poids, modele)
        if resultat["vide"]:
            return None
        return ecrire_csv(resultat["entites"])

    def faire_anonyme(texte):
        resultat = analyser(texte or "", poids, modele)
        if resultat["vide"]:
            return gr.update(value=resultat["message"], visible=True)
        return gr.update(value=anonymiser(texte, resultat["entites"]), visible=True)

    def voir_entites(fichiers):
        from labels import TYPES

        documents, messages = lire_documents(fichiers)
        vide = gr.update(choices=[], value=None, visible=False)
        colonnes = ["entite", "type", "phrase", "document"]
        if not documents:
            texte = messages[0] if messages else "Aucun fichier n'est chargé."
            return vide, {}, texte, gr.update(value="", visible=False), ""
        index = indexer(documents, poids, modele)
        comptes = {type_: 0 for type_ in TYPES}
        lignes_par_type = {type_: [] for type_ in TYPES}
        for entrees in index.values():
            for document, phrase, type_, forme in entrees:
                if type_ not in lignes_par_type:
                    continue
                comptes[type_] += 1
                lignes_par_type[type_].append([forme, type_, phrase, document])
        labels = [f"{type_} ({comptes[type_]})" for type_ in TYPES]
        premier = labels[0]
        lignes = lignes_par_type[TYPES[0]]
        detail = f"{TYPES[0]} : {len(lignes)} occurrence(s)."
        if not lignes:
            detail += " Aucune entité de ce type dans ces fichiers."
        message = " ".join(messages)
        return (
            gr.update(choices=labels, value=premier, visible=True),
            lignes_par_type,
            message,
            gr.update(value=html_lignes(lignes, colonnes), visible=bool(lignes)),
            detail,
        )

    def choisir_type(label, lignes_par_type):
        colonnes = ["entite", "type", "phrase", "document"]
        if not label or not lignes_par_type:
            return gr.update(value="", visible=False), ""
        type_ = label.split(" ", 1)[0]
        lignes = lignes_par_type.get(type_, [])
        detail = f"{type_} : {len(lignes)} occurrence(s)."
        if not lignes:
            return gr.update(value="", visible=False), detail + " Aucune entité de ce type dans ces fichiers."
        return (
            gr.update(value=html_lignes(lignes, colonnes), visible=True),
            detail,
        )

    def faire_veille(fichiers):
        documents, messages = lire_documents(fichiers)
        if not documents:
            texte = " ".join(messages) if messages else "Aucun fichier n'est chargé."
            return (
                texte,
                gr.update(value=None, visible=False),
                gr.update(value="", visible=False),
            )
        lignes = compter_veille(documents, poids, modele)
        message = " ".join(messages)
        if not lignes:
            message = (message + " Aucune entité trouvée.").strip()
        table = [
            {
                "entite": ligne[0],
                "type": ligne[1],
                "occurrences": ligne[2],
                "documents": ligne[3],
            }
            for ligne in lignes
        ]
        return (
            message,
            gr.update(value=graphique_veille(lignes), visible=True),
            gr.update(value=tableau_colore(table), visible=bool(lignes)),
        )

    def faire_json(texte):
        resultat = analyser(texte or "", poids, modele)
        if resultat["vide"]:
            return (
                gr.update(value="<p>" + html.escape(resultat["message"]) + "</p>", visible=True),
                gr.update(value=None, visible=False),
            )
        brut = export_json(texte, resultat["entites"])
        return (
            gr.update(value=html_json(brut), visible=True),
            gr.update(value=ecrire_json(texte, resultat["entites"]), visible=True),
        )

    with gr.Blocks(title="Reconnaissance d'entités nommées en français") as page:
        gr.HTML(entete_html())
        with gr.Tabs():
            with gr.Tab("Extraction"):
                texte1 = gr.Textbox(lines=5, label="Texte")
                analyser1 = gr.Button("Analyser", variant="primary")
                titre_entites = gr.Markdown("**Entités détectées**", visible=False)
                surlignage = gr.HTML(visible=False)
                detail1 = gr.Markdown(visible=False)
                table1 = gr.HTML(visible=False)
                csv_fichier = gr.DownloadButton("Exporter CSV", visible=False)
                anonyme_btn = gr.Button("Anonymiser")
                anonyme_sortie = gr.Textbox(label="Texte anonymisé", lines=4, visible=False)
                analyser1.click(
                    extraire,
                    texte1,
                    [titre_entites, surlignage, table1, detail1, csv_fichier],
                )
                anonyme_btn.click(faire_anonyme, texte1, anonyme_sortie)
            with gr.Tab("Recherche"):
                gr.Markdown(TEXTE_RECHERCHE)
                fichiers2 = gr.File(
                    label="Fichiers .txt, .pdf ou .docx",
                    file_count="multiple",
                    file_types=[".txt", ".pdf", ".docx"],
                )
                voir_btn = gr.Button("Voir les entités")
                message2 = gr.Markdown()
                type_liste = gr.Dropdown(label="Type à chercher", choices=[], visible=False)
                detail2 = gr.Markdown()
                table2 = gr.HTML(visible=False)
                etat_types = gr.State({})
                voir_btn.click(
                    voir_entites,
                    fichiers2,
                    [type_liste, etat_types, message2, table2, detail2],
                )
                type_liste.change(choisir_type, [type_liste, etat_types], [table2, detail2])
            with gr.Tab("Comptage"):
                gr.Markdown(TEXTE_COMPTAGE)
                fichiers3 = gr.File(
                    label="Fichiers .txt, .pdf ou .docx",
                    file_count="multiple",
                    file_types=[".txt", ".pdf", ".docx"],
                )
                veille_btn = gr.Button("Compter")
                detail3 = gr.Markdown()
                graphique = gr.Plot(label="10 entités les plus citées", visible=False)
                table3 = gr.HTML(visible=False)
                veille_btn.click(faire_veille, fichiers3, [detail3, graphique, table3])
            with gr.Tab("Export JSON"):
                gr.Markdown(TEXTE_JSON)
                texte4 = gr.Textbox(lines=5, label="Texte")
                json_btn = gr.Button("Exporter JSON")
                json_sortie = gr.HTML(visible=False)
                json_fichier = gr.DownloadButton("Télécharger le JSON", visible=False)
                json_btn.click(faire_json, texte4, [json_sortie, json_fichier])
        gr.Markdown(PIED)
    return page


def principal():
    lecture = argparse.ArgumentParser(description="Demo Gradio du modele NER francais.")
    lecture.add_argument("--poids", default=None, help="dossier des poids V2 ou V3")
    lecture.add_argument("--modele", choices=("v2", "v3"), default=None)
    lecture.add_argument(
        "--depot",
        default=None,
        help="depot Hugging Face des poids V3, utilise seulement sans --poids",
    )
    lecture.add_argument("--port", type=int, default=7860)
    lecture.add_argument(
        "--workdir",
        default=None,
        help="racine du projet ; sinon PROJET_DIR, sinon le dossier de app.py",
    )
    lecture.add_argument("--test", action="store_true", help="phrase de controle, sans serveur")
    lecture.add_argument(
        "--share",
        action="store_true",
        help="cree un lien public temporaire Gradio",
    )
    opt = lecture.parse_args()
    if opt.workdir:
        os.environ["PROJET_DIR"] = opt.workdir

    if sur_space():
        if not opt.modele:
            opt.modele = "v3"
        if not opt.poids:
            if opt.modele != "v3":
                raise SystemExit("ARRET : le Space ne charge que le modele V3.")
            depot = opt.depot or os.environ.get("NER_HF_DEPOT") or DEPOT_V3
            opt.poids = telecharger_poids(depot)
    elif not opt.modele:
        raise SystemExit("ARRET : indique --modele (v2 ou v3).")
    elif not opt.poids:
        if opt.modele != "v3":
            raise SystemExit("ARRET : seuls les poids V3 sont publics, indique --poids pour V2.")
        depot = opt.depot or os.environ.get("NER_HF_DEPOT") or DEPOT_V3
        opt.poids = telecharger_poids(depot)

    if opt.test:
        vide = analyser("", opt.poids, opt.modele)
        print("[vide]", vide["message"])
        phrase = "Marie Curie est née à Varsovie en 1867."
        resultat = analyser(phrase, opt.poids, opt.modele)
        print("[test] phrase :", phrase)
        print("[test] entites :")
        for entite in resultat["entites"]:
            print(
                f"  {entite['texte']}\t{entite['type']}\t"
                f"{entite['debut']}:{entite['fin']}\t"
                f"extrait={phrase[entite['debut']:entite['fin']]}"
            )
        print("[test] json :")
        print(export_json(phrase, resultat["entites"]))
        return

    charger(opt.poids, opt.modele)
    hote = "0.0.0.0" if sur_space() else "127.0.0.1"
    print(f"[demo] ouvrir http://127.0.0.1:{opt.port}")
    import gradio as gr

    theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate")
    # Le navigateur en mode sombre ajoute la classe dark. La page reste claire.
    css = (
        ":root, html, body { color-scheme: light !important; }"
        "body, .gradio-container { background: #f4f8fc !important; color: #16324f !important; }"
        ".dark, .dark body, .dark .gradio-container { background: #f4f8fc !important; color: #16324f !important; }"
        ".gradio-container { max-width: 920px !important; margin-left: auto !important; margin-right: auto !important; padding-left: 20px !important; padding-right: 20px !important; }"
        "footer { display: none !important; }"
        ".gradio-container button.primary, .gradio-container button.secondary { width: auto !important; min-width: 7.5rem !important; }"
    )
    js_clair = """
    () => {
      const forcerClair = () => {
        document.documentElement.classList.remove("dark");
        if (document.body) document.body.classList.remove("dark");
        document.documentElement.style.colorScheme = "light";
        if (document.body) document.body.style.colorScheme = "light";
      };
      forcerClair();
      if (!document.getElementById("style-identique")) {
        const style = document.createElement("style");
        style.id = "style-identique";
        style.textContent = ".gradio-container button.primary, .gradio-container button.secondary { width: fit-content !important; min-width: 7.5rem !important; align-self: flex-start !important; display: inline-flex !important; } .gradio-container button.secondary { border: 1px solid #d5e2ef !important; } .gradio-container .prose, .gradio-container .html-container { max-width: none !important; }";
        document.head.appendChild(style);
      }
      const observateur = new MutationObserver(forcerClair);
      observateur.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
      if (document.body) {
        observateur.observe(document.body, { attributes: true, attributeFilter: ["class"] });
      }
    }
    """
    page = construire(opt.poids, opt.modele)
    if spaces is not None:
        # ZeroGPU exige au moins une fonction decoree. L'analyse reste sur le CPU.
        @spaces.GPU
        def _reserve_zero_gpu():
            return None

    page.launch(
        server_name=hote,
        server_port=opt.port,
        share=opt.share,
        theme=theme,
        css=css,
        js=js_clair,
    )


if __name__ == "__main__":
    principal()
