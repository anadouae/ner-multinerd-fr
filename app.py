"""Demo Gradio : extraction, recherche, veille et export JSON.

Le texte est coupe en phrases, chaque phrase en mots, puis le modele predit
une etiquette BIO par mot. Les mots au-dela de 128 sous-mots recoivent O.
Les positions sont des indices de caracteres dans le texte d'origine, fin exclue.
Les couleurs des types sont dans COULEURS, partagees par le surlignage et la veille.

Usage :
    python app.py --poids CHEMIN --modele v3
    python app.py --poids CHEMIN --modele v2 --port 7860
    python app.py --poids CHEMIN --modele v3 --test
"""

import argparse
import csv
import json
import os
import re
import sys
import tempfile
from pathlib import Path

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
    """Lit plusieurs .txt. Retourne (documents, messages)."""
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
        texte, encodage = lire_texte_fichier(chemin)
        if encodage != "utf-8":
            messages.append(f"{nom} n'est pas en UTF-8. Lecture faite en latin-1.")
        if not texte.strip():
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
            return [("", None)], [], resultat["message"], None, ""
        return (
            surligner(texte, resultat["entites"]),
            tableau(resultat["entites"]),
            note_analyse(resultat),
            ecrire_csv(resultat["entites"]),
            "",
        )

    def faire_csv(texte):
        resultat = analyser(texte or "", poids, modele)
        if resultat["vide"]:
            return None
        return ecrire_csv(resultat["entites"])

    def faire_anonyme(texte):
        resultat = analyser(texte or "", poids, modele)
        if resultat["vide"]:
            return resultat["message"]
        return anonymiser(texte, resultat["entites"])

    def faire_recherche(fichiers, requete, contient):
        documents, messages = lire_documents(fichiers)
        if not documents and messages == ["Aucun fichier n'est chargé."]:
            return [], messages[0]
        if not documents:
            return [], " ".join(messages) if messages else "Aucun fichier n'est chargé."
        index = indexer(documents, poids, modele)
        lignes, message = chercher(index, requete, bool(contient))
        if messages:
            message = " ".join(messages) + " " + message
        return lignes, message

    def faire_veille(fichiers):
        documents, messages = lire_documents(fichiers)
        if not documents:
            vide = graphique_veille([])
            return vide, [], " ".join(messages) if messages else "Aucun fichier n'est chargé."
        lignes = compter_veille(documents, poids, modele)
        message = " ".join(messages) if messages else f"{len(lignes)} entité(s) comptée(s)."
        if not lignes:
            message = (message + " Aucune entité trouvée.").strip()
        return graphique_veille(lignes), lignes, message

    def faire_json(texte):
        resultat = analyser(texte or "", poids, modele)
        if resultat["vide"]:
            return resultat["message"], None
        brut = export_json(texte, resultat["entites"])
        return brut, ecrire_json(texte, resultat["entites"])

    with gr.Blocks(title="Reconnaissance d'entités nommées en français") as page:
        gr.Markdown("# Reconnaissance d'entités nommées en français")
        gr.Markdown("Douae El Assal · Aymane El Ouazzani Touhami · ENSA Tétouan")
        gr.Markdown(NOTE)
        with gr.Tabs():
            with gr.Tab("Extraction"):
                texte1 = gr.Textbox(lines=5, label="Texte")
                analyser1 = gr.Button("Analyser")
                surlignage = gr.HighlightedText(
                    show_legend=True,
                    label="Entités détectées",
                    color_map=COULEURS,
                )
                table1 = gr.Dataframe(
                    headers=["entite", "type", "debut", "fin"],
                    label="Entités et positions",
                    interactive=False,
                )
                detail1 = gr.Markdown()
                csv_btn = gr.Button("Exporter CSV")
                csv_fichier = gr.File(label="CSV")
                anonyme_btn = gr.Button("Anonymiser")
                anonyme_sortie = gr.Textbox(label="Texte anonymisé", lines=4)
                analyser1.click(extraire, texte1, [surlignage, table1, detail1, csv_fichier, anonyme_sortie])
                csv_btn.click(faire_csv, texte1, csv_fichier)
                anonyme_btn.click(faire_anonyme, texte1, anonyme_sortie)
            with gr.Tab("Recherche"):
                fichiers2 = gr.File(label="Fichiers .txt", file_count="multiple", file_types=[".txt"])
                requete = gr.Textbox(label="Entité")
                contient = gr.Checkbox(label="contient", value=False)
                chercher_btn = gr.Button("Chercher")
                table2 = gr.Dataframe(
                    headers=["document", "phrase", "type"],
                    interactive=False,
                )
                detail2 = gr.Markdown()
                chercher_btn.click(faire_recherche, [fichiers2, requete, contient], [table2, detail2])
            with gr.Tab("Veille"):
                fichiers3 = gr.File(label="Fichiers .txt", file_count="multiple", file_types=[".txt"])
                veille_btn = gr.Button("Compter")
                graphique = gr.Plot(label="10 entités les plus citées")
                table3 = gr.Dataframe(
                    headers=["entite", "type", "occurrences", "nombre de documents"],
                    interactive=False,
                )
                detail3 = gr.Markdown()
                veille_btn.click(faire_veille, fichiers3, [graphique, table3, detail3])
            with gr.Tab("Export JSON"):
                texte4 = gr.Textbox(lines=5, label="Texte")
                json_btn = gr.Button("Exporter JSON")
                json_sortie = gr.Textbox(label="JSON", lines=12)
                json_fichier = gr.File(label="Fichier JSON")
                json_btn.click(faire_json, texte4, [json_sortie, json_fichier])
        gr.Markdown(f"Modèle chargé : {modele.upper()}  \nPoids : `{poids}`")
    return page


def principal():
    lecture = argparse.ArgumentParser(description="Demo Gradio du modele NER francais.")
    lecture.add_argument("--poids", required=True, help="dossier des poids V2 ou V3")
    lecture.add_argument("--modele", choices=("v2", "v3"), required=True)
    lecture.add_argument("--port", type=int, default=7860)
    lecture.add_argument(
        "--workdir",
        default=None,
        help="racine du projet ; sinon PROJET_DIR, sinon le dossier de app.py",
    )
    lecture.add_argument("--test", action="store_true", help="phrase de controle, sans serveur")
    opt = lecture.parse_args()
    if opt.workdir:
        os.environ["PROJET_DIR"] = opt.workdir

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
    print(f"[demo] ouvrir http://127.0.0.1:{opt.port}")
    import gradio as gr

    theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate")
    css = (
        "body, .gradio-container { background: #f4f8fc !important; color: #16324f !important; }"
        ".dark, .dark body, .dark .gradio-container { background: #f4f8fc !important; color: #16324f !important; }"
    )
    construire(opt.poids, opt.modele).launch(
        server_name="127.0.0.1",
        server_port=opt.port,
        theme=theme,
        css=css,
    )


if __name__ == "__main__":
    principal()
