"""Demo Gradio : un texte entre, les entites sortent avec leur position.

Le texte est coupe en phrases, chaque phrase en mots, puis le modele predit
une etiquette BIO par mot. Les mots au-dela de 128 sous-mots recoivent O.
Les positions sont des indices de caracteres dans le texte d'origine, fin exclue.

Usage :
    python app.py --poids CHEMIN --modele v3
    python app.py --poids CHEMIN --modele v2 --port 7860
    python app.py --poids CHEMIN --modele v3 --test
"""

import argparse
import os
import re
import sys
from pathlib import Path

RACINE = Path(os.environ.get("PROJET_DIR", Path(__file__).resolve().parent))
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

MOT = re.compile(r"[\w]+(?:[-'’,.][\w]+)*['’]?|[-'’]|[^\w\s]")
SRC = None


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
        }
    src = charger(poids, modele)
    entites, alertes, lignes, rognes = [], [], [], 0
    for decalage, phrase in phrases(texte):
        mots, spans = mots_positions(phrase, decalage)
        etiquettes, n_rognes = predire_mots(src, mots)
        rognes += n_rognes
        for mot, (debut, fin), etiquette in zip(mots, spans, etiquettes):
            lignes.append((mot, etiquette, debut, fin))
        trouvees, alertes_phrase = entites_phrase(texte, mots, spans, etiquettes)
        entites.extend(trouvees)
        alertes.extend(alertes_phrase)
    return {
        "vide": False,
        "message": "",
        "entites": entites,
        "rognes": rognes,
        "alertes": alertes,
        "lignes": lignes,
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


def reponse(texte, poids, modele):
    resultat = analyser(texte, poids, modele)
    if resultat["vide"]:
        return [("", None)], [], resultat["message"]
    controler_positions(texte or "", resultat["entites"])
    note = f"{len(resultat['entites'])} entite(s)."
    if resultat["rognes"]:
        note += (
            f" Fenetre de 128 sous-mots : {resultat['rognes']} mot(s) "
            "hors fenetre, etiquetes O."
        )
    if resultat["alertes"]:
        note += " " + " ".join(resultat["alertes"])
    if not resultat["entites"]:
        note = "Aucune entite dans ce texte."
        if resultat["rognes"]:
            note += (
                f" Fenetre de 128 sous-mots : {resultat['rognes']} mot(s) "
                "hors fenetre, etiquetes O."
            )
    return surligner(texte, resultat["entites"]), tableau(resultat["entites"]), note


def construire(poids, modele):
    try:
        import gradio as gr
    except Exception as exc:
        raise SystemExit(
            f"ARRET : import gradio echoue ({type(exc).__name__} : {exc}).\n"
            "Sur ce PC, si NO_PROXY contient [::1] :\n"
            '  PowerShell : $env:NO_PROXY="localhost,127.0.0.1"; python app.py --poids CHEMIN --modele v3'
        ) from exc

    def predire(texte):
        return reponse(texte, poids, modele)

    return gr.Interface(
        fn=predire,
        inputs=gr.Textbox(lines=4, label="Texte", placeholder="Ecris un texte en francais..."),
        outputs=[
            gr.HighlightedText(show_legend=True, label="Entites detectees"),
            gr.Dataframe(
                headers=["entite", "type", "debut", "fin"],
                label="Entites et positions",
                interactive=False,
            ),
            gr.Markdown(label="Detail"),
        ],
        title="NER MultiNERD fr",
        description=(
            "Le modele lit le texte phrase par phrase. Les positions sont des indices "
            "de caracteres, fin exclue. Un mot au-dela de 128 sous-mots recoit O. "
            "Écris les noms propres avec une majuscule."
        ),
    )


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
        controler_positions(phrase, resultat["entites"])
        print("[test] phrase :", phrase)
        print("[test] source :", opt.modele, opt.poids)
        for mot, etiquette, debut, fin in resultat["lignes"]:
            print(f"  {mot}\t{etiquette}\t{debut}:{fin}")
        print("[test] entites :")
        for entite in resultat["entites"]:
            print(
                f"  {entite['texte']}\t{entite['type']}\t"
                f"{entite['debut']}:{entite['fin']}\t"
                f"extrait={phrase[entite['debut']:entite['fin']]}"
            )
        print("[test] positions : OK")
        long = "mot " * 200
        resultat_long = analyser(long, opt.poids, opt.modele)
        print("[test] texte long mots rognes :", resultat_long["rognes"])
        return

    charger(opt.poids, opt.modele)
    print(f"[demo] ouvrir http://127.0.0.1:{opt.port}")
    construire(opt.poids, opt.modele).launch(server_name="127.0.0.1", server_port=opt.port)


if __name__ == "__main__":
    principal()
