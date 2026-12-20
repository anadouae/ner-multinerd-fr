"""Demo Gradio : une phrase entre, les entites sortent.

Trois sources, cherchees dans cet ordre, et la demo imprime celle qu'elle a prise :
    1. modeles/v3/meilleur -> transformeur + crf.pt, la chaine sort de Viterbi (V3)
    2. modeles/v2/meilleur -> transformeur seul, l'etiquette sort du argmax (V2)
    3. hub_repo de config.yaml -> pipeline transformers, si les poids sont sur le Hub
Aucune des trois : l'application s'arrete et le dit, au lieu d'afficher un resultat
invente. La tete de V1 n'est pas chargeable ici : v1_baseline.py sauvegarde coef_ et
intercept_ mais pas le StandardScaler, donc V1 ne se rejoue qu'avec ses lots .npy.

Le nombre affiche sous chaque entite est la probabilite que la tete donne au sous-mot
tete du mot, moyennee sur les mots de l'entite. Pour V3 la decision vient de la chaine
Viterbi : ce nombre n'est pas la posterieur CRF, il dit seulement si la tete etait sure.

La coupe de la phrase en mots imite le corpus : la ponctuation compte comme un mot, le
trait d-union, l'apostrophe et la virgule decimale restent a l'interieur du mot. Mesure
du 18/12 sur les 452 138 mots de la validation : 13 953 tokens portent une apostrophe
attachee contre 3 057 apostrophes seules, 3 560 un trait d-union attache contre 1 451
seuls, et 439 ecrivent un nombre avec une virgule (« 22,7 »).
A l'affichage chaque mot recoit sa propre separateur, parce que Gradio colle les morceaux
du surlignage sans rien ajouter : « Maison - Blanche . » se relit « Maison-Blanche. ».
Les mots qui depassent la fenetre de 128 sous-mots recoivent "O" sans passer par le
modele, et la demo le dit dans le detail.

exemples.json donne huit phrases reelles du split validation avec leur annotation :
quand la phrase tapee est l'une d'elles, le detail rappelle l'etiquette du corpus a cote
de la prediction. C'est une comparaison a l'oeil, pas un score.

Usage :
    python app.py                    # depuis la racine du depot
    python app.py --modeles CHEMIN   # poids ailleurs (ex. Drive monte), dossier v2/ et v3/
    python app.py --test             # une phrase affichee dans le terminal, sans serveur
"""

import argparse
import json
import re
from pathlib import Path

import yaml

RACINE = Path(__file__).resolve().parent
CONFIG = RACINE / "config.yaml"
EXEMPLES = RACINE / "exemples.json"

# Les 15 noms viennent de la section Summary de la fiche du jeu
# https://huggingface.co/datasets/Babelscape/multinerd (relue le 18/12).
TYPE_FR = {
    "PER": "personne", "LOC": "lieu", "ORG": "organisation", "ANIM": "animal",
    "BIO": "entite biologique", "CEL": "corps celeste", "DIS": "maladie",
    "EVE": "evenement", "FOOD": "aliment", "INST": "instrument", "MEDIA": "media",
    "PLANT": "plante", "MYTH": "entite mythologique", "TIME": "temps",
    "VEHI": "vehicule",
}

MOT = re.compile(r"[\w]+(?:[-'’,.][\w]+)*['’]?|[-'’]|[^\w\s]")
# Gradio colle les morceaux du surlignage les uns a la suite des autres : c'est donc chaque
# mot qui porte sa separateur. Deux mots ne prennent pas d'espace entre eux quand la
# ponctuation s'accroche, comme dans le corpus : le groupe « Maison - Blanche . » se rend
# « Maison-Blanche. » et « C' est » se rend « C'est ». Un groupe commence apres une espace
# tapee, done deux groupes restent toujours separes.
COLLANTES = "-'’"        # le trait d'union et l'apostrophe se collent des deux cotes
OUVRANTES = "«“(["       # collees au mot qui suit
FERMANTES = "»)%!?.;:,"  # collees au mot qui precede
CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
SRC = None


def lire_exemples():
    """exemples.json -> [{phrase, or}] ; l'ancienne cle "phrases" reste lisible."""
    doc = json.loads(EXEMPLES.read_text(encoding="utf-8"))
    if "exemples" in doc:
        return doc["exemples"]
    return [{"phrase": p, "or": None} for p in doc.get("phrases", [])]


EXEMPLES_LUS = lire_exemples()


def attendu(phrase):
    """Les entites annotees dans le corpus pour cette phrase, None si elle est libre."""
    for entree in EXEMPLES_LUS:
        if entree["phrase"].strip() == phrase.strip():
            return entree.get("or")
    return None


def base_modeles(argument=None):
    return Path(argument) if argument else RACINE / "modeles"


def colle(mot, premier, suivant):
    """Vrai si `mot` se rend sans espace avant son voisin.

    `suivant` est le mot suivant du MEME groupe : une espace tapee reste une espace. Seule
    l'apostrophe finale (« jusqu' ») traverse la fin de groupe, parce qu'elle n'existe que
    pour s'accrocher a ce qui vient apres.
    """
    if suivant is None:
        return mot[-1] in "'’" and len(mot) > 1
    if mot[-1] in COLLANTES:
        return True
    if premier and mot in OUVRANTES + '"':
        return True
    return suivant[0] in FERMANTES + COLLANTES or suivant == '"'


def decouper(phrase):
    """(mots, formes) de meme longueur : `mots` est donne au modele, `formes` a l'affichage.

    Une forme porte la separateur du mot suivant, ce qui reproduit l'ecriture d'origine la
    ou la coupe du corpus a separe « Maison », « - », « Blanche », « . ».
    """
    mots, formes = [], []
    for groupe in phrase.split():
        morceaux = [m for m in MOT.findall(groupe) if m]
        for i, mot in enumerate(morceaux):
            suivant = morceaux[i + 1] if i + 1 < len(morceaux) else None
            mots.append(mot)
            formes.append(mot + ("" if colle(mot, i == 0, suivant) else " "))
    return mots, formes


def texte(item):
    """Ce que Gradio affichera pour une entite : les formes recollees, sans la trainee."""
    return "".join(item["mots"]).strip()


def surligner(items):
    """Les paires (morceau, type) attendues par HighlightedText, espace comprise."""
    return [("".join(i["mots"]), i["type"]) for i in items]


def fr(valeur):
    """0.981 -> 0,98 : dans le detail, les nombres s'ecrivent avec une virgule."""
    return f"{valeur:.2f}".replace(".", ",")


def candidates(argument=None):
    """(version, cible, dispo) dans l'ordre de preference, avec l'etat reel sur disque."""
    base = base_modeles(argument)
    v3 = base / "v3" / "meilleur"
    v2 = base / "v2" / "meilleur"
    repo = (CFG.get("hub_repo") or "").strip()
    return [
        ("v3", v3, (v3 / "config.json").exists() and (v3 / "crf.pt").exists()),
        ("v2", v2, (v2 / "config.json").exists()),
        ("hub", repo, bool(repo)),
    ]


def annoncer(argument=None):
    return [f"[source] {version} : {cible} -> {'chargeable' if dispo else 'indisponible'}"
            for version, cible, dispo in candidates(argument)]


def charger(argument=None):
    """Trouve la premiere source chargeable, lit les poids. SystemExit si aucune."""
    global SRC
    if SRC is not None:
        return SRC
    choisie = next(((v, c) for v, c, d in candidates(argument) if d), None)
    if choisie is None:
        raise SystemExit(
            "ARRET : aucun poids a charger, la demo refuse d'inventer une reponse.\n"
            "Pour un poids local : lancer l'essai V2 ou V3 dans Colab "
            "(notebooks/colab_run.ipynb), copier le dossier modele dans modeles/v2 ou "
            "modeles/v3, ou le lire sur Drive avec --modeles. Pour la voie du Hub : "
            "inscrire l'identifiant du depot dans hub_repo de config.yaml."
        )
    version, cible = choisie
    if version == "hub":
        from transformers import pipeline

        SRC = {"version": "hub", "dossier": str(cible),
               "pipeline": pipeline("token-classification", model=cible,
                                    aggregation_strategy="simple")}
        print(f"[source] hub_repo : {cible}")
        return SRC

    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cible)
    reseau = AutoModelForTokenClassification.from_pretrained(cible)
    if version == "v3":
        from v3_crf import CRF, ModeleCRF

        crf = CRF()
        crf.load_state_dict(torch.load(cible / "crf.pt", map_location="cpu"))
        reseau = ModeleCRF(reseau, crf)
        tete = reseau.transformeur
    else:
        tete = reseau
    appareil = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reseau.to(appareil).eval()
    SRC = {"version": version, "dossier": str(cible), "tok": tok, "reseau": reseau,
           "tete": tete, "appareil": appareil}
    print(f"[source] {version} depuis {cible} sur {appareil}")
    return SRC


def predire_mots(src, mots):
    """(etiquettes, scores, rognes) : une etiquette par mot, O pour les mots rognes."""
    import torch
    from labels import NOMS

    if src["version"] == "v3":
        from v3_crf import coller_crf

        lot = coller_crf([(mots, [0] * len(mots), ["O"] * len(mots))], src["tok"])
        ids = lot["input_ids"].to(src["appareil"])
        masque = lot["attention_mask"].to(src["appareil"])
        emissions = src["reseau"].emissions(ids, masque, lot["idx"].to(src["appareil"])).float()
        probs_mot = torch.softmax(emissions, dim=-1)
        chemin = src["reseau"].crf.viterbi(emissions,
                                           lot["masque_chaine"].to(src["appareil"]))[0]
    else:
        from v2_finetune import coller

        lot = coller([(mots, [0] * len(mots))], src["tok"])
        ids = lot["input_ids"].to(src["appareil"])
        masque = lot["attention_mask"].to(src["appareil"])

    positions = lot["positions"][0]
    etiquettes, scores = [], []
    with torch.no_grad():
        if src["version"] == "v3":
            n = 0
            for pos in positions:
                if pos < 0:
                    etiquettes.append("O")
                    scores.append(None)
                    continue
                k = int(chemin[n])
                etiquettes.append(NOMS[k])
                scores.append(float(probs_mot[0, n, k]))
                n += 1
        else:
            probs = torch.softmax(src["tete"](input_ids=ids,
                                             attention_mask=masque).logits, dim=-1)[0]
            for pos in positions:
                if pos < 0:
                    etiquettes.append("O")
                    scores.append(None)
                    continue
                p, k = probs[pos].max(dim=-1)
                etiquettes.append(NOMS[int(k)])
                scores.append(float(p))
    return etiquettes, scores, int(lot["rognes"][0])


def entites(mots, etiquettes, scores):
    """Fusionne les runs B-/I- en entites (IOB2). Retourne (items, alertes)."""
    items, alertes = [], []
    for mot, etiquette, score in zip(mots, etiquettes, scores):
        if etiquette == "O":
            items.append({"type": None, "mots": [mot], "scores": [None]})
            continue
        tete, type_ = etiquette.split("-", 1)
        courant = items[-1] if items else None
        if tete == "I" and courant is not None and courant["type"] == type_:
            courant["mots"].append(mot)
            courant["scores"].append(score)
            continue
        if tete == "I":
            alertes.append(f"I-{type_} sans B-{type_} devant « {mot.strip()} », "
                           "entite ouverte ici")
        items.append({"type": type_, "mots": [mot], "scores": [score]})
    return items, alertes


def moyen(scores):
    vus = [s for s in scores if s is not None]
    return sum(vus) / len(vus) if vus else None


def entete(src, nb):
    return (f"**Modele** : {src['version']} — `{src['dossier']}`\n"
            f"**{nb}**")


def detail(src, items, rognes, alertes, or_=None):
    trouvees = [i for i in items if i["type"]]
    nb_mots = sum(len(i["mots"]) for i in items)
    lignes = [entete(src, f"Mots : {nb_mots} | Entites : {len(trouvees)}")]
    for item in trouvees:
        score = moyen(item["scores"])
        nom = TYPE_FR.get(item["type"], item["type"])
        lignes.append(f"- **{item['type']}** ({nom}) « {texte(item)} »"
                      + (f" — probabilite {fr(score)}" if score is not None else ""))
    if or_:
        attendu_texte = ", ".join(f"**{g['type']}** « {g['texte']} »" for g in or_)
        lignes.append(f"- Annotation du corpus (split validation) : {attendu_texte}. "
                      "Comparer a l'oeil : ce n'est pas un score.")
    for alerte in alertes:
        lignes.append(f"- Format : {alerte}")
    if rognes:
        lignes.append(f"- Fenetre de 128 sous-mots : {rognes} mot(s) rogne(s), "
                      "etiquete O sans passer par le modele.")
    if not trouvees and not rognes:
        lignes.append("- Aucune entite dans cette phrase.")
    return "\n".join(lignes)


def predire_hub(src, phrase):
    """Voie hub_repo : la pipeline renvoie ses propres mots et des offsets caracteres."""
    sortie = sorted(src["pipeline"](phrase), key=lambda e: e["start"])
    troncons, index = [], 0
    for ent in sortie:
        troncons.append((phrase[index:ent["start"]], None))
        troncons.append((phrase[ent["start"]:ent["end"]], ent["entity_group"]))
        index = ent["end"]
    troncons.append((phrase[index:], None))
    lignes = [entete(src, f"Entites : {len(sortie)}")]
    for ent in sortie:
        nom = TYPE_FR.get(ent["entity_group"], ent["entity_group"])
        lignes.append(f"- **{ent['entity_group']}** ({nom}) « {ent['word']} » "
                      f"— probabilite {fr(ent['score'])}")
    return [t for t in troncons if t[0]], "\n".join(lignes)


def predire(phrase):
    """(surlignage, detail) pour Gradio. Jamais une reponse simulee."""
    src = charger()
    phrase = (phrase or "").strip()
    if not phrase:
        return [("Ecris une phrase en francais.", None)], "**Aucune phrase** : rien a predire."
    if src["version"] == "hub":
        return predire_hub(src, phrase)
    mots, formes = decouper(phrase)
    etiquettes, scores, rognes = predire_mots(src, mots)
    items, alertes = entites(formes, etiquettes, scores)
    return surligner(items), detail(src, items, rognes, alertes, attendu(phrase))


def construire():
    try:
        import gradio as gr
    except Exception as exc:
        raise SystemExit(
            f"ARRET : import gradio echoue ({type(exc).__name__} : {exc}).\n"
            "Sur ce PC, NO_PROXY contient [::1] et httpx 0.28 ne sait pas lire cette valeur. "
            "Lancer la demo en la remplacant :\n"
            '  Git Bash   : NO_PROXY="localhost,127.0.0.1" python app.py\n'
            '  PowerShell : $env:NO_PROXY="localhost,127.0.0.1"; python app.py'
        ) from exc

    phrases = [e["phrase"] for e in EXEMPLES_LUS]
    return gr.Interface(
        fn=predire,
        inputs=gr.Textbox(lines=2, label="Phrase",
                          placeholder="Tapez une phrase en francais..."),
        outputs=[gr.HighlightedText(show_legend=True, label="Entites detectees"),
                 gr.Markdown(label="Detail")],
        examples=[[p] for p in phrases],
        title="NER MultiNERD fr",
        description=(
            "Modele entraine sur le sous-ensemble francais de MultiNERD : 15 types "
            "d'entites, 31 etiquettes BIO, fenetre de 128 sous-mots. La source chargee "
            "(V3 avec CRF, V2, ou hub_repo) est ecrite dans le detail."
        ),
    )


def principal():
    lecture = argparse.ArgumentParser(description="Demo Gradio du modele NER francais.")
    lecture.add_argument("--modeles", default=None,
                         help="dossier contenant v2/ et v3/, par defaut ./modeles")
    lecture.add_argument("--test", action="store_true",
                         help="une phrase de exemples.json affichee, sans serveur")
    opt = lecture.parse_args()
    for ligne in annoncer(opt.modeles):
        print(ligne)
    src = charger(opt.modeles)
    if not opt.test:
        construire().launch()
        return
    phrase = EXEMPLES_LUS[0]["phrase"]
    surlignage, corps = predire(phrase)
    mots, formes = decouper(phrase)
    print(f"[test] phrase : {phrase}")
    print(f"[test] mots : {len(mots)} -> {mots[:12]}")
    print(f"[test] rendu : {''.join(formes)}")
    print(f"[test] surlignage : {surlignage[:8]}")
    print(f"[test] source : {src['version']}")
    print(f"[test] detail :\n{corps}")


if __name__ == "__main__":
    principal()
