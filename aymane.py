# -*- coding: utf-8 -*-
"""Outils d'Aymane : phases 5 et 6 du projet NER MultiNERD fr.

Ce fichier se pose dans le dossier du depot, a cote de eval.py.
Il ne modifie aucun script du projet et n'entraine aucun modele.
Il note V1, V2 et V3, puis analyse les erreurs.

V1 reste le fichier pred_v1_complet.json du 22/12, non reentraine.
V2 et V3 sont les modeles corriges : meilleur_V2 epoque 7, meilleur_V3 epoque 5
avec crf.pt. Leurs predictions retenues sont pred_v2_corrige.json et
pred_v3_corrige.json. Les anciens pred_v2.json et pred_v3.json ne sont pas
les fichiers a noter.

Usage (une commande par etape) :
    python aymane.py predire     charge les checkpoints corriges et ecrit les predictions, sans entrainer
    python aymane.py verifier    controle les trois fichiers a noter
    python aymane.py tableau     ecrit resultats/scores_comparatifs.csv et scores_par_type.csv
    python aymane.py figure      ecrit figures/f1_par_categorie.png
    python aymane.py erreurs     ecrit les erreurs par famille, par type, et les confusions
    python aymane.py exemples    ecrit dix exemples par famille, avec la phrase
    python aymane.py douteux     ecrit les cas d'annotation douteuse a regarder

Bibliotheques : celles de Python, plus matplotlib pour les deux commandes qui dessinent.
La commande predire a aussi besoin de PyTorch, d'un GPU, et des dossiers de poids.
"""
import csv
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

RES = Path("resultats")
FIG = Path("figures")

# V1 : essai du 22/12, non reentraine. V2 et V3 : modeles corriges du 25/12.
# V2 retenu : meilleur_V2, epoque 7. V3 retenu : meilleur_V3, epoque 5, avec crf.pt.
# nom du modele -> (fichier, taille en octets, empreinte SHA-256, lignes d'erreurs attendues)
MODELES = {
    "V1": ("pred_v1_complet.json", 13701313,
           "ee4e29ec662378d2f09d6eb0aaabdbf379e724e44754e32cb7e0e7f897e4626e", 16853),
    "V2": ("pred_v2_corrige.json", 13720031,
           "e759eed5c6db24b260a198da382c5e94aa50e91d834e95c2447fa2e8b9f4733e", 5915),
    "V3": ("pred_v3_corrige.json", 13719736,
           "60edeeff848d21a3c9092452112aeb354a8fad99768c3e316e5683b54503372b", 6006),
}
CHECKPOINTS = {
    "v2": {"dossier": "meilleur_V2", "epoque": 7, "f1": 0.9166811498487956, "crf": False,
           "sortie": "pred_v2_corrige.json", "env": "NER_POIDS_V2"},
    "v3": {"dossier": "meilleur_V3", "epoque": 5, "f1": 0.9186924013215094, "crf": True,
           "sortie": "pred_v3_corrige.json", "env": "NER_POIDS_V3"},
}
NOMS_INTERDITS = {"pred_v1.json", "pred_v2.json", "pred_v3.json"}
PHRASES = 17695
ENTITES = 28344
TYPES = ["PER", "LOC", "ORG", "TIME", "ANIM", "MEDIA", "EVE", "PLANT", "DIS", "FOOD",
         "CEL", "MYTH", "INST", "VEHI", "BIO"]
FAMILLES = ["entite manquee", "frontiere", "fausse alerte", "mauvais type"]


def dire(*a):
    print(*a, flush=True)


def arret(message):
    dire("\nARRET :", message)
    dire("Ne corrige rien dans les scripts. Relis l'etape du guide, ou previens Douae.")
    sys.exit(1)


def charger(modele):
    chemin = RES / MODELES[modele][0]
    if not chemin.exists():
        arret(f"le fichier {chemin} est absent. Mets-le dans le dossier resultats.")
    return json.loads(chemin.read_text(encoding="utf-8"))


def ecrire_csv(chemin, entetes, rangs):
    """Tableau pour Excel et pour le rapport (utf-8 avec marque, virgules)."""
    chemin.parent.mkdir(exist_ok=True)
    with chemin.open("w", newline="", encoding="utf-8-sig") as f:
        e = csv.writer(f)
        e.writerow(entetes)
        e.writerows(rangs)
    dire(f"   ecrit : {chemin}  ({len(rangs)} lignes)")


# --------------------------------------------------------------------------
# Deux regles de decoupage, a ne pas confondre.
# --------------------------------------------------------------------------
def entites_strictes(seq):
    """Regle du score (seqeval, mode strict, IOB2) : B-X suivi de I-X seulement."""
    spans, i, n = [], 0, len(seq)
    while i < n:
        if seq[i].startswith("B-"):
            t = seq[i][2:]
            j = i + 1
            while j < n and seq[j] == "I-" + t:
                j += 1
            spans.append((i, j, t))
            i = j
        else:
            i += 1
    return spans


def entites_eval(seq):
    """Regle des familles d'erreurs : la meme que la fonction entites() de eval.py."""
    spans = []
    debut = None
    type_ = None
    for i, et in enumerate(seq):
        if et.startswith("B-"):
            if debut is not None:
                spans.append((debut, i, type_))
            debut, type_ = i, et[2:]
        elif not et.startswith("I-"):
            if debut is not None:
                spans.append((debut, i, type_))
            debut, type_ = None, None
    if debut is not None:
        spans.append((debut, len(seq), type_))
    return spans


def erreurs_phrase(gold, pred):
    """Entites fautives d'une phrase : (debut, fin, attendu, predit, famille).

    Meme logique que la fonction familles() de eval.py, mais par entite.
    """
    sorties = []
    attendues, predites = entites_eval(gold), entites_eval(pred)
    for (d1, f1, t1) in attendues:
        trouvee = next(((d2, f2, t2) for (d2, f2, t2) in predites if d1 < f2 and d2 < f1), None)
        if trouvee is None:
            sorties.append((d1, f1, t1, "RIEN", "entite manquee"))
        elif trouvee[2] != t1:
            sorties.append((d1, f1, t1, trouvee[2], "mauvais type"))
        elif (trouvee[0], trouvee[1]) != (d1, f1):
            sorties.append((d1, f1, t1, t1, "frontiere"))
    for (d2, f2, t2) in predites:
        if not any(d1 < f2 and d2 < f1 for (d1, f1, _) in attendues):
            sorties.append((d2, f2, "RIEN", t2, "fausse alerte"))
    return sorties


def transitions_invalides(seq):
    """Meme definition que controler_iob2.py : un I-X sans B-X ou I-X juste avant."""
    n, precedent = 0, "O"
    for et in seq:
        if et.startswith("I-"):
            if precedent == "O" or not precedent.endswith("-" + et[2:]):
                n += 1
        precedent = et
    return n


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def mesurer(modele):
    """Precision, rappel, F1 par type, micro, macro, transitions invalides, lignes d'erreurs."""
    phrases = charger(modele)
    juste, attendu, predit = Counter(), Counter(), Counter()
    invalides = lignes = 0
    for p in phrases:
        g, q = set(entites_strictes(p["gold"])), set(entites_strictes(p["pred"]))
        for e in g:
            attendu[e[2]] += 1
        for e in q:
            predit[e[2]] += 1
        for e in g & q:
            juste[e[2]] += 1
        invalides += transitions_invalides(p["pred"])
        lignes += sum(f - d for (d, f, *_reste) in erreurs_phrase(p["gold"], p["pred"]))
    par_type = {}
    for t in TYPES:
        pr = juste[t] / predit[t] if predit[t] else 0.0
        ra = juste[t] / attendu[t] if attendu[t] else 0.0
        par_type[t] = (pr, ra, f1(pr, ra), attendu[t], predit[t])
    J, A, P = sum(juste.values()), sum(attendu.values()), sum(predit.values())
    micro_p, micro_r = J / P, J / A
    return {
        "phrases": len(phrases), "attendues": A, "predites": P, "justes": J,
        "precision": micro_p, "rappel": micro_r, "f1_micro": f1(micro_p, micro_r),
        "f1_macro": sum(v[2] for v in par_type.values()) / len(TYPES),
        "types_predits": sum(1 for v in par_type.values() if v[4] > 0),
        "invalides": invalides, "lignes": lignes, "par_type": par_type,
    }


# --------------------------------------------------------------------------
# Commande : predire
# --------------------------------------------------------------------------
def trouver_poids(nom_modele):
    """Cherche meilleur_V2 ou meilleur_V3, sans telecharger de poids."""
    info = CHECKPOINTS[nom_modele]
    candidats = []
    if os.environ.get(info["env"]):
        candidats.append(Path(os.environ[info["env"]]))
    candidats.extend([
        Path("modeles") / info["dossier"],
        Path("poids") / info["dossier"],
        Path(info["dossier"]),
    ])
    for chemin in candidats:
        if chemin.is_dir():
            return chemin
    return None


def verifier_checkpoint(nom_modele, poids):
    info = CHECKPOINTS[nom_modele]
    etat_chemin = poids / "etat.json"
    if not etat_chemin.is_file():
        arret(f"{etat_chemin} est absent. Ce dossier n'est pas {info['dossier']}.")
    etat = json.loads(etat_chemin.read_text(encoding="utf-8"))
    if int(etat.get("epoque", -1)) != info["epoque"]:
        arret(f"{nom_modele} n'est pas l'epoque retenue. "
              f"epoque lue = {etat.get('epoque')}, attendue = {info['epoque']}.")
    f1 = float(etat.get("meilleur_f1", -1))
    if abs(f1 - info["f1"]) > 1e-9:
        arret(f"le F1 de validation de {nom_modele} ne correspond pas au modele retenu. "
              f"lu = {f1}, attendu = {info['f1']}.")
    if not (poids / "model.safetensors").is_file() and not (poids / "pytorch_model.bin").is_file():
        arret(f"les poids du transformeur sont absents dans {poids}.")
    if info["crf"] and not (poids / "crf.pt").is_file():
        arret(f"{poids / 'crf.pt'} est absent. V3 epoque 5 ne predit pas sans crf.pt.")
    if (not info["crf"]) and (poids / "crf.pt").exists():
        arret(f"{poids} contient crf.pt. Ce n'est pas le V2 epoque 7.")
    return etat


def predire():
    """Charge les checkpoints corriges et ecrit les predictions. N'entraine pas."""
    dire("== Prediction V2 epoque 7 et V3 epoque 5, sans entrainement ==")
    dire("Les anciens pred_v2.json et pred_v3.json ne sont pas ecrases.")
    if not Path("predire_test_corrige.py").exists():
        arret("predire_test_corrige.py est absent. Copie-le a cote de eval.py.")
    import subprocess
    for nom_modele in ("v2", "v3"):
        info = CHECKPOINTS[nom_modele]
        sortie = RES / info["sortie"]
        if sortie.name in NOMS_INTERDITS:
            arret(f"{sortie.name} est un ancien fichier. Il ne doit pas etre reecrit.")
        if sortie.exists():
            dire(f"[OK]  {sortie} existe deja. Le test n'est pas relu.")
            continue
        poids = trouver_poids(nom_modele)
        if poids is None:
            arret(f"dossier {info['dossier']} introuvable. "
                  f"Place-le dans modeles/{info['dossier']}, ou definis {info['env']}.")
        etat = verifier_checkpoint(nom_modele, poids)
        dire(f"[gel] {nom_modele} : {poids}, epoque {etat['epoque']}, "
             f"F1 validation {etat['meilleur_f1']}")
        commande = [sys.executable, "predire_test_corrige.py",
                    "--modele", nom_modele, "--poids", str(poids), "--sortie", str(sortie)]
        code = subprocess.call(commande)
        if code != 0:
            arret(f"la prediction {nom_modele} s'est arretee, code {code}.")
    dire("\nPREDICTIONS PRETES : tu peux lancer python aymane.py verifier.")
    dire("Aucun F1 n'est affiche ici. La note se calcule ensuite avec eval.py.")


# --------------------------------------------------------------------------
# Commande : verifier
# --------------------------------------------------------------------------
def verifier():
    dire("== Controle des fichiers recus ==")
    bon = True
    for script in ("eval.py", "controler_iob2.py"):
        if Path(script).exists():
            dire(f"[OK]  {script} est la : tu es dans le bon dossier")
        else:
            dire(f"[ERREUR]  {script} est absent : ton terminal n'est pas dans le dossier du depot")
            bon = False
    for module in ("seqeval", "matplotlib"):
        if importlib.util.find_spec(module):
            dire(f"[OK]  la bibliotheque {module} est installee")
        else:
            dire(f"[ERREUR]  la bibliotheque {module} manque : pip install {module}")
            bon = False
    for modele, (nom, taille, empreinte, _) in MODELES.items():
        chemin = RES / nom
        if not chemin.exists():
            dire(f"[ERREUR]  {chemin} est absent : mets ce fichier dans le dossier resultats")
            bon = False
            continue
        octets = chemin.read_bytes()
        if len(octets) != taille or hashlib.sha256(octets).hexdigest() != empreinte:
            dire(f"[ERREUR]  {chemin} : {len(octets)} octets au lieu de {taille}, ou contenu "
                 f"different. Retelecharge-le depuis Drive.")
            bon = False
            continue
        phrases = json.loads(octets.decode("utf-8"))
        entites = sum(len(entites_strictes(p["gold"])) for p in phrases)
        if len(phrases) != PHRASES or entites != ENTITES:
            dire(f"[ERREUR]  {chemin} : {len(phrases)} phrases et {entites} entites")
            bon = False
            continue
        dire(f"[OK]  {modele} : {nom}, {taille} octets, {len(phrases)} phrases, "
             f"{entites} entites")
    if not bon:
        arret("au moins un controle a echoue (lignes [ERREUR] ci-dessus).")
    dire("\nTOUT EST BON : tu peux passer a l'etape suivante.")


# --------------------------------------------------------------------------
# Commande : tableau
# --------------------------------------------------------------------------
def tableau():
    dire("== Tableau comparatif V1 / V2 / V3 ==")
    mesures = {m: mesurer(m) for m in MODELES}
    dire(f"\n{'modele':7s}{'precision':>10s}{'rappel':>8s}{'F1 micro':>10s}{'F1 macro':>10s}"
         f"{'types':>7s}{'invalides':>11s}{'lignes':>8s}")
    for m, r in mesures.items():
        dire(f"{m:7s}{r['precision']:10.3f}{r['rappel']:8.3f}{r['f1_micro']:10.3f}"
             f"{r['f1_macro']:10.3f}{r['types_predits']:7d}{r['invalides']:11d}{r['lignes']:8d}")
    dire("(types = types predits sur 15 ; invalides = transitions invalides ; "
         "lignes = lignes d'erreurs)")
    dire(f"\n{'F1 par type':12s}" + "".join(f"{m:>8s}" for m in mesures) + f"{'entites':>9s}")
    for t in TYPES:
        dire(f"{t:12s}" + "".join(f"{r['par_type'][t][2]:8.3f}" for r in mesures.values())
             + f"{mesures['V1']['par_type'][t][3]:9d}")
    dire("")
    ecrire_csv(RES / "scores_comparatifs.csv",
               ["modele", "precision", "rappel", "f1_micro", "f1_macro", "types_predits",
                "transitions_invalides", "lignes_erreurs"] + ["f1_" + t for t in TYPES],
               [[m, f"{r['precision']:.3f}", f"{r['rappel']:.3f}", f"{r['f1_micro']:.3f}",
                 f"{r['f1_macro']:.3f}", r["types_predits"], r["invalides"], r["lignes"]]
                + [f"{r['par_type'][t][2]:.3f}" for t in TYPES] for m, r in mesures.items()])
    ecrire_csv(RES / "scores_par_type.csv",
               ["modele", "type", "precision", "rappel", "f1", "entites_a_trouver",
                "entites_predites"],
               [[m, t] + [f"{x:.3f}" for x in r["par_type"][t][:3]] + list(r["par_type"][t][3:])
                for m, r in mesures.items() for t in TYPES])
    dire("\nCompare les colonnes precision, rappel et F1 micro avec la ligne 'micro avg' que "
         "eval.py\nt'a affichee pour chaque modele : les nombres doivent etre les memes.")
    return mesures


# --------------------------------------------------------------------------
# Commande : figure
# --------------------------------------------------------------------------
def dessin():
    if not importlib.util.find_spec("matplotlib"):
        arret("la bibliotheque matplotlib manque : pip install matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def figure():
    dire("== Figure : F1 par categorie ==")
    plt = dessin()
    mesures = {m: mesurer(m) for m in MODELES}
    couleurs = {"V1": "#9AA5B1", "V2": "#4C78A8", "V3": "#E45756"}
    fig, ax = plt.subplots(figsize=(12, 5))
    largeur = 0.27
    for k, (m, r) in enumerate(mesures.items()):
        ax.bar([i + (k - 1) * largeur for i in range(len(TYPES))],
               [r["par_type"][t][2] for t in TYPES], largeur, label=m, color=couleurs[m])
    ax.set_xticks(range(len(TYPES)))
    ax.set_xticklabels(TYPES)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 (mode strict)")
    ax.set_title(f"F1 par categorie sur le test ({PHRASES} phrases, {ENTITES} entites)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "f1_par_categorie.png", dpi=150)
    plt.close(fig)
    dire(f"   ecrit : {FIG / 'f1_par_categorie.png'}")


# --------------------------------------------------------------------------
# Commande : erreurs
# --------------------------------------------------------------------------
def erreurs():
    dire("== Erreurs par famille, par type, et confusions ==")
    plt = dessin()
    croise = []
    for modele, (_nom, _taille, _empreinte, attendu) in MODELES.items():
        phrases = charger(modele)
        lignes = []
        par_type = Counter()
        confusion = Counter()
        for p in phrases:
            for (d, f, t_att, t_pre, famille) in erreurs_phrase(p["gold"], p["pred"]):
                for i in range(d, f):
                    lignes.append([p["mots"][i], t_att, t_pre, famille])
                type_ = t_pre if famille == "fausse alerte" else t_att
                par_type[(famille, type_)] += f - d
                if famille == "mauvais type":
                    confusion[(t_att, t_pre)] += f - d
        if len(lignes) != attendu:
            arret(f"{modele} : {len(lignes)} lignes d'erreurs au lieu de {attendu}.")
        total = Counter(l[3] for l in lignes)
        dire(f"\n{modele} : {len(lignes)} lignes d'erreurs")
        dire("   " + " | ".join(f"{fam} {total[fam]}" for fam in FAMILLES))
        # meme format que le fichier ecrit par eval.py
        chemin = RES / f"erreurs_{modele.lower()}.csv"
        with chemin.open("w", newline="", encoding="utf-8") as fichier:
            e = csv.writer(fichier)
            e.writerow(["mot", "attendu", "predit", "famille"])
            e.writerows(lignes)
        dire(f"   ecrit : {chemin}  ({len(lignes)} lignes)")
        for fam in FAMILLES:
            for t in TYPES:
                croise.append([modele, fam, t, par_type[(fam, t)]])
        ecrire_csv(RES / f"confusion_{modele.lower()}.csv", ["attendu \\ predit"] + TYPES,
                   [[a] + [confusion[(a, b)] for b in TYPES] for a in TYPES])
        paires = ", ".join(f"{a}->{b} {n}" for (a, b), n in confusion.most_common(5))
        dire(f"   confusions les plus frequentes : {paires}")

        fig, ax = plt.subplots(figsize=(8.5, 7.5))
        matrice = [[confusion[(a, b)] for b in TYPES] for a in TYPES]
        image = ax.imshow(matrice, cmap="Blues")
        ax.set_xticks(range(len(TYPES)))
        ax.set_xticklabels(TYPES, rotation=60, ha="right")
        ax.set_yticks(range(len(TYPES)))
        ax.set_yticklabels(TYPES)
        ax.set_xlabel("type predit par le modele")
        ax.set_ylabel("type attendu (annotation)")
        ax.set_title(f"{modele} : confusions entre types (lignes 'mauvais type')")
        maxi = max(max(r) for r in matrice) or 1
        for i, rang in enumerate(matrice):
            for j, v in enumerate(rang):
                if v:
                    ax.text(j, i, str(v), ha="center", va="center", fontsize=7,
                            color="white" if v > maxi / 2 else "black")
        fig.colorbar(image, ax=ax, shrink=0.8)
        fig.tight_layout()
        FIG.mkdir(exist_ok=True)
        fig.savefig(FIG / f"confusion_{modele.lower()}.png", dpi=150)
        plt.close(fig)
        dire(f"   ecrit : {FIG / ('confusion_' + modele.lower() + '.png')}")
    dire("")
    ecrire_csv(RES / "familles_par_type.csv", ["modele", "famille", "type", "lignes"], croise)
    dire("\nRappel : une ligne est un mot, pas une entite.")


# --------------------------------------------------------------------------
# Commande : exemples
# --------------------------------------------------------------------------
def exemples():
    dire("== Dix exemples par famille, avec la phrase ==")
    for modele in MODELES:
        phrases = charger(modele)
        cas = defaultdict(list)          # (famille, texte, attendu, predit) -> [numeros de phrase]
        for numero, p in enumerate(phrases):
            for (d, f, t_att, t_pre, famille) in erreurs_phrase(p["gold"], p["pred"]):
                cas[(famille, " ".join(p["mots"][d:f]), t_att, t_pre)].append(numero)
        rangs = []
        for fam in FAMILLES:
            tries = sorted(((k, v) for k, v in cas.items() if k[0] == fam),
                           key=lambda kv: (-len(kv[1]), kv[1][0]))
            # les plus frequents d'abord, mais deux cas au plus par couple de types,
            # sinon une famille ne montrerait que des annees
            pris, par_couple = [], Counter()
            for cle, numeros in tries:
                if par_couple[(cle[2], cle[3])] < 2:
                    par_couple[(cle[2], cle[3])] += 1
                    pris.append((cle, numeros))
                if len(pris) == 10:
                    break
            for (_, texte, t_att, t_pre), numeros in pris:
                p = phrases[numeros[0]]
                vu = " | ".join(f"{' '.join(p['mots'][d:f])} [{t}]"
                                for (d, f, t) in entites_eval(p["pred"]))
                rangs.append([modele, fam, texte, t_att, t_pre, len(numeros), numeros[0],
                              " ".join(p["mots"]), vu])
        ecrire_csv(RES / f"exemples_{modele.lower()}.csv",
                   ["modele", "famille", "entite", "attendu", "predit", "nombre_de_fois",
                    "numero_phrase", "phrase", "entites_vues_par_le_modele_dans_la_phrase"], rangs)
    dire("\nCe sont les cas les plus frequents de chaque famille (deux au plus par couple de "
         "types),\navec la premiere phrase ou ils apparaissent.")


# --------------------------------------------------------------------------
# Commande : douteux
# --------------------------------------------------------------------------
def douteux():
    dire("== Cas d'annotation douteuse a regarder (V3) ==")
    phrases = charger("V3")
    avec, sans = defaultdict(list), defaultdict(list)   # mot -> numeros de phrase
    types_du_mot = defaultdict(Counter)
    for numero, p in enumerate(phrases):
        for mot, et in zip(p["mots"], p["gold"]):
            cle = mot.lower()
            if et == "O":
                sans[cle].append(numero)
            else:
                avec[cle].append(numero)
                types_du_mot[cle][et[2:]] += 1
    fautes = Counter()
    for p in phrases:
        for (d, f, t_att, t_pre, famille) in erreurs_phrase(p["gold"], p["pred"]):
            if famille in ("entite manquee", "fausse alerte"):
                for i in range(d, f):
                    fautes[p["mots"][i].lower()] += 1
    candidats = [m for m in fautes
                 if len(avec[m]) >= 5 and len(sans[m]) >= 5 and any(c.isalpha() for c in m)
                 and len(m) > 3]
    candidats.sort(key=lambda m: -fautes[m])
    rangs = []
    for m in candidats[:15]:
        type_ = types_du_mot[m].most_common(1)[0][0]
        rangs.append([m, type_, len(avec[m]), len(sans[m]), fautes[m],
                      " ".join(phrases[avec[m][0]]["mots"]),
                      " ".join(phrases[sans[m][0]]["mots"])])
        dire(f"   {m:14s} {type_:5s} {len(avec[m]):4d} fois | sans entite "
             f"{len(sans[m]):4d} fois | erreurs de V3 {fautes[m]:4d}")
    ecrire_csv(RES / "cas_douteux_v3.csv",
               ["mot", "type_le_plus_frequent", "fois_annote_comme_entite", "fois_annote_sans_entite",
                "lignes_erreur_v3", "phrase_ou_il_est_annote", "phrase_ou_il_ne_l_est_pas"], rangs)
    dire("\nCe sont des mots que le corpus etiquette tantot comme entite, tantot non, et sur "
         "lesquels V3 se trompe.\nC'est une piste a lire, pas une preuve : a toi de choisir "
         "un ou deux cas.")


COMMANDES = {"predire": predire, "verifier": verifier, "tableau": tableau, "figure": figure,
             "erreurs": erreurs, "exemples": exemples, "douteux": douteux}

if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDES:
        dire("Usage : python aymane.py " + " | ".join(COMMANDES))
        sys.exit(2)
    COMMANDES[sys.argv[1]]()
