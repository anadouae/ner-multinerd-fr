"""Modele de comparaison V1 : CamemBERT gele + regression logistique au niveau mot.

Le Transformer ne met pas a jour ses poids : il sert uniquement a produire un vecteur
de 768 nombres par mot, lu sur le PREMIER sous-mot du mot. La regle d'alignement, le
tri par longueur et le padding dynamique viennent de prepare.py, ou ils sont verifies.
Seule la tete lineaire apprend. Le F1 d'entites de V1 est le niveau que V2 et V3
devront depasser.

Repartition du travail, actee avec la fiche :
- l'extraction des vecteurs se fait sur GPU, dans Colab (notebooks/colab_run.ipynb).
  En local, `--subset 500` prouve seulement que le pipeline tient bout en bout ;
- les vecteurs sont stockes en float16, un fichier .npy par lot, dans un dossier de
  travail configurable (--workdir, sinon $PROJET_DIR, sinon cache/). Un carnet qui
  s'interrompt repart des lots deja ecrits au lieu de les recalculer ;
- le reglage de la tete se fait sur la validation. Le split test n'est pas charge pendant
  ce reglage : il est lu une seule fois, apres le gel d'alpha, pour predire et ecrire
  resultats/pred_v1.json ;
- chaque phase est chronometree dans le journal, pour que COLAB_FAILLE se lise sans devinette.

Usage :
    python v1_baseline.py --subset 500    # mise au point, n'ecrit JAMAIS pred_v1.json
    python v1_baseline.py                 # essai complet sur GPU, ecrit resultats/pred_v1.json
"""

import argparse
import json
import os
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from data import COLONNE_ETIQUETTES, COLONNE_MOTS, MAX_LEN, MODELE, charger
from graine import GRAINE_DEFAUT, egrainer
from labels import NOMS
from prepare import (aligner, collation_batch, encoder, tokenizer_rapide,
                     tri_par_longueur, verifier_effectifs)

# Pourquoi 20 000 phrases et pas tout le train : le train compte 140 880 phrases et
# 3 404 593 mots, chaque mot devant devenir un vecteur de 768 nombres. En float32 cela
# ferait 9,79 Go pour tout le train, qu'un solveur lbfgs recopierait en float64 (19,6 Go)
# avant meme son espace de travail. 20 000 phrases (14,2 % du train, 482 889 mots comptes
# le 16/12) tiennent en 0,69 Go sur disque et se relisent par morceaux : la tete voit quand
# meme pres de 480 000 etiquettes, assez pour un niveau de comparaison credible, et le mur
# GPU tombe a quelques minutes au lieu de plusieurs heures.
PHRASES_ENTRAINEMENT = 20_000

DIM = 768                    # taille de sortie de almanach/camembert-base, mesuree le 16/12
PHRASES_PAR_FICHIER = 2000   # un lot .npy = 0,07 Go : recalculable isolement apres une coupure
LOT_DEFAUT = 32              # phrases par passe du Transformer, 128 sous-mots au plus chacune
PASSES_DEFAUT = 2            # la tete parcourt les lots deux fois, l'ordre changeant a chaque passe

# La tete se regle par alpha, le coefficient de penalisation L2 de SGDClassifier : c'est
# l'inverse de C dans LogisticRegression. Neuf valeurs de 1e-7 a 1e-3, un point par demi-
# decade, donc 1e-4 (le defaut de scikit-learn) se retrouve au milieu de la grille et non a
# son sommet. La mise au point du 16/12 (500 phrases de validation, vecteurs bruts) montait
# jusqu'a 1e-4 = 0,599 sans redescendre, et `avertir_bord` avait justement ecrit l'alerte de
# bord ; avec la standardisation, le meme reglage donne 0,622 a 1e-5, a l'interieur de la
# grille. Monter jusqu'a 1e-3 sert a deux choses : laisser de la marge quand 20 000 phrases
# demandent une penalisation plus forte que 500 phrases, et ne pas confondre un vrai optimum
# avec un plafond de grille. DECISIONS.md porte les deux tableaux mesures.
#
# Valeur retenue sur la VALIDATION COMPLETE (17 610 phrases), mesuree le 18/12 dans Colab sur
# T4 : alpha = 3e-07, F1 micro validation 0,749 (P 0,778 R 0,723), F1 macro 0,451. Les neuf
# crans donnent 0,735 / 0,749 / 0,745 / 0,732 / 0,711 / 0,687 / 0,659 / 0,626 / 0,584 dans
# l'ordre de la grille : le maximum est interieur, aucune alerte de bord n'est partie. Il
# glisse d'un cran vers le bas par rapport a la mise au point du 16/12 (1e-5 sur 500 phrases),
# ce que la grille etait censee prevoir en passant a 20 000 phrases.
ALPHAS = (1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)

# "standard" = StandardScaler ajuste sur le TRAIN SEUL (partial_fit lot par lot), rejoue
# a l'identique sur la validation et sur le test. Mesure du 16/12 sur la meme mise au point :
# 0,622 avec, 0,599 sans. Le cache float16 reste brut, donc ce drapeau ne recalcule rien.
NORMALISER = "standard"

# Aucun class_weight : la tete voit les 87,52 % de O tels qu'ils sont, comme le verront V2 et
# V3. L'ancienne baseline en employait un ; ce retrait est delibere, il est consigne dans
# DECISIONS.md, et rien n'est ajoute ici sans une demande explicite.

ROGNE = "O"                       # etiquette d'un mot que la fenetre de 128 sous-mots a efface
CLASSES = list(range(len(NOMS)))  # les 31 etiquettes, meme si une classe rare ne sort jamais

JOURNAL = Path("resultats") / "v1_journal.txt"
JOURNAL_MISE_A_U_POINT = Path("resultats") / "v1_journal_mise_a_u_point.txt"
PRED = Path("resultats") / "pred_v1.json"


def dossier_travail(argument):
    """Emplacement des lots .npy : --workdir gagne, sinon $PROJET_DIR, sinon cache/."""
    racine = Path(argument) if argument else Path(os.environ.get("PROJET_DIR", "cache"))
    dossier = racine / "v1"
    dossier.mkdir(parents=True, exist_ok=True)
    return dossier


def nom_morceau(split, nb, graine, k):
    """Nom auto-descriptif : deux selections differentes ne peuvent pas partager un lot."""
    return f"v1_{split}_n{nb}_g{graine}_lot{k:04d}"


def selectionner(jeu, split, nb, graine):
    """Indices deterministes, ranges tries : le cache se retrouve au lancement suivant."""
    total = len(jeu[split])
    if nb is None or nb >= total:
        return list(range(total))
    return sorted(random.Random(graine).sample(range(total), nb))


def colonnes(jeu, split, indices):
    """Mots et etiquettes entieres des phrases selectionnees, dans l'ordre de la selection."""
    bloc = jeu[split].select(indices)
    return bloc[COLONNE_MOTS], bloc[COLONNE_ETIQUETTES]


def afficher_memoire(nom, phrases, mots, journal):
    """Chiffre le cout des vecteurs AVANT de charger le modele, pour decider en connaissance."""
    fp16 = mots * DIM * 2
    fp32 = mots * DIM * 4
    bourrure = phrases * MAX_LEN * DIM * 4
    ligne = (f"[memoire] {nom:11s} {phrases:6d} phrases / {mots:7d} mots : "
             f"{fp16 / 2**30:.2f} Go float16 sur disque, {fp32 / 2**30:.2f} Go float32 dans "
             f"la RAM de la tete | {bourrure / 2**30:.2f} Go si l'on gardait {MAX_LEN} "
             f"sous-mots par phrase au lieu des mots")
    print(ligne)
    journal.append(ligne)


def phase(nom, t0, journal):
    """Temps mesure d'une etape, inscrit au journal."""
    ligne = f"[phase] {nom} : {time.time() - t0:.1f} s"
    print(ligne, flush=True)
    journal.append(ligne)
    return time.time()


def normalisateur(morceaux, mode, journal):
    """StandardScaler ajuste sur le TRAIN SEUL, lot par lot ; None = vecteurs bruts.

    partial_fit ne retient que mean_ et var_ (768 nombres chacun) : les 482 889 vecteurs ne
    sont jamais empiles. La validation et le test rejouent exactement ce transform, ils n'y
    ajoutent rien — un scaler calibre sur la validation fuiterait l'evaluation dans l'entree.
    """
    if mode == "aucun":
        ligne = "[normalisation] aucune : la tete lit les vecteurs tels qu'ils sortent du cache"
        print(ligne)
        journal.append(ligne)
        return None
    from sklearn.preprocessing import StandardScaler

    t0 = time.time()
    scal = StandardScaler()
    for chemin, _ in morceaux:
        scal.partial_fit(np.load(chemin))
    ligne = (f"[normalisation] {mode} : mean_/var_ ajustes sur {len(morceaux)} lot(s) de train "
             f"en {time.time() - t0:.1f} s | ecart-type le plus petit {scal.scale_.min():.4f}, "
             f"le plus grand {scal.scale_.max():.4f} | validation et test rejouent ce transform")
    print(ligne, flush=True)
    journal.append(ligne)
    return scal


def cle_alpha(alpha):
    """Cle texte d'un reglage, stabile dans le JSON de reprise."""
    return f"{alpha:.3e}"


def lire_reglage(chemin):
    """Les alpha deja mesures {cle -> metriques} : un carnet interrompu ne les refait pas."""
    if not chemin.exists():
        return {}
    return {d["cle"]: d for d in json.loads(chemin.read_text(encoding="utf-8"))}


def salvager_reglage(chemin, mesure):
    """Reecrit le tableau apres CHAQUE alpha : une coupure ne coute que le reglage en cours."""
    chemin.write_text(json.dumps(sorted(mesure.values(), key=lambda d: d["alpha"]),
                                 ensure_ascii=False, indent=1),
                      encoding="utf-8", newline="\n")


def avertir_bord(alpha_retenu, journal):
    """Un optimum place au premier ou au dernier cran laisse l'optimum reel hors grille."""
    rang = ALPHAS.index(alpha_retenu)
    if rang == 0:
        texte = (f"le plus PETIT de la grille : l'optimum est sans doute sous {ALPHAS[0]:.0e}, "
                 "la penalisation ne pese pas encore assez pour trancher")
    elif rang == len(ALPHAS) - 1:
        texte = (f"le plus GRAND de la grille : l'optimum est sans doute au-dessus de "
                 f"{ALPHAS[-1]:.0e}, la tete n'a pas encore ete assez regularisee")
    else:
        return
    ligne = f"[alerte] alpha retenu {alpha_retenu:.0e} est {texte}"
    print(ligne, flush=True)
    journal.append(ligne)


@torch.no_grad()
def extraire(split, indices, mots, etiquettes, tok, modele, appareil, repertoire,
             lot, graine, journal):
    """Un .npy float16 par lot de PHRASES_PAR_FICHIER phrases ; les lots ecrits sont relus.

    Rend la liste des (chemin, meta) dans l'ordre de la selection. Un mot rogne ne recoit
    aucun vecteur : meta["rognes"] le compte, et predire() lui donnera "O" sans modele.
    """
    morceaux = []
    t0 = time.time()
    for k, d in enumerate(range(0, len(indices), PHRASES_PAR_FICHIER)):
        base = nom_morceau(split, len(indices), graine, k)
        chemin, meta_chemin = repertoire / f"{base}.npy", repertoire / f"{base}.json"
        if chemin.exists() and meta_chemin.exists():
            meta = json.loads(meta_chemin.read_text(encoding="utf-8"))
            if meta["modele"] != MODELE or meta["max_len"] != MAX_LEN or meta["dim"] != DIM:
                raise SystemExit(
                    f"cache incompatible : {chemin.name} a ete ecrit avec {meta['modele']} "
                    f"en {meta['dim']} dimensions et une fenetre de {meta['max_len']} sous-mots. "
                    f"Vide {repertoire} ou choisis un autre --workdir.")
            morceaux.append((chemin, meta))
            print(f"[cache] {chemin.name} relu sans recalcul ({meta['decalages'][-1]} vecteurs)",
                  flush=True)
            continue

        bloc_mots = mots[d:d + PHRASES_PAR_FICHIER]
        bloc_etq = etiquettes[d:d + PHRASES_PAR_FICHIER]
        enc = encoder({COLONNE_MOTS: bloc_mots}, tok)
        exemples = [aligner(bloc_mots[i], bloc_etq[i], enc, i, tok)
                    for i in range(len(bloc_mots))]
        ordre = tri_par_longueur([len(e["ids"]) for e in exemples])

        lignes = {}
        for b in range(0, len(ordre), lot):
            portee = ordre[b:b + lot]
            batch = collation_batch([exemples[i] for i in portee], tok.pad_token_id)
            entrees = {"input_ids": batch["input_ids"].to(appareil),
                       "attention_mask": batch["attention_mask"].to(appareil)}
            cache = modele(**entrees).last_hidden_state
            for n, i in enumerate(portee):
                positions = [p for p in exemples[i]["positions"] if p >= 0]
                garde = cache[n, positions].cpu().numpy().astype(np.float16)
                assert garde.shape == (len(positions), DIM), "un vecteur par mot garde"
                lignes[i] = garde

        tableaux, decalages, rogn = [], [0], []
        for i in range(len(exemples)):
            tableaux.append(lignes[i])
            decalages.append(decalages[-1] + len(lignes[i]))
            rogn.append(exemples[i]["mots_rognes"])
        np.save(chemin, np.concatenate(tableaux, axis=0))
        meta = {"split": split, "nb": len(indices), "graine": graine, "lot": k,
                "phrases": indices[d:d + PHRASES_PAR_FICHIER], "debut": d,
                "decalages": decalages, "rognes": rogn, "mots": [len(m) for m in bloc_mots],
                "modele": MODELE, "max_len": MAX_LEN, "dim": DIM, "precision": "float16",
                "calcul": time.strftime("%d/%m/%Y %H:%M")}
        meta_chemin.write_text(json.dumps(meta), encoding="utf-8")
        morceaux.append((chemin, meta))
        del tableaux, lignes
        fait = min(d + PHRASES_PAR_FICHIER, len(indices))
        vitesse = (time.time() - t0) / fait
        print(f"[extraction] {split} : {fait}/{len(indices)} phrases, {decalages[-1]} vecteurs, "
              f"{vitesse * 1000:.0f} ms/phrase, reste {(len(indices) - fait) * vitesse / 60:.1f} min",
              flush=True)

    vecteurs = sum(m["decalages"][-1] for _, m in morceaux)
    octets = vecteurs * DIM * 2
    ligne = (f"[extraction] {split} : {len(indices)} phrases, {vecteurs} vecteurs float16 "
             f"= {octets / 2**30:.2f} Go, {len(morceaux)} fichier(s) dans {repertoire}, "
             f"{time.time() - t0:.1f} s")
    print(ligne)
    journal.append(ligne)
    return morceaux


def charger_morceau(chemin, meta, etiquettes, scal):
    """(X float32, y entier) d'un lot : les mots rognes n'ont ni vecteur ni etiquette."""
    x = np.load(chemin).astype(np.float32)
    if scal is not None:
        x = scal.transform(x, copy=False)
    y = []
    for w in range(len(meta["phrases"])):
        y.extend(etiquettes[meta["debut"] + w][:meta["mots"][w] - meta["rognes"][w]])
    y = np.asarray(y, dtype=np.int64)
    assert len(y) == len(x), "un vecteur doit correspondre a une etiquette"
    return x, y


def ajuster(morceaux, etiquettes, alpha, graine, passes, scal, journal):
    """Regle une regression logistique par descente de gradient stochastique, lot par lot.

    SGDClassifier(loss="log_loss") optimise la meme fonction que LogisticRegression (log-loss
    plus penalite L2), mais lit un lot a la fois : la RAM reste a la taille d'un lot.

    Ce que sklearn fait vraiment, mesure le 16/12 avec scikit-learn 1.8.0 : partial_fit garde
    le float32 envoye (coef_.dtype = float32), il ne recopie donc pas le train en float64.
    tol=None veut dire qu'aucun arret sur convergence n'est teste : ConvergenceWarning ne peut
    pas partir d'ici, et n_iter_ vaut 1 meme apres deux tours (seul fit() l'incrementerait). Le
    compteur reel est t_, le nombre de mises a jour des poids. Les avertissements de toute
    facon sont captes et comptes, pour que la ligne du journal soit verifiee et pas supposee.
    """
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import SGDClassifier

    tete = SGDClassifier(loss="log_loss", penalty="l2", alpha=alpha,
                         random_state=graine, tol=None)
    desordre = random.Random(graine)
    lignes = 0
    pic = 0
    with warnings.catch_warnings(record=True) as captes:
        warnings.simplefilter("always")
        for num_passe in range(passes):
            ordre = list(range(len(morceaux)))
            desordre.shuffle(ordre)
            t0 = time.time()
            for k in ordre:
                x, y = charger_morceau(morceaux[k][0], morceaux[k][1], etiquettes, scal)
                tete.partial_fit(x, y, classes=CLASSES)
                lignes += len(y)
                pic = max(pic, x.nbytes)
            print(f"[tete] alpha={alpha:.0e} : passe {num_passe + 1}/{passes} en "
                  f"{time.time() - t0:.1f} s", flush=True)
    dtype = np.dtype(tete.coef_.dtype)
    rappel = sum(1 for w in captes if issubclass(w.category, ConvergenceWarning))
    lignes_unique = sum(meta["decalages"][-1] for _, meta in morceaux)
    octets = lignes_unique * DIM * dtype.itemsize
    ligne = (f"[tete] alpha={alpha:.0e} : {lignes_unique} vecteurs distincts vus {passes} fois "
             f"({lignes} echantillons), dtype reel sklearn {dtype.name} -> {octets / 2**30:.2f} Go "
             f"si le split etait empile d'un coup, {pic / 2**20:.0f} Mo par lot au pic | "
             f"n_iter_ = {tete.n_iter_} (fige a 1 avec partial_fit), t_ = {tete.t_:.0f} mises a "
             f"jour, ConvergenceWarning = {rappel}, tol = None donc {passes} passes fixes")
    print(ligne, flush=True)
    journal.append(ligne)
    return tete


def predire(morceaux, tete, scal):
    """(indice de phrase, une etiquette texte par MOT) ; les mots rognes recoivent "O"."""
    sorties = []
    for chemin, meta in morceaux:
        x = np.load(chemin).astype(np.float32)
        if scal is not None:
            x = scal.transform(x, copy=False)
        index = tete.predict(x)
        for w, indice in enumerate(meta["phrases"]):
            gardes = index[meta["decalages"][w]:meta["decalages"][w + 1]]
            prediction = [NOMS[v] for v in gardes] + [ROGNE] * meta["rognes"][w]
            assert len(prediction) == meta["mots"][w], "une etiquette par mot, rognes compris"
            sorties.append((indice, prediction))
    return sorties


def rendre_gold(morceaux, etiquettes):
    """Gold complet, non tronque : le mot rogne garde son etiquette d'origine."""
    sortie = {}
    for _, meta in morceaux:
        for w, indice in enumerate(meta["phrases"]):
            ligne = [NOMS[v] for v in etiquettes[meta["debut"] + w]]
            assert len(ligne) == meta["mots"][w], "le gold ne couvre pas tous les mots"
            sortie[indice] = ligne
    return sortie


def score_entites(gold_par_mot, pred_par_mot, indices):
    """F1 strict au niveau entite (seqeval, schema IOB2), micro et macro, plus le detail."""
    from seqeval.metrics import classification_report
    from seqeval.scheme import IOB2

    reel = [gold_par_mot[i] for i in indices]
    prediction = [pred_par_mot[i] for i in indices]
    r = classification_report(reel, prediction, output_dict=True, mode="strict",
                              scheme=IOB2, digits=4)
    reserves = {"accuracy", "macro avg", "weighted avg", "micro avg"}
    return {
        "micro_f1": r["micro avg"]["f1-score"],
        "precision": r["micro avg"]["precision"],
        "rappel": r["micro avg"]["recall"],
        "macro_f1": r["macro avg"]["f1-score"],
        "par_type": {k: v["f1-score"] for k, v in r.items() if k not in reserves},
    }


def compter_rognes(morceaux):
    """Mots sans vecteur, donc predictes O sans modele, et phrases touchees."""
    mots = sum(r for _, meta in morceaux for r in meta["rognes"])
    phrases = sum(1 for _, meta in morceaux for r in meta["rognes"] if r)
    return mots, phrases


def afficher_memoire_tete(mots, journal):
    """Le dtype reellement employe par la tete, et ce que donnerait le split entier empile."""
    from sklearn import __version__ as version_sk
    fp32 = mots * DIM * 4
    fp64 = mots * DIM * 8
    ligne = (f"[memoire] tete : {mots} vecteurs x {DIM} = {fp32 / 2**30:.2f} Go en float32 "
             f"(le dtype que scikit-learn {version_sk} conserve sur l'entree float32, verifie sur "
             f"cette machine) | "
             f"{fp64 / 2**30:.2f} Go en float64, le pire cas d'un solveur classique | ici rien "
             f"n'est empile : la tete lit un lot de {PHRASES_PAR_FICHIER} phrases a la fois")
    print(ligne)
    journal.append(ligne)


def chemin_tete(repertoire, alpha, nb_train, graine, mode):
    """Le mode de normalisation change les poids : deux tetes differentes, deux fichiers."""
    return repertoire / f"v1_tete_a{cle_alpha(alpha)}_n{nb_train}_g{graine}_{mode}.npz"


def sauvegarder_tete(chemin, tete):
    """coef_ + intercept_ + classes_ : 31 x 768 nombres, soit l'equivalent d'une page de texte."""
    np.savez_compressed(chemin, coef_=tete.coef_, intercept_=tete.intercept_,
                        classes_=np.asarray(tete.classes_), n_features_in_=tete.n_features_in_)


def charger_tete(chemin, alpha, graine):
    """Retete une tete deja reglee, pour ne pas refaire des heures de calcul apres une coupure.

    Le F1 deja journalise sert de controle : la tete rechargee doit le reproduire a l'identique,
    sinon le cache ne correspond plus aux vecteurs et il faut le dire au lieu de predire faux.
    """
    from sklearn.linear_model import SGDClassifier

    tete = SGDClassifier(loss="log_loss", penalty="l2", alpha=alpha,
                         random_state=graine, tol=None)
    charge = np.load(chemin)
    tete.coef_, tete.intercept_, tete.classes_ = (charge["coef_"], charge["intercept_"],
                                                  charge["classes_"])
    tete.n_features_in_ = int(charge["n_features_in_"])
    return tete


def ecrire_predictions(chemin, indices, mots, etiquettes, predictions):
    """Contrat d'interface : id, tokens, mots (liste identique), gold, pred, une etiquette par MOT."""
    par_index = dict(predictions)
    sorties = []
    for n, indice in enumerate(indices):
        tokens = list(mots[n])
        gold_par_mot = [NOMS[v] for v in etiquettes[n]]
        pred_par_mot = par_index[indice]
        assert len(gold_par_mot) == len(pred_par_mot) == len(tokens), "une etiquette par mot"
        sorties.append({"id": int(indice), "tokens": tokens, "mots": tokens,
                        "gold": gold_par_mot, "pred": pred_par_mot})
    chemin.parent.mkdir(exist_ok=True)
    chemin.write_text(json.dumps(sorties, ensure_ascii=False), encoding="utf-8")
    return len(sorties), chemin.stat().st_size


def journaliser(lignes, chemin, entete):
    """Range les sorties brutes dans le depot : la preuve se relit sans relancer le calcul."""
    chemin.parent.mkdir(exist_ok=True)
    horodatage = time.strftime("%d/%m/%Y a %H:%M")
    chemin.write_text("\n".join([f"# v1_baseline.py lance le {horodatage}",
                                 f"# {entete}", ""] + lignes + [""]),
                      encoding="utf-8", newline="\n")
    print(f"\n[journal] ecrit {chemin} ({chemin.stat().st_size} octets)")


def principal():
    ap = argparse.ArgumentParser(
        description="V1 : CamemBERT gele + regression logistique au niveau mot.")
    ap.add_argument("--subset", type=int, default=None,
                    help="mode mise au point : N phrases de validation + N du train, "
                         "sans lire le split test ni ecrire pred_v1.json")
    ap.add_argument("--phrases", type=int, default=PHRASES_ENTRAINEMENT,
                    help="phrases du train utilisees pour regler la tete (essai complet)")
    ap.add_argument("--workdir", type=Path, default=None,
                    help="dossier des lots .npy (sinon $PROJET_DIR/v1, sinon cache/v1)")
    ap.add_argument("--batch", type=int, default=LOT_DEFAUT,
                    help="phrases par passe du Transformer")
    ap.add_argument("--passes", type=int, default=PASSES_DEFAUT,
                    help="passages de la tete sur les lots")
    ap.add_argument("--normaliser", choices=("standard", "aucun"), default=NORMALISER,
                    help="standardiser les vecteurs avec un StandardScaler ajuste sur le "
                         f"train seul (defaut : {NORMALISER})")
    ap.add_argument("--graine", type=int, default=GRAINE_DEFAUT)
    ap.add_argument("--forcer", action="store_true",
                    help="accepte de reecrire pred_v1.json, donc de revisiter le split test")
    ap.add_argument("--accepter-cpu", action="store_true",
                    help="autorise l'essai complet sans GPU, lentement")
    args = ap.parse_args()

    graine = egrainer(args.graine)
    mise_a_u_point = args.subset is not None
    depart = time.time()
    commande = "python v1_baseline.py" + (f" --subset {args.subset}" if mise_a_u_point else "")
    journal = [f"# commande : {commande} --graine {graine} --batch {args.batch} "
               f"--passes {args.passes} --normaliser {args.normaliser}"]
    entete = (f"MISE AU POINT : {args.subset} phrases de validation, alpha choisi et evalue "
              "sur ce meme petit ensemble, split test jamais lu, pred_v1.json jamais ecrit"
              if mise_a_u_point else
              "ESSAI COMPLET : alpha regle sur la validation, split test predit une seule fois")

    tok = tokenizer_rapide()
    jeu = charger()
    verifier_effectifs(jeu)

    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    nom_appareil = torch.cuda.get_device_name(0) if appareil == "cuda" else "CPU"
    ligne = (f"[materiel] {nom_appareil} torch={torch.__version__} cuda={appareil == 'cuda'} "
             f"batch={args.batch} graine={graine}")
    print(ligne)
    journal.append(ligne)
    if appareil == "cpu" and not mise_a_u_point and not args.accepter_cpu:
        raise SystemExit(
            "ARRET : aucun GPU sur ce poste. L'extraction des vecteurs de V1 se lance dans "
            "Colab (notebooks/colab_run.ipynb), pas ici. Relance sans --subset dans le carnet, "
            "ou assume la lenteur avec --accepter-cpu."
        )

    repertoire = dossier_travail(args.workdir)
    print(f"[cache] lots .npy ranges dans {repertoire.resolve()}")

    n = args.subset if mise_a_u_point else args.phrases
    n_val = args.subset if mise_a_u_point else len(jeu["validation"])
    sel_train = selectionner(jeu, "train", n, graine)
    sel_val = selectionner(jeu, "validation", n_val, graine)
    mots_train, etq_train = colonnes(jeu, "train", sel_train)
    mots_val, etq_val = colonnes(jeu, "validation", sel_val)

    print()
    nb_mots_train = sum(len(m) for m in mots_train)
    afficher_memoire("train", len(sel_train), nb_mots_train, journal)
    afficher_memoire("validation", len(sel_val), sum(len(m) for m in mots_val), journal)
    afficher_memoire_tete(nb_mots_train, journal)
    if not mise_a_u_point:
        ligne = (f"[memoire] test : {len(jeu['test'])} phrases attendues, aucun contenu du "
                 "split test n'est lu ici — les colonnes ne seront ouvertes qu'apres le gel "
                 "d'alpha, une seule fois")
        print(ligne)
        journal.append(ligne)

    t0 = time.time()
    from transformers import AutoModel

    modele = AutoModel.from_pretrained(MODELE)
    for parametre in modele.parameters():
        parametre.requires_grad_(False)
    modele.eval().to(appareil)
    ligne = (f"[encodeur] {MODELE} gele "
             f"({sum(p.numel() for p in modele.parameters()) / 1e6:.1f} M parametres)")
    print(ligne)
    journal.append(ligne)
    t0 = phase("chargement de l'encodeur", t0, journal)

    x_train = extraire("train", sel_train, mots_train, etq_train, tok, modele, appareil,
                       repertoire, args.batch, graine, journal)
    x_val = extraire("validation", sel_val, mots_val, etq_val, tok, modele, appareil,
                     repertoire, args.batch, graine, journal)
    t0 = phase("extraction des vecteurs (train + validation)", t0, journal)

    scal = normalisateur(x_train, args.normaliser, journal)
    chemin_reglage = repertoire / (f"v1_reglage_n{len(sel_train)}_val{len(sel_val)}"
                                   f"_g{graine}_p{args.passes}_{args.normaliser}.json")
    print(f"\n-- reglage d'alpha sur {len(sel_val)} phrases de validation, "
          f"{sum(len(m) for m in mots_val)} mots, normalisation {args.normaliser} --")
    gold_val = rendre_gold(x_val, etq_val)
    mesure = lire_reglage(chemin_reglage)
    tableau = []
    for alpha in ALPHAS:
        cle = cle_alpha(alpha)
        if cle in mesure:
            s = mesure[cle]
            ligne = (f"[cache] alpha={alpha:.0e} deja mesure avant la coupure : F1 micro "
                     f"{s['micro_f1']:.3f}, aucun recalcul")
            print(ligne, flush=True)
            journal.append(ligne)
            tableau.append((alpha, s["micro_f1"], s))
            continue
        tete = ajuster(x_train, etq_train, alpha, graine, args.passes, scal, journal)
        s = score_entites(gold_val, dict(predire(x_val, tete, scal)), sel_val)
        s.update(cle=cle, alpha=alpha, normalisation=args.normaliser,
                 passes=args.passes, phrases_train=len(sel_train))
        ligne = (f"[reglage] alpha={alpha:.0e} : F1 micro {s['micro_f1']:.3f} "
                 f"(P {s['precision']:.3f} R {s['rappel']:.3f}) F1 macro {s['macro_f1']:.3f}")
        print(ligne, flush=True)
        journal.append(ligne)
        mesure[cle] = s
        salvager_reglage(chemin_reglage, mesure)
        sauvegarder_tete(chemin_tete(repertoire, alpha, len(sel_train), graine,
                                     args.normaliser), tete)
        tableau.append((alpha, s["micro_f1"], s))

    alpha_retenu, f1_val, detail = max(tableau, key=lambda t: t[1])
    t0 = phase("reglage d'alpha sur validation", t0, journal)

    fichier_tete = chemin_tete(repertoire, alpha_retenu, len(sel_train), graine,
                               args.normaliser)
    if fichier_tete.exists():
        tete = charger_tete(fichier_tete, alpha_retenu, graine)
        controle = score_entites(gold_val, dict(predire(x_val, tete, scal)), sel_val)
        ligne = (f"[controle] tete retenue rechargee depuis {fichier_tete.name} : F1 micro "
                 f"validation {controle['micro_f1']:.4f} pour {detail['micro_f1']:.4f} au "
                 "premier reglage")
        print(ligne, flush=True)
        journal.append(ligne)
        if abs(controle["micro_f1"] - detail["micro_f1"]) > 1e-4:
            raise SystemExit(
                f"ARRET : la tete rechargee ne reproduit pas son F1 journalise "
                f"({controle['micro_f1']:.4f} contre {detail['micro_f1']:.4f}). Le cache de "
                f"{repertoire} ne correspond plus aux vecteurs : vide-le ou change de "
                "--workdir avant de reprendre.")
        t0 = phase("reprise de la tete retenue", t0, journal)
    else:
        tete = ajuster(x_train, etq_train, alpha_retenu, graine, args.passes, scal, journal)
        sauvegarder_tete(fichier_tete, tete)
        t0 = phase("reglage de la tete retenue", t0, journal)

    ligne = (f"[reglage] alpha retenu = {alpha_retenu:.0e}, F1 micro validation {f1_val:.3f} "
             f"sur {len(sel_val)} phrases, normalisation {args.normaliser}")
    print(ligne)
    journal.append(ligne)
    avertir_bord(alpha_retenu, journal)
    rogn_val, phrases_val = compter_rognes(x_val)
    ligne = (f"[validation] {rogn_val} mots rognes dans {phrases_val} phrases ont recu O sans "
             "passer par le modele | detail par type : "
             + " | ".join(f"{k} {v:.3f}" for k, v in sorted(detail["par_type"].items(),
                                                            key=lambda t: -t[1])))
    print(ligne)
    journal.append(ligne)

    ligne = (f"[gel] alpha fige a {alpha_retenu:.0e} sur la validation seule : a cette ligne le "
             "split test n'a jamais ete charge, et le scaler a ete ajuste sur le train seul")
    print(ligne)
    journal.append(ligne)

    if mise_a_u_point:
        phase("total de la mise au point", depart, journal)
        print(f"\n[garde] mode mise au point : {PRED} n'est ni ecrit ni modifie, le split "
              "test n'est pas charge")
        journal.append(f"[garde] {PRED} : NON ECRIT (mode mise au point) | split test : NON LU")
        journal.append("[avertissement] le F1 micro ci-dessus se lit sur le meme petit ensemble "
                       "qui a servi a choisir alpha : c'est une mise au point du pipeline, pas le "
                       "score V1 du projet, qui se regle sur les 17 610 phrases de validation")
        print("[avertissement] chiffres de mise au point : alpha choisi et evalue sur le meme "
              "ensemble reduit, aucun score V1 officiel")
        journaliser(journal, JOURNAL_MISE_A_U_POINT, entete)
        print(f"\n[v1] termine en {time.time() - depart:.1f} s : pipeline verifie de bout en "
              f"bout sur {len(sel_val)} phrases, aucun fichier de prediction ecrit.")
        return

    if PRED.exists() and not args.forcer:
        raise SystemExit(
            f"ARRET : {PRED} existe deja. Le contrat laisse le split test une seule fois ; "
            "relancer l'essai complet le relirait. Renomme l'ancien fichier, ou passe --forcer "
            "si tu assumes de le reecrire."
        )

    t0 = time.time()
    sel_test = list(range(len(jeu["test"])))
    mots_test, etq_test = colonnes(jeu, "test", sel_test)
    afficher_memoire("test", len(sel_test), sum(len(m) for m in mots_test), journal)
    ligne = ("[test] premiere et unique lecture des colonnes du split test, apres le gel "
             "d'alpha")
    print(ligne)
    journal.append(ligne)

    x_test = extraire("test", sel_test, mots_test, etq_test, tok, modele, appareil,
                      repertoire, args.batch, graine, journal)
    t0 = phase("extraction des vecteurs de test", t0, journal)
    predictions = predire(x_test, tete, scal)
    nb, octets = ecrire_predictions(PRED, sel_test, mots_test, etq_test, predictions)
    rogn_test, phrases_test = compter_rognes(x_test)
    ligne = (f"[test] utilise UNE fois : {nb} phrases predites, {rogn_test} mots rognes passes "
             f"a O dans {phrases_test} phrases, {PRED} ecrit en {octets} octets")
    print(ligne)
    journal.append(ligne)
    journal.append("[test] aucun F1 n'est affiche ici : la mesure du split test se fait avec "
                   "`python eval.py resultats/pred_v1.json`, dans le lot d'Aymane")
    phase("prediction et ecriture du test", t0, journal)
    phase("total de l'essai", depart, journal)
    journaliser(journal, JOURNAL, entete)
    print(f"\n[v1] termine en {time.time() - depart:.1f} s : alpha {alpha_retenu:.0e} retenu sur "
          f"validation, split test predit une fois, {PRED} ecrit.")


if __name__ == "__main__":
    principal()
