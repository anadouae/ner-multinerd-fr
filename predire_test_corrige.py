"""Prediction du test avec un modele deja choisi. N'entraine pas.

Le modele a deja ete choisi sur la validation. Ce script charge les poids
figes, lit le split test une fois, et ecrit un fichier de predictions.
Il n'ecrit jamais resultats/pred_v1.json, pred_v2.json ou pred_v3.json.
Il n'affiche aucun F1 : la note se calcule ensuite avec eval.py.

Usage :
    python predire_test_corrige.py --modele v2 --poids .../meilleur_V2 --sortie .../pred_v2_corrige.json
    python predire_test_corrige.py --modele v3 --poids .../meilleur_V3 --sortie .../pred_v3_corrige.json
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from data import COLONNE_ETIQUETTES, COLONNE_MOTS, charger
from labels import LABELS
from prepare import tokenizer_rapide
from v2_finetune import BATCH, ecrire_predictions
from v2_finetune import predire_split as predire_v2
from v3_crf import CRF, NB, ModeleCRF
from v3_crf import predire_split as predire_v3

ATTENDU = {
    "v2": {"epoque": 7, "f1": 0.9166811498487956, "crf": False},
    "v3": {"epoque": 5, "f1": 0.9186924013215094, "crf": True},
}
NOMS_INTERDITS = {"pred_v1.json", "pred_v2.json", "pred_v3.json"}


def verifier_poids(modele, poids):
    poids = Path(poids)
    attendu = ATTENDU[modele]
    if not poids.is_dir():
        raise SystemExit(f"ARRET : dossier de poids absent : {poids}")
    etat_chemin = poids / "etat.json"
    if not etat_chemin.is_file():
        raise SystemExit(f"ARRET : {etat_chemin} absent.")
    etat = json.loads(etat_chemin.read_text(encoding="utf-8"))
    if int(etat.get("epoque", -1)) != attendu["epoque"]:
        raise SystemExit(
            f"ARRET : {modele} n'est pas l'epoque retenue. "
            f"epoque lue = {etat.get('epoque')}, attendue = {attendu['epoque']}."
        )
    f1 = float(etat.get("meilleur_f1", -1))
    if abs(f1 - attendu["f1"]) > 1e-9:
        raise SystemExit(
            f"ARRET : le F1 de validation de {modele} ne correspond pas au modele retenu. "
            f"lu = {f1}, attendu = {attendu['f1']}."
        )
    if not (poids / "model.safetensors").is_file() and not (poids / "pytorch_model.bin").is_file():
        raise SystemExit(f"ARRET : poids du transformeur absents dans {poids}")
    if attendu["crf"] and not (poids / "crf.pt").is_file():
        raise SystemExit(f"ARRET : {poids / 'crf.pt'} absent. V3 ne peut pas predire sans la CRF.")
    if (not attendu["crf"]) and (poids / "crf.pt").exists():
        raise SystemExit(f"ARRET : {poids} contient crf.pt. Ce n'est pas le V2 retenu.")
    return etat


def controler_predictions(chemin):
    phrases = json.loads(Path(chemin).read_text(encoding="utf-8"))
    if len(phrases) != 17695:
        raise SystemExit(f"ARRET : {chemin} contient {len(phrases)} phrases, attendu 17695.")
    autorisees = set(LABELS)
    for p in phrases:
        if p.get("tokens") != p.get("mots"):
            raise SystemExit("ARRET : tokens et mots different.")
        if not (len(p["gold"]) == len(p["pred"]) == len(p["mots"])):
            raise SystemExit("ARRET : une phrase n'a pas une etiquette par mot.")
        if any(x not in autorisees for x in p["gold"] + p["pred"]):
            raise SystemExit("ARRET : etiquette hors des 31 labels.")
    return len(phrases)


def deja_fait(sortie):
    sortie = Path(sortie)
    if not sortie.exists():
        return False
    n = controler_predictions(sortie)
    print(f"DEJA FAIT : {sortie} existe, {n} phrases. Le test n'est pas relu.", flush=True)
    return True


def principal():
    parser = argparse.ArgumentParser(description="Predit le test avec V2 ou V3 deja choisi.")
    parser.add_argument("--modele", choices=("v2", "v3"), required=True)
    parser.add_argument("--poids", required=True)
    parser.add_argument("--sortie", required=True)
    parser.add_argument("--batch", type=int, default=BATCH)
    args = parser.parse_args()

    sortie = Path(args.sortie)
    if sortie.name in NOMS_INTERDITS:
        raise SystemExit(
            f"ARRET : {sortie.name} est un ancien fichier. "
            "Les predictions corrigees vont dans un nouveau fichier."
        )
    if deja_fait(sortie):
        return

    if not torch.cuda.is_available():
        raise SystemExit("ARRET : aucun GPU. La prediction du test se fait sur Colab T4.")

    etat = verifier_poids(args.modele, args.poids)
    print(
        f"[gel] {args.modele} retenu : epoque {etat['epoque']}, "
        f"F1 validation {etat['meilleur_f1']}",
        flush=True,
    )
    print("[test] premiere lecture du split test, apres le gel", flush=True)

    device = torch.device("cuda")
    fp16 = True
    jeu = charger()
    if len(jeu["test"]) != 17695:
        raise SystemExit(f"ARRET : test = {len(jeu['test'])} phrases, attendu 17695.")
    mots = [jeu["test"][i][COLONNE_MOTS] for i in range(len(jeu["test"]))]
    etiquettes = [jeu["test"][i][COLONNE_ETIQUETTES] for i in range(len(jeu["test"]))]

    if args.modele == "v2":
        modele = AutoModelForTokenClassification.from_pretrained(args.poids)
        tok = AutoTokenizer.from_pretrained(args.poids)
        if not tok.is_fast:
            raise SystemExit("ARRET : le tokenizer de V2 n'est pas rapide.")
        modele.to(device)
        predictions, rognes, phrases_rognes = predire_v2(
            modele, tok, mots, device, fp16, args.batch
        )
    else:
        transformeur = AutoModelForTokenClassification.from_pretrained(args.poids)
        modele = ModeleCRF(transformeur, CRF(NB))
        modele.crf.load_state_dict(
            torch.load(Path(args.poids) / "crf.pt", map_location=device, weights_only=True)
        )
        modele.to(device)
        tok = tokenizer_rapide()
        predictions, rognes, phrases_rognes = predire_v3(
            modele, tok, mots, device, fp16, args.batch
        )

    sortie.parent.mkdir(parents=True, exist_ok=True)
    nb, octets = ecrire_predictions(
        sortie, list(range(len(mots))), mots, etiquettes, predictions
    )
    controler_predictions(sortie)
    print(
        f"[test] {args.modele} : {nb} phrases predites, {rognes} mots rognes passes a O "
        f"dans {phrases_rognes} phrases, {sortie} ecrit en {octets} octets",
        flush=True,
    )
    print("[test] aucun F1 n'est affiche ici : la mesure se fait avec eval.py", flush=True)


if __name__ == "__main__":
    principal()
