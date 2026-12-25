"""Journal des requetes de la demonstration.

La phrase saisie n'est pas conservee. Chaque ligne garde seulement la date,
l'action, la longueur du texte, le nombre d'entites, la duree et le refus.
"""

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def chemin_journal():
    """Fichier du journal. NER_JOURNAL passe avant le dossier temporaire."""
    choisi = os.environ.get("NER_JOURNAL")
    if choisi:
        return Path(choisi)
    return Path(tempfile.gettempdir()) / "journal_requetes.jsonl"


def journaliser(action, longueur, n_entites, duree_ms, vide, statut=200):
    """Ecrit une ligne de journal. La phrase saisie n'est pas conservee."""
    ligne = {
        "quand": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "action": action,
        "longueur": longueur,
        "entites": n_entites,
        "duree_ms": duree_ms,
        "vide": vide,
        "statut": statut,
    }
    print("[journal]", json.dumps(ligne, ensure_ascii=False), flush=True)
    chemin = chemin_journal()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("a", encoding="utf-8") as fichier:
        fichier.write(json.dumps(ligne, ensure_ascii=False) + "\n")
    return ligne
