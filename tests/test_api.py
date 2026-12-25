"""Petit jeu de tests de l'API NER.

Les refus d'entree n'ont pas besoin des poids. La phrase de controle charge
le V3 seulement si NER_POIDS pointe vers un dossier complet.
"""

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deploiement.api import app
from deploiement.entree import LIMITE_CARACTERES
from deploiement.journal import chemin_journal

PHRASE = "Marie Curie est née à Varsovie en 1867."


@pytest.fixture
def client(tmp_path, monkeypatch):
    journal = tmp_path / "journal_requetes.jsonl"
    monkeypatch.setenv("NER_JOURNAL", str(journal))
    poids = os.environ.get("NER_POIDS")
    if not poids:
        defaut = Path(r"E:\ner_test_kaggle\modeles\meilleur_V3")
        if defaut.exists():
            monkeypatch.setenv("NER_POIDS", str(defaut))
    return TestClient(app), journal


def lire_journal(chemin):
    if not chemin.exists():
        return []
    lignes = []
    for brut in chemin.read_text(encoding="utf-8").splitlines():
        if brut.strip():
            lignes.append(json.loads(brut))
    return lignes


def poids_prets():
    dossier = Path(os.environ.get("NER_POIDS") or r"E:\ner_test_kaggle\modeles\meilleur_V3")
    return (dossier / "model.safetensors").exists() and (dossier / "crf.pt").exists()


def test_sante(client):
    http, _journal = client
    reponse = http.get("/sante")
    assert reponse.status_code == 200
    paquet = reponse.json()
    assert paquet["ok"] is True
    assert paquet["modele"] == "v3"
    assert paquet["limite_caracteres"] == LIMITE_CARACTERES


def test_page_accueil(client):
    http, _journal = client
    reponse = http.get("/")
    assert reponse.status_code == 200
    assert "Analyser" in reponse.text
    assert "/predire" in reponse.text


def test_texte_vide(client):
    http, journal = client
    reponse = http.post("/predire", json={"texte": "   "})
    assert reponse.status_code == 400
    paquet = reponse.json()
    assert paquet["ok"] is False
    assert "vide" in paquet["message"].lower()
    lignes = lire_journal(journal)
    assert lignes
    assert lignes[-1]["vide"] is True
    assert lignes[-1]["statut"] == 400


def test_texte_trop_long(client):
    http, journal = client
    texte = "a" * (LIMITE_CARACTERES + 1)
    reponse = http.post("/predire", json={"texte": texte})
    assert reponse.status_code == 400
    paquet = reponse.json()
    assert "trop long" in paquet["message"].lower()
    lignes = lire_journal(journal)
    assert lignes[-1]["longueur"] == LIMITE_CARACTERES + 1
    assert texte not in journal.read_text(encoding="utf-8")


def test_caracteres_inattendus(client):
    http, journal = client
    secret = "SECRETPHRASE"
    reponse = http.post("/predire", json={"texte": secret + "\x00Paris"})
    assert reponse.status_code == 400
    paquet = reponse.json()
    assert "inattendus" in paquet["message"].lower()
    brut = journal.read_text(encoding="utf-8")
    assert secret not in brut
    assert "\x00" not in brut


def test_journal_sans_phrase(client):
    http, journal = client
    http.post("/predire", json={"texte": ""})
    lignes = lire_journal(journal)
    assert lignes[-1]["action"] == "predire"
    assert "texte" not in lignes[-1]
    assert chemin_journal() == journal


@pytest.mark.skipif(not poids_prets(), reason="poids V3 absents")
def test_phrase_controle(client):
    http, journal = client
    reponse = http.post("/predire", json={"texte": PHRASE})
    assert reponse.status_code == 200
    paquet = reponse.json()
    assert paquet["ok"] is True
    assert paquet["texte"] == PHRASE
    types = {(entite["texte"], entite["type"]) for entite in paquet["entites"]}
    assert ("Marie Curie", "PER") in types
    assert ("Varsovie", "LOC") in types
    assert ("1867", "TIME") in types
    for entite in paquet["entites"]:
        assert PHRASE[entite["debut"]:entite["fin"]] == entite["texte"]
    brut = journal.read_text(encoding="utf-8")
    assert PHRASE not in brut
    lignes = lire_journal(journal)
    assert lignes[-1]["statut"] == 200
    assert lignes[-1]["entites"] == len(paquet["entites"])
