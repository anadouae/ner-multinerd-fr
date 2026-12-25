"""API REST de la demonstration NER francaise.

Le modele charge est V3. Les poids viennent de NER_POIDS.
Les positions sont des indices de caracteres, fin exclue.
Le journal des requetes garde la longueur du texte, pas la phrase.

Usage :
    python deploiement/api.py
    python -m uvicorn deploiement.api:app --host 127.0.0.1 --port 8000
"""

import os
import sys
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from app import analyser  # noqa: E402
from deploiement.entree import LIMITE_CARACTERES, controler_texte  # noqa: E402
from deploiement.journal import journaliser  # noqa: E402

MODELE = os.environ.get("NER_MODELE") or "v3"

app = FastAPI(
    title="NER MultiNERD francais",
    description="Reconnaissance d'entites nommees. Le journal ne conserve pas la phrase.",
    version="v3",
)


class Demande(BaseModel):
    texte: str = Field(default="", description="Texte a annoter")


def dossier_poids():
    """Dossier des poids V3. NER_POIDS est obligatoire hors telechargement."""
    local = os.environ.get("NER_POIDS")
    if local:
        return local
    from app import DEPOT_V3, telecharger_poids

    return telecharger_poids(os.environ.get("NER_HF_DEPOT") or DEPOT_V3)


def page_html():
    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <title>NER francais</title>
  <style>
    body {{ font-family: Georgia, serif; background: #f4f8fc; color: #16324f;
           max-width: 820px; margin: 32px auto; padding: 0 16px; }}
    textarea {{ width: 100%; height: 140px; font-size: 1rem; }}
    button {{ background: #1d4f91; color: white; border: 0; padding: 8px 16px;
              font-size: 1rem; cursor: pointer; }}
    pre {{ background: white; padding: 12px; overflow: auto; }}
    .note {{ color: #3b5470; }}
  </style>
</head>
<body>
  <h1>Reconnaissance d'entites nommees en francais</h1>
  <p>Colle un texte, puis lance l'analyse. Limite : {LIMITE_CARACTERES} caracteres.</p>
  <textarea id="texte" placeholder="Marie Curie est nee a Varsovie en 1867."></textarea>
  <p><button type="button" onclick="analyser()">Analyser</button></p>
  <p class="note" id="message"></p>
  <pre id="sortie"></pre>
  <script>
    async function analyser() {{
      const texte = document.getElementById("texte").value;
      const message = document.getElementById("message");
      const sortie = document.getElementById("sortie");
      message.textContent = "Analyse en cours...";
      sortie.textContent = "";
      const reponse = await fetch("/predire", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ texte }})
      }});
      const paquet = await reponse.json();
      if (!reponse.ok) {{
        message.textContent = paquet.detail || paquet.message || "Requete refusee.";
        return;
      }}
      message.textContent = paquet.entites.length + " entite(s).";
      sortie.textContent = JSON.stringify(paquet, null, 2);
    }}
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def accueil():
    return page_html()


@app.get("/sante")
def sante():
    poids = os.environ.get("NER_POIDS") or ""
    dossier = Path(poids) if poids else None
    pret = bool(
        dossier
        and (dossier / "model.safetensors").exists()
        and (dossier / "crf.pt").exists()
    )
    return {
        "ok": True,
        "modele": MODELE,
        "poids_definis": bool(poids),
        "poids_presents": pret,
        "limite_caracteres": LIMITE_CARACTERES,
    }


@app.post("/predire")
def predire(demande: Demande):
    debut = time.perf_counter()
    texte = demande.texte if demande.texte is not None else ""
    ok, message, vide = controler_texte(texte)
    if not ok:
        duree = int((time.perf_counter() - debut) * 1000)
        journaliser("predire", len(texte), 0, duree, vide, statut=400)
        return JSONResponse(
            status_code=400,
            content={"ok": False, "message": message, "entites": []},
        )
    try:
        poids = dossier_poids()
        resultat = analyser(texte, poids, MODELE)
    except SystemExit as err:
        duree = int((time.perf_counter() - debut) * 1000)
        journaliser("predire", len(texte), 0, duree, False, statut=503)
        return JSONResponse(
            status_code=503,
            content={"ok": False, "message": str(err), "entites": []},
        )
    except Exception as err:
        duree = int((time.perf_counter() - debut) * 1000)
        journaliser("predire", len(texte), 0, duree, False, statut=500)
        return JSONResponse(
            status_code=500,
            content={"ok": False, "message": "L'analyse a echoue.", "detail": str(err), "entites": []},
        )
    duree = int((time.perf_counter() - debut) * 1000)
    journaliser(
        "predire",
        len(texte),
        len(resultat["entites"]),
        duree,
        False,
        statut=200,
    )
    return {
        "ok": True,
        "texte": texte,
        "entites": [
            {
                "texte": entite["texte"],
                "type": entite["type"],
                "debut": entite["debut"],
                "fin": entite["fin"],
            }
            for entite in resultat["entites"]
        ],
        "rognes": resultat["rognes"],
        "alertes": resultat["alertes"],
        "duree_ms": duree,
    }


if __name__ == "__main__":
    import uvicorn

    hote = os.environ.get("NER_HOTE") or "127.0.0.1"
    port = int(os.environ.get("NER_PORT") or "8000")
    uvicorn.run("deploiement.api:app", host=hote, port=port, reload=False)
