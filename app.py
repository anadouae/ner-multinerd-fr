"""Demo Gradio : une phrase entre, les entites sortent.

La demo charge des poids deja sauvegardes, jamais un entrainement en cours.
Tant que hub_repo est vide dans config.yaml, l'application le dit au lieu
d'afficher un resultat invente.

Usage :  python app.py   puis ouvrir l'adresse affichee
"""

import json
from pathlib import Path

import gradio as gr
import yaml

CFG = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
EXEMPLES = json.loads(Path("exemples.json").read_text(encoding="utf-8"))
_pipeline = None


def charger_pipeline():
    global _pipeline
    if _pipeline is not None:
        return _pipeline
    repo = (CFG.get("hub_repo") or "").strip()
    if not repo:
        raise SystemExit(
            "config.yaml : hub_repo est vide.\n"
            "Entrainer le modele, pousser les poids sur le Hub, inscrire\n"
            "l'identifiant du depot dans hub_repo, puis relancer app.py."
        )
    from transformers import pipeline

    _pipeline = pipeline("token-classification", model=repo,
                         aggregation_strategy="simple")
    return _pipeline


def predire(phrase):
    sortie = charger_pipeline()(phrase)
    return [{"word": s["word"], "entity_group": s["entity_group"],
             "score": round(float(s["score"]), 3)} for s in sortie]


app = gr.Interface(
    fn=predire,
    inputs=gr.Textbox(lines=2, label="Phrase",
                      placeholder="Tapez une phrase en francais..."),
    outputs=gr.HighlightedText(join_words=True, label="Entites detectees"),
    examples=EXEMPLES["phrases"],
    title="NER MultiNERD fr",
    description="CamemBERT affine sur le sous-ensemble francais de MultiNERD.",
)

if __name__ == "__main__":
    app.launch()
