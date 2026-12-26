"""Mesure la latence reelle de l'inférence V3 sur le poste local, sans serveur.

Le script charge les poids une seule fois, chronomètre le chargement, puis
chronomètre N phrases de longueurs differentes. Il ecrit resultats/latence.txt
avec la provenance (machine, bibliotheques, dossier de poids) et ne calcule
aucun score : aucune prediction n'est comparee a une verite terrain.

Usage :
    python mesurer_latence.py --poids E:\\ner_test_kaggle\\modeles\\meilleur_V3
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import app

PHRASES = [
    ("courte", "Marie Curie est née à Varsovie en 1867."),
    ("moyenne", "Le carnaval de Dunkerque attire chaque année des milliers de "
                "spectateurs sur la Grand-Place, entre février et mars."),
    ("longue", "L'Organisation des Nations unies pour l'éducation, la science et la "
               "culture a inscrit le climat méditerranéen au patrimoine immatériel à "
               "Paris en 2013, tandis que le ministère de la Culture publiait un rapport "
               "sur les langues régionales en France, présenté par Franck Riester le "
               "3 décembre 2019 à l'Assemblée nationale."),
    ("trois phrases", "Napoléon est né à Ajaccio en 1769. Il a été couronné à Notre-Dame "
                      "de Paris le 2 décembre 1804. Le musée de l'Armée se trouve aux "
                      "Invalides."),
    ("sans entité", "Il pleut depuis trois jours et la réunion est reportée."),
]
SORTIE = Path("resultats") / "latence.txt"


def principal():
    ap = argparse.ArgumentParser(description="Chronomètre l'inférence V3 en local.")
    ap.add_argument("--poids", required=True)
    ap.add_argument("--modele", default="v3", choices=("v2", "v3"))
    ap.add_argument("--repetitions", type=int, default=3)
    args = ap.parse_args()

    import torch
    import transformers

    lignes = [
        f"# mesurer_latence.py lance le {time.strftime('%d/%m/%Y a %H:%M')}",
        f"# poids : {args.poids} (modele {args.modele})",
        f"# machine : {platform.system()} {platform.release()} "
        f"{platform.machine()}, Python {platform.python_version()}",
        f"# bibliotheques : torch {torch.__version__}, "
        f"transformers {transformers.__version__}",
        f"# appareil : {'cuda' if torch.cuda.is_available() else 'cpu'}",
        "# latences brutes, en millisecondes ; cache vide a chaque passe ; aucun score",
    ]

    t0 = time.perf_counter()
    app.charger(args.poids, args.modele)
    chargement = time.perf_counter() - t0
    lignes.append(f"chargement des poids : {chargement * 1000:.0f} ms")

    for nom, phrase in PHRASES:
        durees = []
        res = None
        for _ in range(args.repetitions):
            app.CACHE.clear()  # sans cela, la 2e passe lit le cache et ne dit rien du modele
            debut = time.perf_counter()
            res = app.analyser(phrase, args.poids, args.modele)
            durees.append((time.perf_counter() - debut) * 1000)
        entites = [(e["texte"], e["type"]) for e in res["entites"]]
        lignes.append(
            f"{nom:14s} {len(phrase):4d} caracteres  mediane {sorted(durees)[len(durees)//2]:7.1f} ms"
            f"  min {min(durees):7.1f}  max {max(durees):7.1f}"
        )
        lignes.append(f"{'':14s} entites : {json.dumps(entites, ensure_ascii=False)}")

    SORTIE.parent.mkdir(exist_ok=True)
    SORTIE.write_text("\n".join(lignes) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lignes))
    print(f"\n[latence] ecrit {SORTIE} ({SORTIE.stat().st_size} octets)")


if __name__ == "__main__":
    principal()
