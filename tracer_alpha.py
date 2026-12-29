"""Courbe du reglage d'alpha de la baseline V1, relue dans le journal suivi.

Le journal `resultats/v1_journal.txt` contient les neuf points de la grille. Ce
script ne recalcule rien : il relit ces lignes et redessine la figure 4 du
rapport, pour que l'image livree ait une source executable dans le depot.
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

JOURNAL = Path("resultats") / "v1_journal.txt"
FIGURES = Path("figures")
IMG = Path("rapport") / "img"
LIGNE = re.compile(r"^\[reglage\] alpha=(\S+) : F1 micro ([0-9.]+) ")
TAILLE_TRAIN = re.compile(r"^\[memoire\] train\s+(\d+) phrases")


def lire(chemin):
    """Retourne (points, effectif du train) lus dans le journal."""
    points = []
    train = None
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        m = LIGNE.match(ligne)
        if m:
            points.append((float(m.group(1)), float(m.group(2))))
            continue
        m = TAILLE_TRAIN.match(ligne)
        if m and train is None:
            train = int(m.group(1))
    if len(points) != 9 or train is None:
        raise SystemExit(f"journal incomplet : {len(points)} points, train={train}")
    return points, train


def etiquette(valeur):
    """1e-07 -> 1e-7, comme sur la figure du rapport."""
    mantisse, exposant = f"{valeur:.0e}".split("e")
    return f"{mantisse}e{int(exposant)}"


def tracer(points, train):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.set_xscale("log")
    ax.plot(xs, ys, marker="o", ms=7, lw=2, color="#1F6FEB")
    ax.set_xticks(xs)
    ax.set_xticklabels([etiquette(v) for v in xs])
    ax.set_xlabel("alpha")
    ax.set_ylabel("F1 micro validation")
    ax.set_title(f"V1, réglage d’alpha sur la validation, train {train}")
    ax.grid(axis="y", color="#DCEBFA")
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    fig.tight_layout()
    return fig


def main():
    points, train = lire(JOURNAL)
    FIGURES.mkdir(exist_ok=True)
    fig = tracer(points, train)
    sortie = FIGURES / "alpha_v1.png"
    fig.savefig(sortie, dpi=150)
    plt.close(fig)
    print(f"{sortie} : {len(points)} points, alpha {etiquette(points[0][0])} -> "
          f"{etiquette(points[-1][0])}, F1 {points[0][1]:.3f} -> {points[-1][1]:.3f}")
    if IMG.is_dir():
        copie = IMG / "p9_0.png"
        copie.write_bytes(sortie.read_bytes())
        print(f"{copie} : copie identique")


if __name__ == "__main__":
    main()
