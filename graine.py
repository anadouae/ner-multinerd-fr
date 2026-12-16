"""Graine unique pour tout le projet.

Un essai n'est croyable que s'il est rejouable : meme donnees, meme graine,
meme resultat. Ce module centralise les reglages pour qu'aucun script
n'oublie l'une des quatre graines (Python, NumPy, PyTorch, ouvriers du
DataLoader).

Usage dans un script :

    from graine import egrainer, ouvriers
    egrainer(args.graine)                       # au tout debut
    DataLoader(..., worker_init_fn=ouvriers)    # si des ouvriers existent
"""

import os
import random

import numpy as np
import torch

GRAINE_DEFAUT = 1


def egrainer(graine=GRAINE_DEFAUT, deterministe=False):
    """Fixe les graines Python, NumPy et PyTorch, renvoie la graine utilisee.

    deterministe=True rend cuDNN reproductible. A reserver aux essais ou l'on
    veut le bit a bit : cela ralentit l'entrainement et peut fermer fp16.
    """
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)
    os.environ["PYTHONHASHSEED"] = str(graine)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(graine)
    if deterministe:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return graine


def ouvriers(_id_ouvrier):
    """Regraine chaque ouvrier du DataLoader a partir de la graine generale.

    Sans cela, les ouvriers heritent de graines identiques : le melange des
    lots cesse d'etre different selon la graine demandee.
    """
    derive = torch.initial_seed() % 2**32
    random.seed(derive)
    np.random.seed(derive)
