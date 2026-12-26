"""Téléchargement et chargement du jeu Fashion-MNIST (format IDX d'origine)."""
from __future__ import annotations

import gzip
import urllib.request
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

MIROIRS = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
)
FICHIERS = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

# Correspondance cible -> vêtement, retrouvée à la question 1 en affichant les images.
CLASSES = [
    "T-shirt/haut",
    "Pantalon",
    "Pull",
    "Robe",
    "Manteau",
    "Sandale",
    "Chemise",
    "Basket",
    "Sac",
    "Bottine",
]


def telecharger(dossier: Path = DATA_DIR) -> None:
    """Télécharge les 4 fichiers gzip s'ils sont absents (environ 30 Mo au total)."""
    dossier.mkdir(parents=True, exist_ok=True)
    for nom in FICHIERS.values():
        cible = dossier / nom
        if cible.exists():
            continue
        derniere_erreur = None
        for base in MIROIRS:
            try:
                print(f"Téléchargement de {nom} ...")
                urllib.request.urlretrieve(base + nom, cible)
                break
            except Exception as exc:  # essai du miroir suivant
                derniere_erreur = exc
                cible.unlink(missing_ok=True)
        else:
            raise RuntimeError(f"Impossible de télécharger {nom}") from derniere_erreur


def lire_idx(chemin: Path) -> np.ndarray:
    """Lit un fichier IDX compressé (images N x 28 x 28 ou étiquettes N)."""
    with gzip.open(chemin, "rb") as f:
        brut = f.read()
    nb_dims = brut[3]
    dims = [int.from_bytes(brut[4 + 4 * i: 8 + 4 * i], "big") for i in range(nb_dims)]
    return np.frombuffer(brut, dtype=np.uint8, offset=4 + 4 * nb_dims).reshape(dims)


def charger(dossier: Path = DATA_DIR) -> dict[str, np.ndarray]:
    """Renvoie les images normalisées dans [0, 1] (float32) et les étiquettes (int64)."""
    telecharger(dossier)
    d = {k: lire_idx(dossier / v) for k, v in FICHIERS.items()}
    return {
        "x_train": d["train_images"].astype(np.float32) / 255.0,
        "y_train": d["train_labels"].astype(np.int64),
        "x_test": d["test_images"].astype(np.float32) / 255.0,
        "y_test": d["test_labels"].astype(np.int64),
    }


def separer_validation(x: np.ndarray, y: np.ndarray, part: float = 0.1, graine: int = 0):
    """Tirage aléatoire stratifié d'un échantillon de validation (10 % par défaut)."""
    rng = np.random.default_rng(graine)
    idx_val = []
    for c in np.unique(y):
        idx_c = np.flatnonzero(y == c)
        idx_val.append(rng.choice(idx_c, size=int(round(part * len(idx_c))), replace=False))
    idx_val = np.sort(np.concatenate(idx_val))
    masque = np.ones(len(y), dtype=bool)
    masque[idx_val] = False
    return x[masque], y[masque], x[idx_val], y[idx_val]
