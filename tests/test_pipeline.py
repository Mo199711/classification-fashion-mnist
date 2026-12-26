"""Tests rapides : ils n'utilisent que des données synthétiques (pas de téléchargement)."""
import gzip

import numpy as np
import pytest
import torch

from src.data import lire_idx, separer_validation
from src.models import construire, nb_parametres
from src.train import entrainer, evaluer, matrice_confusion, predire_proba, taux_erreur


def test_lecture_idx(tmp_path):
    images = np.arange(2 * 28 * 28, dtype=np.uint32).reshape(2, 28, 28) % 256
    entete = bytes([0, 0, 8, 3]) + b"".join(n.to_bytes(4, "big") for n in (2, 28, 28))
    chemin = tmp_path / "img.gz"
    with gzip.open(chemin, "wb") as f:
        f.write(entete + images.astype(np.uint8).tobytes())
    lu = lire_idx(chemin)
    assert lu.shape == (2, 28, 28)
    assert np.array_equal(lu, images.astype(np.uint8))


def test_separation_validation_stratifiee():
    y = np.repeat(np.arange(10), 100)
    x = np.zeros((1000, 28, 28), dtype=np.float32)
    xa, ya, xv, yv = separer_validation(x, y, part=0.1)
    assert len(yv) == 100 and len(ya) == 900
    assert np.all(np.bincount(yv) == 10)


@pytest.mark.parametrize("nom,attendu", [
    ("perceptron", 784 * 10 + 10),
    ("mlp_2x784", (784 * 784 + 784) * 2 + 784 * 10 + 10),
    ("cnn_64_32", (9 * 64 + 64) + (9 * 64 * 32 + 32) + (32 * 144 * 128 + 128) + (128 * 10 + 10)),
])
def test_nombre_de_parametres(nom, attendu):
    modele, _ = construire(nom)
    assert nb_parametres(modele) == attendu


@pytest.mark.parametrize("nom", ["perceptron", "mlp_2x784", "cnn_64_32", "cnn_32_64"])
def test_sortie_probabilites(nom):
    modele, canal = construire(nom)
    proba = predire_proba(modele, np.random.rand(7, 28, 28).astype(np.float32), canal)
    assert proba.shape == (7, 10)
    assert np.allclose(proba.sum(axis=1), 1, atol=1e-5)


def test_metriques():
    y = np.array([0, 1, 2, 2])
    p = np.array([0, 2, 2, 1])
    assert taux_erreur(y, p) == 0.5
    m = matrice_confusion(y, p, nb_classes=3)
    assert m.sum() == 4 and np.trace(m) == 2 and m[1, 2] == 1 and m[2, 1] == 1


def test_apprentissage_reduit_l_erreur_et_reproductible():
    """Deux classes séparables (moitié gauche ou moitié droite éclairée) : le perceptron doit les apprendre."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    x = rng.random((400, 28, 28)) * 0.3
    x[y == 0, :, :14] += 0.6
    x[y == 1, :, 14:] += 0.6
    x = x.astype(np.float32)
    r1 = entrainer("perceptron", x[:300], y[:300], x[300:], y[300:], epochs=3, batch_size=32, graine=1)
    r2 = entrainer("perceptron", x[:300], y[:300], x[300:], y[300:], epochs=3, batch_size=32, graine=1)
    assert r1.historique[-1]["erreur_validation"] < 0.05
    assert r1.historique == r2.historique
    _, err = evaluer(r1.reseau, x[300:], y[300:], r1.avec_canal)
    pred = predire_proba(r1.reseau, x[300:], r1.avec_canal).argmax(axis=1)
    assert err == pytest.approx(taux_erreur(y[300:], pred))
