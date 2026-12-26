"""Les quatre architectures demandées par l'énoncé, en PyTorch."""
from __future__ import annotations

from torch import nn

NB_CLASSES = 10


def perceptron() -> nn.Module:
    """Perceptron sans couche cachée : 784 entrées -> 10 sorties (softmax dans la perte)."""
    return nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, NB_CLASSES))


def perceptron_2_couches(neurones: int = 784) -> nn.Module:
    """Perceptron multicouche à deux couches cachées ReLU de 784 neurones."""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, neurones),
        nn.ReLU(),
        nn.Linear(neurones, neurones),
        nn.ReLU(),
        nn.Linear(neurones, NB_CLASSES),
    )


def cnn(filtres_1: int = 64, filtres_2: int = 32) -> nn.Module:
    """Conv 3x3 -> Conv 3x3 -> MaxPool 2x2 -> Dropout 0,25 -> Dense 128 -> Dropout 0,5 -> 10."""
    return nn.Sequential(
        nn.Conv2d(1, filtres_1, kernel_size=3),  # 28 -> 26
        nn.ReLU(),
        nn.Conv2d(filtres_1, filtres_2, kernel_size=3),  # 26 -> 24
        nn.ReLU(),
        nn.MaxPool2d(2),  # 24 -> 12
        nn.Dropout(0.25),
        nn.Flatten(),
        nn.Linear(filtres_2 * 12 * 12, 128),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(128, NB_CLASSES),
    )


ARCHITECTURES = {
    "perceptron": (perceptron, False),
    "mlp_2x784": (perceptron_2_couches, False),
    "cnn_64_32": (lambda: cnn(64, 32), True),
    "cnn_32_64": (lambda: cnn(32, 64), True),
}


def construire(nom: str) -> tuple[nn.Module, bool]:
    """Renvoie (modèle, besoin_canal) : les CNN attendent des entrées N x 1 x 28 x 28."""
    fabrique, canal = ARCHITECTURES[nom]
    return fabrique(), canal


def nb_parametres(modele: nn.Module) -> int:
    return sum(p.numel() for p in modele.parameters())
