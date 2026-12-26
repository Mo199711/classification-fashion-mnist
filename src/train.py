"""Apprentissage, prédiction et métriques (équivalent de fit / evaluate / predict de keras)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from src.models import construire


@dataclass
class Resultat:
    modele: str
    batch_size: int
    graine: int
    nb_parametres: int
    duree_s: float
    historique: list[dict] = field(default_factory=list)
    reseau: nn.Module | None = None
    avec_canal: bool = False


def _tenseur(x: np.ndarray, avec_canal: bool) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(x))
    return t.unsqueeze(1) if avec_canal else t


def predire_proba(reseau: nn.Module, x: np.ndarray, avec_canal: bool, taille_lot: int = 1000) -> np.ndarray:
    """Probabilités a posteriori (softmax) pour chaque image, mode évaluation (dropout coupé)."""
    reseau.eval()
    sorties = []
    with torch.no_grad():
        for i in range(0, len(x), taille_lot):
            logits = reseau(_tenseur(x[i:i + taille_lot], avec_canal))
            sorties.append(torch.softmax(logits, dim=1).numpy())
    return np.concatenate(sorties)


def evaluer(reseau: nn.Module, x: np.ndarray, y: np.ndarray, avec_canal: bool) -> tuple[float, float]:
    """Renvoie (perte d'entropie croisée moyenne, taux d'erreur)."""
    proba = predire_proba(reseau, x, avec_canal)
    perte = float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, None))))
    return perte, taux_erreur(y, proba.argmax(axis=1))


def taux_erreur(y_vrai: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_vrai) != np.asarray(y_pred)))


def matrice_confusion(y_vrai: np.ndarray, y_pred: np.ndarray, nb_classes: int = 10) -> np.ndarray:
    """Lignes = classe réelle, colonnes = classe prédite."""
    m = np.zeros((nb_classes, nb_classes), dtype=np.int64)
    np.add.at(m, (np.asarray(y_vrai), np.asarray(y_pred)), 1)
    return m


def entrainer(
    nom: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 5,
    batch_size: int = 32,
    graine: int = 0,
    lr: float = 1e-3,
    x_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
) -> Resultat:
    """Adam (lr = 0,001, comme keras) sur l'entropie croisée, historique par epoch.

    Si x_test est fourni, l'erreur test est aussi suivie epoch par epoch (pour le rapport
    uniquement : les choix de modèle se font sur la validation, jamais sur le test).
    """
    torch.manual_seed(graine)
    rng = np.random.default_rng(graine)
    reseau, avec_canal = construire(nom)
    optimiseur = torch.optim.Adam(reseau.parameters(), lr=lr)
    critere = nn.CrossEntropyLoss()
    res = Resultat(nom, batch_size, graine, sum(p.numel() for p in reseau.parameters()), 0.0,
                   reseau=reseau, avec_canal=avec_canal)
    debut = time.perf_counter()
    for epoch in range(1, epochs + 1):
        reseau.train()
        ordre = rng.permutation(len(x_train))
        for i in range(0, len(ordre), batch_size):
            idx = ordre[i:i + batch_size]
            optimiseur.zero_grad()
            perte = critere(reseau(_tenseur(x_train[idx], avec_canal)), torch.from_numpy(y_train[idx]))
            perte.backward()
            optimiseur.step()
        perte_app, err_app = evaluer(reseau, x_train, y_train, avec_canal)
        perte_val, err_val = evaluer(reseau, x_val, y_val, avec_canal)
        ligne = {"epoch": epoch, "perte_apprentissage": perte_app, "erreur_apprentissage": err_app,
                 "perte_validation": perte_val, "erreur_validation": err_val}
        if x_test is not None:
            ligne["perte_test"], ligne["erreur_test"] = evaluer(reseau, x_test, y_test, avec_canal)
        res.historique.append(ligne)
    res.duree_s = time.perf_counter() - debut
    return res
