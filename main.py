"""Rejoue les 7 questions du projet et écrit tableaux et figures dans results/.

    python main.py            # expérience complète (3 graines, environ une heure sur CPU)
    python main.py --rapide   # contrôle de bout en bout en une minute (sous-échantillon)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import CLASSES, charger, separer_validation
from src.train import entrainer, evaluer, matrice_confusion, predire_proba, taux_erreur

RACINE = Path(__file__).parent

# (question, architecture, taille de lot)
EXPERIENCES = [
    ("Q2", "perceptron", 32),
    ("Q3", "mlp_2x784", 32),
    ("Q3", "mlp_2x784", 64),
    ("Q3", "mlp_2x784", 128),
    ("Q4", "cnn_64_32", 32),
    ("Q5", "cnn_32_64", 32),
]
LIBELLES = {
    "perceptron": "Perceptron (sans couche cachée)",
    "mlp_2x784": "MLP 2 couches cachées",
    "cnn_64_32": "CNN 64 puis 32 filtres",
    "cnn_32_64": "CNN 32 puis 64 filtres",
}
# Configurations dont on prolonge l'apprentissage (graine 0) pour juger du nombre d'epochs.
COURBES_LONGUES = {("perceptron", 32), ("mlp_2x784", 32)}


def libelle(modele: str, batch: int) -> str:
    return f"{LIBELLES[modele]}, lots de {batch}"


def figure_exemples(x, y, chemin: Path) -> None:
    fig, axes = plt.subplots(5, 8, figsize=(12, 8.2))
    for i, ax in enumerate(axes.flat):
        ax.imshow(x[i], cmap="gray_r")
        ax.set_title(f"{y[i]} : {CLASSES[y[i]]}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Les 40 premières images d'apprentissage (cible : vêtement)", fontsize=13)
    fig.tight_layout()
    fig.savefig(chemin, dpi=120)
    plt.close(fig)


def figure_courbes(hist: pd.DataFrame, epochs: int, chemin: Path) -> None:
    longues = hist[hist["epochs_total"] > epochs]
    if longues.empty:
        return
    configs = list(longues.groupby(["modele", "batch_size"]).groups)
    fig, axes = plt.subplots(1, len(configs), figsize=(6 * len(configs), 4.5), squeeze=False)
    for ax, (modele, batch) in zip(axes[0], configs):
        h = longues[(longues["modele"] == modele) & (longues["batch_size"] == batch)]
        ax.plot(h["epoch"], 100 * h["erreur_apprentissage"], "o-", color="#2B6CB0", label="Apprentissage")
        ax.plot(h["epoch"], 100 * h["erreur_validation"], "s-", color="#C05621", label="Validation")
        ax.axvline(epochs, color="grey", ls="--", lw=1)
        ax.text(epochs + 0.2, ax.get_ylim()[1] * 0.97, f"{epochs} epochs", va="top", color="grey")
        ax.set_title(libelle(modele, batch))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Taux d'erreur (%)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


def figure_comparaison(resume: pd.DataFrame, chemin: Path) -> None:
    resume = resume.iloc[::-1]
    couleurs = {"perceptron": "#A0AEC0", "mlp_2x784": "#4299E1", "cnn_64_32": "#38A169", "cnn_32_64": "#2F855A"}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    noms = [libelle(m, b) for m, b in zip(resume["modele"], resume["batch_size"])]
    moy = 100 * resume["erreur_test_moyenne"]
    et = 100 * resume["erreur_test_ecart_type"].fillna(0)
    ax.barh(noms, moy, xerr=et, color=[couleurs[m] for m in resume["modele"]], capsize=4)
    for i, v in enumerate(moy):
        ax.text(v + et.iloc[i] + 0.15, i, f"{v:.2f} %", va="center", fontsize=10)
    ax.set_xlabel("Taux d'erreur sur les 10 000 images de test (%), moyenne et écart type")
    ax.set_title("Comparaison des réseaux (5 epochs, Adam)")
    ax.set_xlim(0, moy.max() + et.max() + 2.5)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(chemin, dpi=140)
    plt.close(fig)


def figure_confusion(m: np.ndarray, titre: str, chemin: Path) -> None:
    pct = 100 * m / m.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(10):
        for j in range(10):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=8,
                        color="white" if pct[i, j] > 55 else "black")
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(titre)
    fig.colorbar(im, ax=ax, label="% de la classe réelle")
    fig.tight_layout()
    fig.savefig(chemin, dpi=140)
    plt.close(fig)


def figure_predictions(x, y, pred, chemin: Path) -> None:
    fig, axes = plt.subplots(5, 5, figsize=(10, 11))
    for i, ax in enumerate(axes.flat):
        ax.imshow(x[i], cmap="gray_r")
        ok = pred[i] == y[i]
        ax.set_title(f"{CLASSES[pred[i]]}\n(vrai : {CLASSES[y[i]]})", fontsize=9,
                     color="#22863A" if ok else "#C53030")
        ax.axis("off")
    fig.suptitle("Prédictions du meilleur modèle sur les 25 premières images de test (rouge = erreur)")
    fig.tight_layout()
    fig.savefig(chemin, dpi=110)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--graines", type=int, default=3)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--epochs-longues", type=int, default=15)
    p.add_argument("--rapide", action="store_true", help="sous-échantillon, 1 graine, 2 epochs")
    a = p.parse_args()

    d = charger()
    x_app, y_app, x_val, y_val = separer_validation(d["x_train"], d["y_train"], part=0.1, graine=0)
    x_test, y_test = d["x_test"], d["y_test"]
    out = RACINE / "results"
    if a.rapide:
        a.graines, a.epochs, a.epochs_longues = 1, 2, 3
        x_app, y_app, x_val, y_val = x_app[:3000], y_app[:3000], x_val[:1000], y_val[:1000]
        x_test, y_test = x_test[:2000], y_test[:2000]
        out = RACINE / "results_rapide"
    out.mkdir(exist_ok=True)
    print(f"Apprentissage {len(y_app)}, validation {len(y_val)}, test {len(y_test)} images")

    figure_exemples(d["x_train"], d["y_train"], out / "q1_exemples.png")

    lignes, historiques, reseaux = [], [], {}
    for graine in range(a.graines):
        for question, modele, batch in EXPERIENCES:
            longue = graine == 0 and (modele, batch) in COURBES_LONGUES
            n_ep = a.epochs_longues if longue else a.epochs
            r = entrainer(modele, x_app, y_app, x_val, y_val, epochs=n_ep, batch_size=batch,
                          graine=graine, x_test=x_test, y_test=y_test)
            h = pd.DataFrame(r.historique).assign(modele=modele, batch_size=batch, graine=graine,
                                                  epochs_total=n_ep)
            historiques.append(h)
            a5 = h[h["epoch"] == a.epochs].iloc[0]
            lignes.append({"question": question, "modele": modele, "batch_size": batch, "graine": graine,
                           "nb_parametres": r.nb_parametres,
                           "duree_s": round(r.duree_s * a.epochs / n_ep, 1),
                           "erreur_validation": a5["erreur_validation"], "erreur_test": a5["erreur_test"],
                           "perte_test": a5["perte_test"]})
            if not longue:
                reseaux.setdefault((modele, batch), r)
            print(f"graine {graine}  {libelle(modele, batch):45s} erreur val {100 * a5['erreur_validation']:.2f} %"
                  f"  test {100 * a5['erreur_test']:.2f} %  ({r.duree_s:.0f} s)")

    exp = pd.DataFrame(lignes)
    exp.to_csv(out / "experiences.csv", index=False, float_format="%.4f")
    hist = pd.concat(historiques, ignore_index=True)
    hist.to_csv(out / "historique_epochs.csv", index=False, float_format="%.4f")

    resume = (exp.groupby(["question", "modele", "batch_size"], sort=False)
              .agg(nb_parametres=("nb_parametres", "first"), nb_graines=("graine", "count"),
                   erreur_validation_moyenne=("erreur_validation", "mean"),
                   erreur_test_moyenne=("erreur_test", "mean"),
                   erreur_test_ecart_type=("erreur_test", "std"),
                   duree_moyenne_s=("duree_s", "mean"))
              .reset_index())
    resume.to_csv(out / "resume_modeles.csv", index=False, float_format="%.4f")
    print("\n" + resume.to_string(index=False))

    # Q6 : meilleur modèle choisi sur la validation, puis vérification du taux d'erreur.
    meilleur = resume.loc[resume["erreur_validation_moyenne"].idxmin()]
    cle = (meilleur["modele"], int(meilleur["batch_size"]))
    r = reseaux[cle]
    proba = predire_proba(r.reseau, x_test, r.avec_canal)
    pred = proba.argmax(axis=1)
    _, err_evalue = evaluer(r.reseau, x_test, y_test, r.avec_canal)
    err_pred = taux_erreur(y_test, pred)
    m = matrice_confusion(y_test, pred)
    pd.DataFrame([{"modele": cle[0], "batch_size": cle[1], "graine": r.graine,
                   "erreur_evaluation": err_evalue, "erreur_recalculee_argmax": err_pred,
                   "nb_erreurs": int((pred != y_test).sum()), "nb_images": len(y_test)}]
                 ).to_csv(out / "q6_verification.csv", index=False, float_format="%.4f")
    print(f"\nMeilleur modèle (validation) : {libelle(*cle)}, graine {r.graine}")
    print(f"Q6 erreur évaluée {100 * err_evalue:.2f} %, recalculée depuis argmax {100 * err_pred:.2f} %")

    # Q7 : table de confusion et paires les plus confondues.
    pd.DataFrame(m, index=CLASSES, columns=CLASSES).to_csv(out / "q7_matrice_confusion.csv")
    par_classe = pd.DataFrame({"classe": CLASSES, "effectif": m.sum(axis=1), "bien_classees": np.diag(m),
                               "taux_erreur": 1 - np.diag(m) / m.sum(axis=1)})
    par_classe.to_csv(out / "q7_erreur_par_classe.csv", index=False, float_format="%.4f")
    paires = [(CLASSES[i], CLASSES[j], int(m[i, j])) for i in range(10) for j in range(10) if i != j]
    paires = pd.DataFrame(sorted(paires, key=lambda t: -t[2])[:10], columns=["classe_reelle", "classe_predite", "nb"])
    paires.to_csv(out / "q7_confusions_principales.csv", index=False)
    print(par_classe.sort_values("taux_erreur", ascending=False).to_string(index=False))
    print(paires.to_string(index=False))

    figure_courbes(hist[hist["graine"] == 0], a.epochs, out / "q3_courbes_apprentissage.png")
    figure_comparaison(resume, out / "comparaison_modeles.png")
    figure_confusion(m, f"Table de confusion sur le test : {libelle(*cle)}", out / "q7_matrice_confusion.png")
    figure_predictions(x_test, y_test, pred, out / "q6_predictions_test.png")


if __name__ == "__main__":
    main()
