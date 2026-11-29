"""Évaluation commune à tous les modèles.

Chaque modèle est évalué sur le même jeu de test (data/splits/test.csv) avec les
mêmes métriques. Le F1 macro est la métrique principale : le test garde la
distribution réelle des notes (beaucoup de 5 étoiles), l'accuracy seule
favoriserait un modèle qui prédit presque toujours 5.

Les résultats sont aussi donnés en 3 classes (négatif 1-2, neutre 3, positif 4-5).
"""

import json
import re
import unicodedata

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.config import FIGURES_DIR, LABELS, METRICS_DIR

POLARITY_NAMES = ["négatif", "neutre", "positif"]


def to_polarity(notes):
    """1-2 -> 0 (négatif), 3 -> 1 (neutre), 4-5 -> 2 (positif)."""
    notes = np.asarray(notes)
    return np.select([notes <= 2, notes == 3], [0, 1], default=2)


def slugify(name):
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def evaluate(name, y_true, y_pred, save=True):
    """Calcule les métriques d'un modèle, les affiche et les enregistre dans results/metrics/."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    pol_true, pol_pred = to_polarity(y_true), to_polarity(y_pred)

    f1_par_note = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    metrics = {
        "modele": name,
        "n_test": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "f1_par_note": {str(k): v for k, v in zip(LABELS, f1_par_note)},
        "accuracy_3_classes": accuracy_score(pol_true, pol_pred),
        "f1_macro_3_classes": f1_score(pol_true, pol_pred, average="macro", zero_division=0),
    }
    metrics = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
               for k, v in metrics.items()}
    metrics["f1_par_note"] = {k: round(float(v), 4) for k, v in metrics["f1_par_note"].items()}

    print(f"{name} (n = {metrics['n_test']:,})")
    print(f"  5 classes : accuracy = {metrics['accuracy']:.3f}   F1 macro = {metrics['f1_macro']:.3f}")
    print(f"  3 classes : accuracy = {metrics['accuracy_3_classes']:.3f}   "
          f"F1 macro = {metrics['f1_macro_3_classes']:.3f}")
    print("  F1 par note :", "  ".join(f"{k}: {v:.2f}" for k, v in metrics["f1_par_note"].items()))

    if save:
        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        path = METRICS_DIR / f"{slugify(name)}.json"
        path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def plot_confusion_matrix(name, y_true, y_pred, save=True):
    """Matrice de confusion normalisée par ligne : chaque ligne donne la répartition
    des prédictions pour les avis d'une note donnée."""
    cm = confusion_matrix(y_true, y_pred, labels=LABELS, normalize="true")

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=LABELS, yticklabels=LABELS, ax=ax)
    ax.set_xlabel("Note prédite")
    ax.set_ylabel("Vraie note")
    ax.set_title(f"Matrice de confusion - {name}")
    fig.tight_layout()

    if save:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES_DIR / f"confusion_{slugify(name)}.png", dpi=150)
    return fig


def load_results():
    """Rassemble les métriques de tous les modèles évalués dans un tableau."""
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(METRICS_DIR.glob("*.json"))]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).drop(columns="f1_par_note")
    return df.sort_values("f1_macro", ascending=False).reset_index(drop=True)
