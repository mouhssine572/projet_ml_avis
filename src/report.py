"""Tableau et graphique de comparaison des modèles à partir de results/metrics/.

Utilisation :
    python -m src.report
"""

import matplotlib.pyplot as plt

from src.config import FIGURES_DIR, RESULTS_DIR
from src.evaluation import load_results

BLEU = "#257de0"
GRIS = "#b3b3b3"
TEXTE = "#191919"
TEXTE_SECONDAIRE = "#666666"


def markdown_table(df):
    lines = [
        "| Modèle | F1 macro (5 classes) | Accuracy (5 classes) | F1 macro (3 classes) | Accuracy (3 classes) |",
        "|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        lines.append(f"| {r['modele']} | {r['f1_macro']:.3f} | {r['accuracy']:.1%} | "
                     f"{r['f1_macro_3_classes']:.3f} | {r['accuracy_3_classes']:.1%} |")
    return "\n".join(lines).replace("%", " %")


def plot_comparison(df):
    df = df.iloc[::-1]  # meilleur modèle en haut
    colors = [GRIS if m.startswith("Baseline") else BLEU for m in df["modele"]]

    fig, ax = plt.subplots(figsize=(8, 0.55 * len(df) + 1.2))
    bars = ax.barh(df["modele"], df["f1_macro"], color=colors, height=0.6)
    ax.bar_label(bars, labels=[f"{v:.2f}" for v in df["f1_macro"]], padding=4,
                 color=TEXTE, fontsize=10)

    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 macro sur le jeu de test (5 classes)", color=TEXTE_SECONDAIRE)
    ax.set_title("Comparaison des modèles", color=TEXTE, loc="left", fontsize=13)
    ax.tick_params(colors=TEXTE_SECONDAIRE, length=0)
    ax.tick_params(axis="y", colors=TEXTE)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "comparaison_modeles.png", dpi=150)
    return fig


def main():
    df = load_results()
    n_test_txt = f"{df['n_test'].iloc[0]:,}".replace(",", " ")

    content = f"""# Résultats

Tous les modèles sont évalués sur le même jeu de test : {n_test_txt} avis jamais vus pendant
l'entraînement, avec la distribution réelle des notes (environ 60 % de 5 étoiles).
Le F1 macro est la métrique principale : il donne le même poids à chaque note, alors que
l'accuracy favorise un modèle qui prédit souvent 5.

En 3 classes : négatif (1-2), neutre (3), positif (4-5).

{markdown_table(df)}

![Comparaison des modèles](figures/comparaison_modeles.png)
"""
    (RESULTS_DIR / "resultats.md").write_text(content, encoding="utf-8")
    plot_comparison(df)
    print(content)


if __name__ == "__main__":
    main()
