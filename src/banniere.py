"""Bannière du projet (en-tête du README et aperçu du lien sur GitHub / LinkedIn).

Utilisation :
    python -m src.banniere

Format 1280 x 640 px, celui de l'aperçu social de GitHub (Settings > Social preview).
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src.config import FIGURES_DIR
from src.evaluation import load_results

BLEU = "#257de0"
BLEU_CLAIR = "#dbe8f8"
GRIS = "#b3b3b3"
FOND = "#f7f7f5"
TEXTE = "#191919"
TEXTE_SECONDAIRE = "#5f5f5f"
JAUNE = "#f2b01e"

# Exemples réels : notes prédites par le modèle RoBERTa (voir README)
EXEMPLES = [
    ("« Waste of money, the plot is predictable… »", 1),
    ("« Not bad, but the second half drags… »", 3),
    ("« A wonderful story, I highly recommend it… »", 5),
]

MODELES = ["RoBERTa fine-tuné", "BERT fine-tuné", "TF-IDF optimisé + LinearSVC", "MiniLM + régression logistique",
           "Baseline - classe majoritaire"]
NOMS_COURTS = {"RoBERTa fine-tuné": "RoBERTa", "BERT fine-tuné": "BERT", "TF-IDF optimisé + LinearSVC": "TF-IDF + SVM",
               "MiniLM + régression logistique": "MiniLM", "Baseline - classe majoritaire": "Baseline"}


def carte(fig, x, y, w, h):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.015",
                                      transform=fig.transFigure, facecolor="white",
                                      edgecolor="#e3e3e0", linewidth=1, zorder=0))


def main():
    resultats = load_results().set_index("modele")["f1_macro"]

    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=FOND)

    # Titre
    fig.text(0.06, 0.84, "Prédire la note d'un avis de livre", fontsize=34, weight="bold",
             color=TEXTE)
    fig.text(0.06, 0.765, "à partir de son texte, de 1 à 5 étoiles  ·  NLP  ·  TF-IDF, MiniLM, BERT, RoBERTa",
             fontsize=17, color=TEXTE_SECONDAIRE)

    # Exemples de prédictions
    carte(fig, 0.06, 0.26, 0.47, 0.42)
    fig.text(0.085, 0.615, "Prédictions du modèle RoBERTa", fontsize=14, weight="bold", color=TEXTE)
    for i, (avis, note) in enumerate(EXEMPLES):
        y = 0.54 - i * 0.105
        fig.text(0.085, y, avis, fontsize=13, color=TEXTE, style="italic", va="center")
        for k in range(5):
            fig.text(0.085 + k * 0.018, y - 0.048, "★", fontsize=17, va="center",
                     color=JAUNE if k < note else "#dcdcdc")

    # Comparaison des modèles
    carte(fig, 0.56, 0.26, 0.38, 0.42)
    fig.text(0.585, 0.615, "F1 macro sur 20 635 avis de test", fontsize=14, weight="bold",
             color=TEXTE)
    ax = fig.add_axes([0.68, 0.29, 0.23, 0.29], zorder=1)
    valeurs = [resultats[m] for m in MODELES][::-1]
    noms = [NOMS_COURTS[m] for m in MODELES][::-1]
    couleurs = [GRIS if n == "Baseline" else BLEU for n in noms]
    barres = ax.barh(noms, valeurs, color=couleurs, height=0.6)
    ax.bar_label(barres, labels=[f"{v:.2f}".replace(".", ",") for v in valeurs], padding=4,
                 fontsize=12, color=TEXTE)
    ax.set_xlim(0, 0.75)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, labelsize=12, colors=TEXTE)
    ax.set_facecolor("white")
    for side in ax.spines.values():
        side.set_visible(False)

    # Chiffres clés
    chiffres = [("0,62", "F1 macro en 5 classes"), ("90,0 %", "d'accuracy en 3 classes"),
                ("3 M", "d'avis Amazon")]
    for i, (valeur, legende) in enumerate(chiffres):
        x = 0.06 + i * 0.30
        fig.text(x, 0.15, valeur, fontsize=30, weight="bold", color=BLEU, va="center")
        fig.text(x, 0.075, legende, fontsize=14, color=TEXTE_SECONDAIRE, va="center")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    chemin = FIGURES_DIR / "banniere.png"
    fig.savefig(chemin, dpi=100, facecolor=FOND)
    plt.close(fig)
    print(f"Bannière enregistrée : {chemin}")


if __name__ == "__main__":
    main()
