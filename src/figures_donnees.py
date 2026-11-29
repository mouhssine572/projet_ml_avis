"""Graphiques sur les données pour le README : distribution des notes et nuages de mots.

Utilisation :
    python -m src.figures_donnees

- distribution des notes : sur validation + test, qui gardent la distribution réelle
- nuages de mots : avis négatifs (1-2) et positifs (4-5) du train. Un nuage de
  fréquences brutes montre surtout les mêmes mots des deux côtés ("book", "not",
  "but"...). On affiche plutôt les mots caractéristiques de chaque classe : la
  taille dépend de combien le mot est plus fréquent dans cette classe que dans l'autre.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from wordcloud import WordCloud

from src.config import FIGURES_DIR, LABELS, SEED
from src.data import build_input, load_split
from src.preprocessing import clean_text_negations

BLEU = "#257de0"
TEXTE = "#191919"
TEXTE_SECONDAIRE = "#666666"

# "quot" vient des guillemets HTML (&quot;) restés dans certains avis
STOP_WORDS_NUAGE = list(ENGLISH_STOP_WORDS | {"quot", "amp", "br"})


def plot_distribution(notes):
    parts = notes.value_counts(normalize=True).reindex(LABELS)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.bar([f"{n} ★" for n in LABELS], parts, color=BLEU, width=0.6)
    ax.bar_label(bars, labels=[f"{p:.0%}" for p in parts], padding=3, color=TEXTE)
    ax.set_ylim(0, parts.max() * 1.15)
    ax.set_yticks([])
    ax.set_title(f"Distribution des notes ({len(notes):,} avis)".replace(",", " "),
                 color=TEXTE, loc="left", fontsize=13)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXTE_SECONDAIRE)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "distribution_notes.png", dpi=150)
    plt.close(fig)


def mots_caracteristiques(textes_a, textes_b, n_mots=100, min_count=30):
    """Poids des mots plus fréquents dans textes_a que dans textes_b.
    poids = fréquence dans a x log(fréquence relative a / b), lissée de +1."""
    vect = CountVectorizer(preprocessor=clean_text_negations, stop_words=STOP_WORDS_NUAGE,
                           token_pattern=r"(?u)\b[a-z]{3,}\b", min_df=5)
    X = vect.fit_transform(pd.concat([textes_a, textes_b]))
    na = len(textes_a)
    count_a = np.asarray(X[:na].sum(axis=0)).ravel()
    count_b = np.asarray(X[na:].sum(axis=0)).ravel()
    freq_a = (count_a + 1) / (count_a.sum() + 1)
    freq_b = (count_b + 1) / (count_b.sum() + 1)
    poids = count_a * np.log(freq_a / freq_b)
    poids[(poids <= 0) | (count_a < min_count)] = 0
    top = np.argsort(poids)[::-1][:n_mots]
    mots = vect.get_feature_names_out()
    return {mots[i]: float(poids[i]) for i in top if poids[i] > 0}


def plot_wordcloud(poids, nom_fichier, colormap):
    nuage = WordCloud(width=900, height=450, background_color="white",
                      colormap=colormap, random_state=SEED,
                      relative_scaling=0.5).generate_from_frequencies(poids)
    # couleurs prises dans la moitié foncée de la palette pour rester lisibles
    cmap = plt.get_cmap(colormap)
    rng = np.random.default_rng(SEED)

    def couleur(*args, **kwargs):
        r, g, b, _ = cmap(rng.uniform(0.55, 0.95))
        return f"rgb({int(r * 255)}, {int(g * 255)}, {int(b * 255)})"

    nuage.recolor(color_func=couleur).to_file(FIGURES_DIR / nom_fichier)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    reel = pd.concat([load_split("val"), load_split("test")])
    plot_distribution(reel["revue/score"])

    train = load_split("train")
    textes = build_input(train)
    notes = train["revue/score"]
    # 10 000 avis de chaque côté suffisent pour un nuage de mots stable
    negatifs = textes[notes <= 2].sample(10_000, random_state=SEED)
    positifs = textes[notes >= 4].sample(10_000, random_state=SEED)
    plot_wordcloud(mots_caracteristiques(negatifs, positifs), "nuage_negatif.png", "Reds")
    plot_wordcloud(mots_caracteristiques(positifs, negatifs), "nuage_positif.png", "Greens")
    print(f"Figures enregistrées dans {FIGURES_DIR}")


if __name__ == "__main__":
    main()
