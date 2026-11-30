"""Construction des jeux train / validation / test à partir du fichier brut.

Utilisation (depuis la racine du projet) :
    python -m src.prepare_data

Le découpage se fait sur une empreinte (hash) du texte de chaque avis :
un même texte tombe toujours dans le même jeu. C'est important car le dataset
contient beaucoup d'avis en double (le même avis est recopié pour plusieurs
éditions d'un même livre). Avec un tirage aléatoire classique, un avis du test
pourrait aussi se retrouver dans le train.

- test et validation : distribution réelle des notes (majorité de 5 étoiles)
- train : échantillon équilibré, 20 000 avis par note
"""

import pandas as pd

from src.config import RAW_FILES, SEED, SPLITS_DIR

COLUMNS = ["Id", "Titre", "User_id", "revue/score", "revue/résumé", "revue/texte"]
TEXT_COLUMNS = ["Titre", "revue/résumé", "revue/texte"]

# Noms des colonnes dans le fichier Kaggle d'origine -> noms utilisés dans le projet
COLONNES_KAGGLE = {"Title": "Titre", "review/score": "revue/score",
                   "review/summary": "revue/résumé", "review/text": "revue/texte"}

N_BUCKETS = 1000
TEST_BUCKETS = (0, 10)       # ~1 % des avis
VAL_BUCKETS = (10, 20)       # ~1 % des avis
TRAIN_BUCKETS = (100, 400)   # ~30 % des avis, réservoir pour le train

TRAIN_PER_CLASS = 20_000
CHUNK_SIZE = 250_000


def in_range(buckets, bounds):
    return (buckets >= bounds[0]) & (buckets < bounds[1])


def find_raw_file():
    for path in RAW_FILES:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Fichier brut introuvable : télécharger Books_rating.csv depuis "
        "https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews "
        f"et le placer dans {RAW_FILES[-1].parent}"
    )


def read_raw():
    """Lit le fichier brut par morceaux et répartit les avis dans les 3 jeux."""
    parts = {"train": [], "val": [], "test": []}
    n_rows = 0

    path = find_raw_file()
    entete = pd.read_csv(path, nrows=0).columns
    renommage = COLONNES_KAGGLE if "review/text" in entete else {}
    colonnes = [c for c in entete if renommage.get(c, c) in COLUMNS]
    print(f"Lecture de {path.name}")

    for chunk in pd.read_csv(path, usecols=colonnes, chunksize=CHUNK_SIZE):
        chunk = chunk.rename(columns=renommage)
        n_rows += len(chunk)
        chunk = chunk.dropna(subset=["revue/score", "revue/texte"])
        chunk[TEXT_COLUMNS] = chunk[TEXT_COLUMNS].fillna("")
        chunk["revue/texte"] = chunk["revue/texte"].str.strip()
        chunk = chunk[chunk["revue/texte"] != ""]
        chunk["revue/score"] = chunk["revue/score"].astype(int)

        buckets = pd.util.hash_pandas_object(chunk["revue/texte"], index=False) % N_BUCKETS
        parts["test"].append(chunk[in_range(buckets, TEST_BUCKETS)])
        parts["val"].append(chunk[in_range(buckets, VAL_BUCKETS)])
        parts["train"].append(chunk[in_range(buckets, TRAIN_BUCKETS)])
        print(f"{n_rows:>9,} lignes lues", end="\r")

    print()
    return {name: pd.concat(dfs, ignore_index=True) for name, dfs in parts.items()}


def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    splits = read_raw()

    for name, df in splits.items():
        before = len(df)
        df = df.drop_duplicates(subset="revue/texte")
        print(f"{name:<5} : {before:,} avis, {before - len(df):,} doublons supprimés")

        if name == "train":
            df = df.groupby("revue/score").sample(n=TRAIN_PER_CLASS, random_state=SEED)

        df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
        df.to_csv(SPLITS_DIR / f"{name}.csv", index=False)

        distribution = df["revue/score"].value_counts(normalize=True).sort_index()
        print(f"        -> {len(df):,} avis enregistrés, distribution des notes :")
        print("          ", "  ".join(f"{k}: {v:.1%}" for k, v in distribution.items()))


if __name__ == "__main__":
    main()
