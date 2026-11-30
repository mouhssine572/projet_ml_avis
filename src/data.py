import pandas as pd

from src.config import DATA_DIR, RAW_FILES, SPLITS_DIR

# Fichiers Kaggle d'origine : noms de colonnes anglais -> noms utilisés dans le projet
COLONNES_AVIS = {
    "Title": "Titre", "Price": "Prix", "profileName": "Nom lecteur",
    "review/helpfulness": "revue/utilité", "review/score": "revue/score",
    "review/time": "revue/heure", "review/summary": "revue/résumé", "review/text": "revue/texte",
}
COLONNES_LIVRES = {
    "Title": "Titre", "description": "Description", "authors": "Auteurs", "image": "Image",
    "previewLink": "Lien Google", "publisher": "Editeur", "publishedDate": "Date publication",
    "categories": "Genre", "ratingsCount": "Nb scores",
}
BOOKS_FILES = [DATA_DIR / "raw" / "books_data_t.csv", DATA_DIR / "raw" / "books_data.csv"]
KAGGLE_URL = "https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews"


def find_file(paths):
    """Premier fichier existant parmi paths (version traduite ou version Kaggle d'origine)."""
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"{paths[-1].name} introuvable : le télécharger depuis {KAGGLE_URL} "
        f"et le placer dans {paths[-1].parent}"
    )


def load_raw_reviews(nrows=None):
    """Avis bruts (Books_rating.csv), avec les noms de colonnes du projet."""
    return pd.read_csv(find_file(RAW_FILES), nrows=nrows).rename(columns=COLONNES_AVIS)


def load_books():
    """Informations sur les livres (books_data.csv) : auteurs, éditeur, genre..."""
    return pd.read_csv(find_file(BOOKS_FILES)).rename(columns=COLONNES_LIVRES)


def load_split(name):
    """Charge un des jeux créés par src/prepare_data.py : "train", "val" ou "test"."""
    path = SPLITS_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} introuvable, lancer d'abord : python -m src.prepare_data"
        )
    df = pd.read_csv(path, keep_default_na=False)
    df["revue/score"] = df["revue/score"].astype(int)
    return df


def build_input(df):
    """Texte donné en entrée à tous les modèles : le résumé suivi du texte de l'avis."""
    resume = df["revue/résumé"]
    return resume.where(resume == "", resume + ". ") + df["revue/texte"]
