import pandas as pd

from src.config import SPLITS_DIR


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
