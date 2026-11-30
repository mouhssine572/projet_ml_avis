import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Mots présents dans la liste de stopwords anglais de scikit-learn mais qui portent
# le sens d'un avis : "not good" et "good" n'ont pas du tout la même note.
MOTS_A_GARDER = {
    "not", "no", "nor", "never", "none", "nothing", "nobody", "neither", "nowhere",
    "cannot", "without", "but", "against", "very", "too", "few", "less", "least",
    "more", "most", "only", "enough",
}
STOP_WORDS = sorted(ENGLISH_STOP_WORDS - MOTS_A_GARDER)


def clean_text(text):
    """Nettoyage du texte (repris de notebooks/02_pretraitement.ipynb) : minuscules,
    suppression des balises HTML et de tout ce qui n'est pas une lettre."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z\s'éèêëàâäôöùûüçœæ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def expand_negations(text):
    """Remplace les contractions négatives par "not" ("don't" -> "do not",
    "can't" -> "can not") pour que la négation reste un mot à part entière.
    Sans ça, le tokenizer de scikit-learn découpe "don't" en "don" et perd le "t"."""
    text = re.sub(r"\bcan't\b|\bcannot\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    return re.sub(r"n't\b", " not", text)


def clean_text_negations(text):
    """Nettoyage pour le TF-IDF qui conserve les négations."""
    return expand_negations(clean_text(text))
