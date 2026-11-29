import re


def clean_text(text):
    """Nettoyage du texte (repris de TraitementText.ipynb) : minuscules,
    suppression des balises HTML et de tout ce qui n'est pas une lettre."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z\s'éèêëàâäôöùûüçœæ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
