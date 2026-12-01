"""Démo locale : prédire la note d'un avis de livre (1 à 5 étoiles) avec le modèle RoBERTa fine-tuné.

Utilisation (depuis la racine du projet) :
    python demo/app.py

Le modèle est pris dans models/roberta/ s'il existe, sinon téléchargé depuis le Hugging Face Hub.
La démo en ligne (demo/space/) fait la même chose directement dans le navigateur.
"""

import os
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DOSSIER_LOCAL = Path(__file__).resolve().parents[1] / "models" / "roberta"
MODEL_ID = os.environ.get("MODEL_ID", "mouhssineB/roberta-avis-livres")
MAX_LEN = 256  # longueur utilisée pendant l'entraînement

source = DOSSIER_LOCAL if DOSSIER_LOCAL.exists() else MODEL_ID
tokenizer = AutoTokenizer.from_pretrained(source)
model = AutoModelForSequenceClassification.from_pretrained(source).eval()

ETOILES = [f"{n} ★" for n in range(1, 6)]

EXEMPLES = [
    ["A wonderful story, I highly recommend it to anyone who loves history."],
    ["Not bad, but the second half drags and the ending felt rushed."],
    ["Waste of money, the plot is predictable and the characters are flat."],
    ["Good read, but I expected more from this author after his first book."],
]


@torch.no_grad()
def predire(avis):
    if not avis or not avis.strip():
        return {}
    enc = tokenizer(avis, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    probas = model(**enc).logits.softmax(dim=-1)[0]
    return {etoile: float(p) for etoile, p in zip(ETOILES, probas)}


demo = gr.Interface(
    fn=predire,
    inputs=gr.Textbox(label="Avis (en anglais)", lines=5,
                      placeholder="Écrire un avis sur un livre..."),
    outputs=gr.Label(label="Note prédite", num_top_classes=5),
    examples=EXEMPLES,
    title="Prédire la note d'un avis de livre",
    description=(
        "Modèle RoBERTa (`roberta-base`) fine-tuné sur 100 000 avis Amazon de livres. "
        "Il prédit la note donnée par le lecteur, de 1 à 5 étoiles. "
        "F1 macro de 0,62 en 5 classes, 90,0 % d'accuracy en négatif / neutre / positif. "
        "[Code du projet](https://github.com/mouhssine572/projet_ml_avis)"
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
