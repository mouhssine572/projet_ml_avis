"""Mise en ligne du modèle sur le Hugging Face Hub et de la démo sur Hugging Face Spaces.

Prérequis : un compte Hugging Face et un token avec les droits d'écriture
    pip install huggingface_hub onnx onnxruntime
    hf auth login

Utilisation (depuis la racine du projet) :
    python demo/deployer.py <nom_utilisateur_hf> [roberta|bert]     (roberta par défaut)

Crée (ou met à jour) :
- le modèle   <nom_utilisateur_hf>/<modele>-avis-livres  (contenu de models/<modele>/ + version ONNX)
- le Space    <nom_utilisateur_hf>/note-avis-livres      (contenu de demo/space/)

Les Spaces Gradio demandent un abonnement payant, les Spaces statiques (une page HTML) sont
gratuits. La démo est donc une page HTML qui fait tourner le modèle dans le navigateur avec
Transformers.js. Pour ça, le modèle est exporté au format ONNX puis compressé en int8
(BERT : 440 Mo -> 110 Mo, RoBERTa : 500 Mo -> 125 Mo), Transformers.js va chercher le fichier onnx/model_quantized.onnx.
"""

import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
DOSSIER_SPACE = ROOT / "demo" / "space"

MODELES = {
    "roberta": {"nom": "RoBERTa", "base": "roberta-base", "max_len": 256,
                "f1": "0,619 en 5 classes, 0,770 en 3 classes",
                "accuracy": "70,5 % en 5 classes, 90,0 % en 3 classes"},
    "bert": {"nom": "BERT", "base": "bert-base-uncased", "max_len": 128,
             "f1": "0,571 en 5 classes, 0,726 en 3 classes",
             "accuracy": "66,6 % en 5 classes, 86,6 % en 3 classes"},
}

FICHE_MODELE = """---
language: en
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: {base}
tags:
- sentiment-analysis
- reviews
- transformers.js
---

# {nom} - note d'un avis de livre (1 à 5 étoiles)

`{base}` fine-tuné pour prédire la note d'un avis Amazon de livre à partir de son texte
(résumé de l'avis suivi du texte, coupé à {max_len} tokens).

- Données : [Amazon Books Reviews](https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews),
  train équilibré de 100 000 avis (20 000 par note)
- Test : 20 635 avis avec la distribution réelle des notes (60 % de 5 étoiles)
- F1 macro : {f1} (négatif / neutre / positif)
- Accuracy : {accuracy}

Les classes `LABEL_0` à `LABEL_4` correspondent aux notes 1 à 5.

Le dossier `onnx/` contient une version compressée (int8) utilisée par la démo dans le navigateur
(Transformers.js), un peu moins précise que le modèle complet.

Code et analyse des erreurs : https://github.com/mouhssine572/projet_ml_avis

Démo : https://huggingface.co/spaces/{utilisateur}/note-avis-livres
"""


def exporter_onnx(dossier_modele, fichier_onnx):
    """Export du modèle au format ONNX puis compression des poids en int8."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(dossier_modele)
    model = AutoModelForSequenceClassification.from_pretrained(dossier_modele).eval()
    exemple = tokenizer(["exemple d'avis"], return_tensors="pt")
    entrees = list(exemple.keys())  # RoBERTa n'a pas de token_type_ids, contrairement à BERT
    axes = {nom: {0: "batch", 1: "sequence"} for nom in entrees}
    axes["logits"] = {0: "batch"}

    fichier_onnx.parent.mkdir(exist_ok=True)
    complet = fichier_onnx.parent / "model.onnx"
    torch.onnx.export(model, tuple(exemple[nom] for nom in entrees), str(complet),
                      input_names=entrees, output_names=["logits"], dynamic_axes=axes,
                      opset_version=17, dynamo=False)
    # int8 par tenseur : sur 2 000 avis du test, F1 macro de 0,558 contre 0,574 pour le modèle
    # complet avec BERT, 0,624 contre 0,629 avec RoBERTa. La quantification par canal (per_channel=True) donnait un modèle inutilisable.
    quantize_dynamic(str(complet), str(fichier_onnx), weight_type=QuantType.QInt8)
    complet.unlink()  # seule la version compressée est utilisée par la démo


def main():
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in MODELES):
        sys.exit("Utilisation : python demo/deployer.py <nom_utilisateur_hf> [roberta|bert]")
    utilisateur = sys.argv[1]
    cle = sys.argv[2] if len(sys.argv) == 3 else "roberta"
    infos = MODELES[cle]
    dossier_modele = ROOT / "models" / cle
    fichier_onnx = dossier_modele / "onnx" / "model_quantized.onnx"
    if not dossier_modele.exists():
        sys.exit(f"{dossier_modele} introuvable : le modèle entraîné doit être dans models/{cle}/")

    if not fichier_onnx.exists():
        print("Export du modèle au format ONNX (int8)...")
        exporter_onnx(dossier_modele, fichier_onnx)

    api = HfApi()
    id_modele = f"{utilisateur}/{cle}-avis-livres"
    id_space = f"{utilisateur}/note-avis-livres"

    print(f"Envoi du modèle vers {id_modele}...")
    api.create_repo(id_modele, repo_type="model", exist_ok=True)
    (dossier_modele / "README.md").write_text(FICHE_MODELE.format(utilisateur=utilisateur, **infos),
                                             encoding="utf-8")
    api.upload_folder(repo_id=id_modele, folder_path=dossier_modele, repo_type="model",
                      commit_message=f"Modèle {infos['nom']} fine-tuné et version ONNX")

    print(f"Envoi de la démo vers {id_space}...")
    page = (DOSSIER_SPACE / "index.html").read_text(encoding="utf-8")
    api.create_repo(id_space, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(repo_id=id_space, folder_path=DOSSIER_SPACE, repo_type="space",
                      commit_message="Démo dans le navigateur")
    if f'"{id_modele}"' not in page:
        print(f"Attention : demo/space/index.html ne pointe pas vers {id_modele} (constante MODELE)")

    print(f"\nModèle : https://huggingface.co/{id_modele}")
    print(f"Démo   : https://huggingface.co/spaces/{id_space}")


if __name__ == "__main__":
    main()
