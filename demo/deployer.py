"""Mise en ligne du modèle sur le Hugging Face Hub et de la démo sur Hugging Face Spaces.

Prérequis : un compte Hugging Face et un token avec les droits d'écriture
    pip install huggingface_hub
    hf auth login

Utilisation (depuis la racine du projet) :
    python demo/deployer.py <nom_utilisateur_hf>

Crée (ou met à jour) :
- le modèle   <nom_utilisateur_hf>/bert-avis-livres  (contenu de models/bert/)
- le Space    <nom_utilisateur_hf>/note-avis-livres  (contenu de demo/)
"""

import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
DOSSIER_MODELE = ROOT / "models" / "bert"
DOSSIER_DEMO = ROOT / "demo"

FICHE_MODELE = """---
language: en
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: bert-base-uncased
tags:
- sentiment-analysis
- reviews
---

# BERT - note d'un avis de livre (1 à 5 étoiles)

`bert-base-uncased` fine-tuné pour prédire la note d'un avis Amazon de livre à partir de son texte
(résumé de l'avis suivi du texte, coupé à 128 tokens).

- Données : [Amazon Books Reviews](https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews),
  train équilibré de 100 000 avis (20 000 par note)
- Test : 20 635 avis avec la distribution réelle des notes (60 % de 5 étoiles)
- F1 macro : 0,571 en 5 classes, 0,726 en 3 classes (négatif / neutre / positif)
- Accuracy : 66,6 % en 5 classes, 86,6 % en 3 classes

Les classes `LABEL_0` à `LABEL_4` correspondent aux notes 1 à 5.

Code et analyse des erreurs : https://github.com/mouhssine572/projet_ml_avis

Démo : https://huggingface.co/spaces/{utilisateur}/note-avis-livres
"""


def main():
    if len(sys.argv) != 2:
        sys.exit("Utilisation : python demo/deployer.py <nom_utilisateur_hf>")
    utilisateur = sys.argv[1]
    if not DOSSIER_MODELE.exists():
        sys.exit(f"{DOSSIER_MODELE} introuvable : le modèle entraîné doit être dans models/bert/")

    api = HfApi()
    id_modele = f"{utilisateur}/bert-avis-livres"
    id_space = f"{utilisateur}/note-avis-livres"

    print(f"Envoi du modèle vers {id_modele} (environ 440 Mo)...")
    api.create_repo(id_modele, repo_type="model", exist_ok=True)
    (DOSSIER_MODELE / "README.md").write_text(FICHE_MODELE.format(utilisateur=utilisateur),
                                             encoding="utf-8")
    api.upload_folder(repo_id=id_modele, folder_path=DOSSIER_MODELE, repo_type="model",
                      commit_message="Modèle BERT fine-tuné")

    print(f"Envoi de la démo vers {id_space}...")
    api.create_repo(id_space, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.add_space_variable(id_space, "MODEL_ID", id_modele)
    api.upload_folder(repo_id=id_space, folder_path=DOSSIER_DEMO, repo_type="space",
                      ignore_patterns=["deployer.py", "__pycache__/*"],
                      commit_message="Démo Gradio")

    print(f"\nModèle : https://huggingface.co/{id_modele}")
    print(f"Démo   : https://huggingface.co/spaces/{id_space} (quelques minutes de construction)")


if __name__ == "__main__":
    main()
