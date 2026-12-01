---
title: Note d'un avis de livre
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Prédire la note (1 à 5 étoiles) d'un avis de livre avec RoBERTa
---

# Prédire la note d'un avis de livre

Démo du projet [projet_ml_avis](https://github.com/mouhssine572/projet_ml_avis) : un modèle
RoBERTa (`roberta-base`) fine-tuné sur 100 000 avis Amazon de livres prédit la note donnée
par le lecteur, de 1 à 5 étoiles, à partir du texte de l'avis (en anglais).

Le modèle tourne directement dans le navigateur avec [Transformers.js](https://huggingface.co/docs/transformers.js),
dans une version compressée (ONNX, int8) : [mouhssineB/roberta-avis-livres](https://huggingface.co/mouhssineB/roberta-avis-livres).

Résultats sur le jeu de test (20 635 avis) : F1 macro de 0,62 en 5 classes,
90,0 % d'accuracy en 3 classes (négatif / neutre / positif).
