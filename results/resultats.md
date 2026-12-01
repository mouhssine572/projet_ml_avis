# Résultats

Tous les modèles sont évalués sur le même jeu de test : 20 635 avis jamais vus pendant
l'entraînement, avec la distribution réelle des notes (environ 60 % de 5 étoiles).
Le F1 macro est la métrique principale : il donne le même poids à chaque note, alors que
l'accuracy favorise un modèle qui prédit souvent 5.

En 3 classes : négatif (1-2), neutre (3), positif (4-5).

| Modèle | F1 macro (5 classes) | Accuracy (5 classes) | F1 macro (3 classes) | Accuracy (3 classes) |
|---|---|---|---|---|
| RoBERTa fine-tuné | 0.619 | 70.5 % | 0.770 | 90.0 % |
| BERT fine-tuné | 0.571 | 66.6 % | 0.726 | 86.6 % |
| TF-IDF optimisé + LinearSVC | 0.516 | 64.0 % | 0.669 | 83.4 % |
| TF-IDF optimisé + Régression logistique | 0.514 | 61.8 % | 0.671 | 83.1 % |
| TF-IDF optimisé + Naive Bayes | 0.488 | 62.5 % | 0.644 | 82.5 % |
| TF-IDF + régression logistique | 0.458 | 56.6 % | 0.617 | 79.1 % |
| MiniLM + régression logistique | 0.409 | 51.9 % | 0.565 | 74.8 % |
| MiniLM - similarité (sans entraînement) | 0.340 | 46.3 % | 0.495 | 69.2 % |
| TF-IDF + KNN | 0.242 | 29.9 % | 0.377 | 50.3 % |
| Baseline - aléatoire | 0.197 | 40.6 % | 0.329 | 64.6 % |
| Baseline - classe majoritaire | 0.149 | 59.6 % | 0.294 | 79.0 % |

![Comparaison des modèles](figures/comparaison_modeles.png)
