# 📚 Prédire la note d'un avis de livre à partir de son texte

![Prédire la note d'un avis de livre : exemples de prédictions et comparaison des modèles](results/figures/banniere.png)

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers-FFD21E?logo=huggingface&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Licence MIT](https://img.shields.io/badge/licence-MIT-green)
[![Démo](https://img.shields.io/badge/D%C3%A9mo-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/mouhssineB/note-avis-livres)

À partir du texte d'un avis Amazon sur un livre, le modèle prédit la note donnée
(de 1 à 5 étoiles). Le projet compare des approches de plus en plus riches, du TF-IDF
au fine-tuning de BERT et RoBERTa, toutes évaluées sur le même jeu de test.

**Meilleur résultat : RoBERTa fine-tuné, F1 macro de 0,62 en 5 classes et 90,0 % d'accuracy
en 3 classes** (négatif / neutre / positif), contre 0,15 pour un modèle qui prédit toujours 5.

Exemples de prédictions du modèle RoBERTa (probabilité de la note prédite) :

| Avis | Note prédite |
|---|---|
| *Waste of money, the plot is predictable and the characters are flat.* | **1 ★** (90 %) |
| *Not bad, but the second half drags and the ending felt rushed.* | **3 ★** (93 %) |
| *A wonderful story, I highly recommend it to anyone who loves history.* | **5 ★** (80 %) |

## Démo

**[Tester le modèle en ligne](https://huggingface.co/spaces/mouhssineB/note-avis-livres)** : on écrit
un avis, la page affiche la note prédite et la probabilité de chaque note. Le modèle
([mouhssineB/roberta-avis-livres](https://huggingface.co/mouhssineB/roberta-avis-livres)) tourne directement
dans le navigateur, dans une version compressée.

En local, avec le modèle complet :

```bash
python demo/app.py   # puis ouvrir http://127.0.0.1:7860
```

## Les données

[Amazon Books Reviews](https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews) :
environ 3 millions d'avis (titre du livre, résumé de l'avis, texte, note).

![Distribution des notes](results/figures/distribution_notes.png)

Les notes sont très déséquilibrées : 60 % des avis donnent 5 étoiles. C'est ce qui guide
les choix d'évaluation :

- **F1 macro comme métrique principale** : chaque note pèse autant. L'accuracy seule
  récompenserait un modèle qui prédit presque toujours 5 (59,6 % d'accuracy sans rien apprendre).
- **Train équilibré** (20 000 avis par note), **validation et test avec la distribution réelle**.
- **Découpage sur une empreinte du texte** : le dataset contient beaucoup d'avis en double
  (le même avis recopié pour plusieurs éditions d'un livre). Un tirage aléatoire classique
  aurait mis des avis identiques dans le train et le test, et gonflé les résultats.

Les mots les plus caractéristiques des avis négatifs (1-2 ★) et positifs (4-5 ★) :

| Avis négatifs | Avis positifs |
|---|---|
| ![Nuage de mots des avis négatifs](results/figures/nuage_negatif.png) | ![Nuage de mots des avis positifs](results/figures/nuage_positif.png) |

## Résultats

Tous les modèles sont évalués sur le même jeu de test : 20 635 avis jamais vus pendant l'entraînement.

| Modèle | F1 macro (5 classes) | Accuracy (5 classes) | F1 macro (3 classes) | Accuracy (3 classes) |
|---|---|---|---|---|
| **RoBERTa fine-tuné** | **0.619** | **70.5 %** | **0.770** | **90.0 %** |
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

<p align="center">
  <img src="results/figures/comparaison_modeles.png" alt="Comparaison des modèles" width="49%">
  <img src="results/figures/confusion_roberta_fine_tune.png" alt="Matrice de confusion de RoBERTa" width="45%">
</p>

Détail des modèles :

- **TF-IDF + modèles linéaires** : nettoyage du texte, unigrammes et bigrammes, stopwords
  qui gardent les négations (« not good » ≠ « good »). Passer de la version de référence à la
  version optimisée fait gagner 6 points de F1 macro (0,46 → 0,52).
- **MiniLM** : embeddings de phrases (`all-MiniLM-L6-v2`), d'abord par similarité avec des
  avis de référence de chaque note, puis avec une régression logistique entraînée dessus.
- **BERT** (`bert-base-uncased`) fine-tuné sur les 100 000 avis du train, avis coupés à 128 tokens.
- **RoBERTa** (`roberta-base`) fine-tuné sur les mêmes avis, coupés à 256 tokens, avec arrêt
  anticipé sur la validation (GPU T4 sur Colab). Il gagne 5 points de F1 macro sur BERT, et
  progresse sur toutes les notes, surtout les notes intermédiaires (2, 3 et 4) les plus difficiles.

## Ce que montre l'analyse des erreurs

L'[analyse des erreurs de BERT](notebooks/07_bert_analyse_erreurs.ipynb) montre que :

- **94,6 % des prédictions sont exactes ou à une étoile près**, seulement 1,8 % se trompent
  de 3 étoiles ou plus.
- **La confusion entre 4 et 5 étoiles représente la moitié des erreurs.** Rien dans le texte
  ne distingue vraiment un 4 d'un 5 : ça dépend surtout de l'habitude de notation du lecteur.
  C'est pour ça que les résultats sont aussi donnés en 3 classes.
- **Les avis longs sont moins bien classés** (F1 de 0,61 entre 78 et 121 mots, 0,52 au-delà
  de 206 mots) : avec 128 tokens, le modèle ne voit que le début de l'avis, alors que l'avis
  final est souvent donné à la fin.
- **Une partie des grosses erreurs vient des données** : des avis clairement positifs notés
  1 étoile, très probablement une erreur de l'utilisateur. Ici, c'est le modèle qui a raison.

<p align="center">
  <img src="results/figures/bert_f1_par_longueur.png" alt="F1 de BERT selon la longueur des avis" width="60%">
</p>

## Ce que j'ai appris

- **Construire une évaluation fiable avant de chercher le meilleur modèle.** La première
  version du projet avait une fuite de données (avis en double entre train et test) et une
  évaluation différente pour chaque modèle : les chiffres n'étaient pas comparables.
- **Choisir la métrique selon les données** : sur des classes déséquilibrées, l'accuracy
  est trompeuse, une baseline qui prédit toujours 5 atteint déjà 60 %.
- **Un modèle classique bien réglé reste solide** : le TF-IDF optimisé n'est qu'à 5 points
  de BERT (10 de RoBERTa), pour un entraînement d'environ une minute sur CPU, sans GPU.
- **Analyser les erreurs plutôt que s'arrêter à un score**, pour savoir si la limite vient
  du modèle ou du problème lui-même.

**Limites et pistes** : traiter les avis longs (découpage en morceaux au-delà de 256 tokens),
essayer un modèle plus grand (`roberta-large`), et utiliser une métrique
qui tient compte de l'écart en étoiles (se tromper d'une étoile est moins grave que de quatre).

## Lancer le projet

```bash
git clone https://github.com/mouhssine572/projet_ml_avis.git
cd projet_ml_avis
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux / macOS : source .venv/bin/activate)
pip install -r requirements.txt
```

Télécharger `Books_rating.csv` depuis [Kaggle](https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews)
(et `books_data.csv` pour le notebook d'exploration) et les placer dans `data/raw/`, puis :

```bash
python -m src.prepare_data      # crée les jeux train / validation / test
python -m src.baseline          # baselines
python -m src.report            # tableau et graphique de comparaison
python -m src.figures_donnees   # graphiques sur les données
```

L'exploration et l'entraînement des modèles se font dans les notebooks :

| Notebook | Contenu | Matériel |
|---|---|---|
| [01_exploration](notebooks/01_exploration.ipynb) | Exploration des données : notes, livres, genres, corrélations | CPU |
| [02_pretraitement](notebooks/02_pretraitement.ipynb) | Premier prétraitement du texte : nettoyage, stopwords, lemmatisation | CPU |
| [03_ml_classique](notebooks/03_ml_classique.ipynb) | TF-IDF, régression logistique, LinearSVC, Naive Bayes, KNN | CPU |
| [04_minilm](notebooks/04_minilm.ipynb) | MiniLM : similarité et régression logistique | CPU |
| [05_bert_entrainement](notebooks/05_bert_entrainement.ipynb) | Fine-tuning de BERT / RoBERTa / DistilBERT | GPU (Colab ou Kaggle) |
| [06_bert_predictions](notebooks/06_bert_predictions.ipynb) | Évaluation du modèle enregistré et prédictions sur de nouveaux avis | CPU ou GPU |
| [07_bert_analyse_erreurs](notebooks/07_bert_analyse_erreurs.ipynb) | Analyse des erreurs de BERT | CPU |

## Organisation du dépôt

```
├── notebooks/        exploration, puis un notebook par famille de modèles (numérotés)
├── src/              code commun : préparation des données, évaluation, graphiques
├── demo/             démo locale (Gradio), démo en ligne (demo/space/) et mise en ligne
├── results/          métriques (JSON), tableau comparatif et figures
├── data/             données (non versionnées)
└── models/           modèles entraînés (non versionnés)
```

## Contexte

Projet réalisé en équipe dans le cadre de la SAÉ du semestre 6 du BUT Informatique,
parcours AGED (Administration, gestion et exploitation des données), à l'IUT Paul Sabatier (Toulouse).

Code sous [licence MIT](LICENSE).
