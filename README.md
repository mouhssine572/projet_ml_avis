# Predicting a book review's star rating from its text

*[Version française](README.fr.md)*

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers-FFD21E?logo=huggingface&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License MIT](https://img.shields.io/badge/license-MIT-green)

Given the text of an Amazon book review, the model predicts the rating the reader gave
(1 to 5 stars). The project compares increasingly rich approaches, from TF-IDF to
fine-tuning BERT, all evaluated on the same test set.

**Best result: fine-tuned BERT, macro F1 of 0.57 on 5 classes and 86.6% accuracy on
3 classes** (negative / neutral / positive), versus 0.15 for a model that always predicts 5.

Predictions from the BERT model (probability of the predicted rating):

| Review | Predicted rating |
|---|---|
| *Waste of money, the plot is predictable and the characters are flat.* | **1 ★** (91%) |
| *Not bad, but the second half drags and the ending felt rushed.* | **3 ★** (85%) |
| *A wonderful story, I highly recommend it to anyone who loves history.* | **5 ★** (89%) |

## Demo

A Gradio interface lets you try the model on any review: it shows the predicted rating
and the probability of each rating.

```bash
python demo/app.py   # then open http://127.0.0.1:7860
```

## Data

[Amazon Books Reviews](https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews):
about 3 million reviews (book title, review summary, review text, rating).

![Rating distribution](results/figures/distribution_notes.png)

Ratings are heavily imbalanced: 60% of reviews give 5 stars. This drives the evaluation choices:

- **Macro F1 as the main metric**: every rating counts equally. Accuracy alone would reward
  a model that almost always predicts 5 (59.6% accuracy without learning anything).
- **Balanced training set** (20,000 reviews per rating), **validation and test sets with the
  real distribution**.
- **Split based on a hash of the review text**: the dataset contains many duplicate reviews
  (the same review copied for several editions of a book). A plain random split would have put
  identical reviews in both train and test, and inflated the results.

Most characteristic words of negative (1-2 ★) and positive (4-5 ★) reviews:

| Negative reviews | Positive reviews |
|---|---|
| ![Word cloud of negative reviews](results/figures/nuage_negatif.png) | ![Word cloud of positive reviews](results/figures/nuage_positif.png) |

## Results

All models are evaluated on the same test set: 20,635 reviews never seen during training.

| Model | Macro F1 (5 classes) | Accuracy (5 classes) | Macro F1 (3 classes) | Accuracy (3 classes) |
|---|---|---|---|---|
| **Fine-tuned BERT** | **0.571** | **66.6%** | **0.726** | **86.6%** |
| Tuned TF-IDF + LinearSVC | 0.516 | 64.0% | 0.669 | 83.4% |
| Tuned TF-IDF + Logistic regression | 0.514 | 61.8% | 0.671 | 83.1% |
| Tuned TF-IDF + Naive Bayes | 0.488 | 62.5% | 0.644 | 82.5% |
| TF-IDF + Logistic regression | 0.458 | 56.6% | 0.617 | 79.1% |
| MiniLM + Logistic regression | 0.409 | 51.9% | 0.565 | 74.8% |
| MiniLM - similarity (no training) | 0.340 | 46.3% | 0.495 | 69.2% |
| TF-IDF + KNN | 0.242 | 29.9% | 0.377 | 50.3% |
| Baseline - random | 0.197 | 40.6% | 0.329 | 64.6% |
| Baseline - majority class | 0.149 | 59.6% | 0.294 | 79.0% |

<p align="center">
  <img src="results/figures/comparaison_modeles.png" alt="Model comparison" width="49%">
  <img src="results/figures/confusion_bert_fine_tune.png" alt="BERT confusion matrix" width="45%">
</p>

Models:

- **TF-IDF + linear models**: text cleaning, unigrams and bigrams, a stopword list that keeps
  negations ("not good" ≠ "good"). Going from the reference version to the tuned one adds
  6 points of macro F1 (0.46 → 0.52).
- **MiniLM**: sentence embeddings (`all-MiniLM-L6-v2`), first by similarity to reference
  reviews for each rating, then with a logistic regression trained on top.
- **BERT** (`bert-base-uncased`) fine-tuned on the 100,000 training reviews, truncated to 128 tokens.

## What the error analysis shows

The [BERT error analysis](notebooks/07_bert_analyse_erreurs.ipynb) shows that:

- **94.6% of predictions are exact or off by one star**; only 1.8% are off by 3 stars or more.
- **Confusion between 4 and 5 stars accounts for half of the errors.** Nothing in the text
  really separates a 4 from a 5: it mostly depends on each reader's rating habits. This is why
  results are also reported on 3 classes.
- **Long reviews are classified worse** (F1 of 0.61 for 78-121 words, 0.52 above 206 words):
  with 128 tokens, the model only sees the beginning of the review, while the final verdict
  is often given at the end.
- **Some of the large errors come from the data**: clearly positive reviews rated 1 star,
  most likely a user mistake. In those cases, the model is right.

<p align="center">
  <img src="results/figures/bert_f1_par_longueur.png" alt="BERT F1 by review length" width="60%">
</p>

## What I learned

- **Build a reliable evaluation before looking for the best model.** The first version of
  the project had data leakage (duplicate reviews across train and test) and a different
  evaluation for each model: the numbers were not comparable.
- **Choose the metric based on the data**: with imbalanced classes, accuracy is misleading;
  a baseline that always predicts 5 already reaches 60%.
- **A well-tuned classical model remains strong**: tuned TF-IDF is only 5 points behind BERT,
  with about one minute of training on CPU, no GPU needed.
- **Analyse errors instead of stopping at a score**, to tell whether the limit comes from
  the model or from the problem itself.

**Limitations and next steps**: handle long reviews (larger `max_len` or splitting into chunks),
try a larger model such as RoBERTa (the notebook supports it), and use a metric that accounts
for the distance in stars (being off by one star is less serious than being off by four).

## Running the project

```bash
git clone https://github.com/mouhssine572/projet_ml_avis.git
cd projet_ml_avis
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux / macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Download `Books_rating.csv` from [Kaggle](https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews)
(and `books_data.csv` for the exploration notebook), put them in `data/raw/`, then:

```bash
python -m src.prepare_data      # builds the train / validation / test sets
python -m src.baseline          # baselines
python -m src.report            # comparison table and chart
python -m src.figures_donnees   # data charts
```

Exploration and model training are done in the notebooks (written in French):

| Notebook | Content | Hardware |
|---|---|---|
| [01_exploration](notebooks/01_exploration.ipynb) | Data exploration: ratings, books, genres, correlations | CPU |
| [02_pretraitement](notebooks/02_pretraitement.ipynb) | First text preprocessing: cleaning, stopwords, lemmatization | CPU |
| [03_ml_classique](notebooks/03_ml_classique.ipynb) | TF-IDF, logistic regression, LinearSVC, Naive Bayes, KNN | CPU |
| [04_minilm](notebooks/04_minilm.ipynb) | MiniLM: similarity and logistic regression | CPU |
| [05_bert_entrainement](notebooks/05_bert_entrainement.ipynb) | Fine-tuning BERT / RoBERTa / DistilBERT | GPU (Colab or Kaggle) |
| [06_bert_predictions](notebooks/06_bert_predictions.ipynb) | Evaluating the saved model and predicting new reviews | CPU or GPU |
| [07_bert_analyse_erreurs](notebooks/07_bert_analyse_erreurs.ipynb) | BERT error analysis | CPU |

## Repository structure

```
├── notebooks/        exploration, then one notebook per model family (numbered)
├── src/              shared code: data preparation, evaluation, charts
├── demo/             Gradio demo and Hugging Face deployment
├── results/          metrics (JSON), comparison table and figures
├── data/             data (not versioned)
└── models/           trained models (not versioned)
```

## Context

Team project for the semester 6 SAÉ (project-based course) of the BUT Informatique
(Bachelor's in Computer Science), AGED track (data administration, management and analysis),
at IUT Paul Sabatier, Toulouse, France.

Code released under the [MIT License](LICENSE).
