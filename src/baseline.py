"""Modèles de référence (baselines), sans apprentissage sur le texte.

Utilisation :
    python -m src.baseline

Un modèle n'a d'intérêt que s'il fait nettement mieux que ces références.
- classe majoritaire : prédit toujours la note la plus fréquente
- aléatoire : tire une note au hasard selon la distribution réelle des notes

La distribution réelle est estimée sur le jeu de validation (le train est
équilibré artificiellement, il ne la reflète pas).
"""

from sklearn.dummy import DummyClassifier

from src.config import SEED
from src.data import load_split
from src.evaluation import evaluate


def main():
    val = load_split("val")
    test = load_split("test")

    baselines = {
        "Baseline - classe majoritaire": DummyClassifier(strategy="most_frequent"),
        "Baseline - aléatoire": DummyClassifier(strategy="stratified", random_state=SEED),
    }
    for name, model in baselines.items():
        model.fit(val[["revue/texte"]], val["revue/score"])
        y_pred = model.predict(test[["revue/texte"]])
        evaluate(name, test["revue/score"], y_pred)
        print()


if __name__ == "__main__":
    main()
