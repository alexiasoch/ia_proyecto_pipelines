import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


def load_config(path="config_pedestrian.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def report_metrics(y_true, y_pred, y_proba=None):
    print(f"Exactitud (Accuracy): {accuracy_score(y_true, y_pred):.4f}\n")
    print(classification_report(y_true, y_pred))

    labels = sorted(y_true.unique())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print("Matriz de confusión (filas = real, columnas = predicho):")
    print(pd.DataFrame(
        cm,
        index=[f"Real {label}" for label in labels],
        columns=[f"Pred {label}" for label in labels],
    ))

    if y_proba is not None:
        print(f"\nROC-AUC: {roc_auc_score(y_true, y_proba):.4f}")
