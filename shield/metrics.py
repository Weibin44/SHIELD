import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

PAPER = {
    "fhm": {"auc": 87.51, "accuracy": 80.12, "macro_f1": 79.14},
    "harm_c": {"auc": 93.81, "accuracy": 89.36, "macro_f1": 88.74},
    "harm_p": {"auc": 72.58, "accuracy": 67.60, "macro_f1": 67.42},
}


def metrics(labels, probabilities):
    labels, probabilities = np.asarray(labels).reshape(-1), np.asarray(probabilities).reshape(-1)
    if len(labels) != len(probabilities) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid prediction count or nonfinite probabilities")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Expected sigmoid probabilities in [0, 1]")
    predictions = probabilities >= 0.5
    return {"auc": float(roc_auc_score(labels, probabilities)) if len(set(labels)) == 2 else None,
            "accuracy": float(accuracy_score(labels, predictions)),
            "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
            "binary_f1": float(f1_score(labels, predictions, average="binary", zero_division=0))}
