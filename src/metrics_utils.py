"""
Utilitaires de métriques de classification multiclasse en pur NumPy.
Garantit un calcul exact et rapide sans dépendance DLL externe.
"""

from typing import Dict, List
import numpy as np


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Dict[str, object]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    k = len(class_names)
    cm = compute_confusion_matrix(y_true, y_pred, k)

    total = cm.sum()
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0

    per_class = {}
    precisions, recalls, f1s, supports = [], [], [], []
    for i, name in enumerate(class_names):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        sup = int(cm[i, :].sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(sup)

        per_class[name] = {
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1_score": round(f1, 6),
            "support": sup,
        }

    supports_arr = np.array(supports, dtype=np.float64)
    weights = supports_arr / supports_arr.sum() if supports_arr.sum() > 0 else np.ones(k) / k

    return {
        "accuracy": round(accuracy, 6),
        "precision_macro": round(float(np.mean(precisions)), 6),
        "recall_macro": round(float(np.mean(recalls)), 6),
        "f1_macro": round(float(np.mean(f1s)), 6),
        "precision_weighted": round(float(np.sum(np.array(precisions) * weights)), 6),
        "recall_weighted": round(float(np.sum(np.array(recalls) * weights)), 6),
        "f1_weighted": round(float(np.sum(np.array(f1s) * weights)), 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
