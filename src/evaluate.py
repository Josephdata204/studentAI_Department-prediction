"""
Phase 5 - Évaluation finale du meilleur modèle ANN sur le jeu de test
Projet : Student Department Classification using Artificial Neural Networks (M2 IABD)

Produit :
- Métriques complètes sur Test (Accuracy, Precision/Recall/F1 macro et weighted, par classe).
- Courbes d'apprentissage (accuracy & loss train/val) -> reports/figures/07_learning_curves.png
- Matrice de confusion visuelle -> reports/figures/08_confusion_matrix.png
- Graphique comparatif des modèles -> reports/figures/09_model_comparison.png
- Résultats structurés JSON -> reports/evaluation_results.json
"""

from pathlib import Path
import json
import os
import pickle
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.keras_env import get_keras
from src.metrics_utils import compute_classification_metrics

keras = get_keras()

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

DATA_SPLITS = PROJECT_ROOT / "data" / "processed" / "splits.npz"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"


def run_evaluation() -> None:
    print("=" * 80)
    print("PHASE 5 : ÉVALUATION FINALE DU MEILLEUR MODÈLE SUR LE JEU DE TEST")
    print("=" * 80)

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    splits = np.load(DATA_SPLITS)
    X_test, y_test = splits["X_test"], splits["y_test"]

    with open(MODELS_DIR / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    class_names = label_encoder.classes_.tolist()

    with open(REPORTS_DIR / "model_comparison.json", "r", encoding="utf-8") as f:
        comp_data = json.load(f)
    best_model_name = comp_data["best_model_name"]

    with open(REPORTS_DIR / "training_histories.json", "r", encoding="utf-8") as f:
        histories = json.load(f)

    model = keras.models.load_model(MODELS_DIR / "best_model.keras")
    print(f"Meilleur modèle chargé : {best_model_name}")
    model.summary()

    test_loss, _ = model.evaluate(X_test, y_test, batch_size=512, verbose=0)
    y_probs = model.predict(X_test, batch_size=512, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    metrics = compute_classification_metrics(y_test, y_pred, class_names)
    metrics["test_loss"] = round(float(test_loss), 5)
    metrics["best_model_name"] = best_model_name
    metrics["test_samples"] = int(len(y_test))
    metrics["avg_max_confidence"] = round(float(np.mean(np.max(y_probs, axis=1))), 5)
    metrics["pred_distribution"] = {
        class_names[i]: int((y_pred == i).sum()) for i in range(len(class_names))
    }

    # Analyse des principales confusions (erreurs hors diagonale)
    cm = np.array(metrics["confusion_matrix"])
    confusions = []
    for i, true_cls in enumerate(class_names):
        for j, pred_cls in enumerate(class_names):
            if i != j:
                confusions.append({
                    "true_class": true_cls,
                    "predicted_class": pred_cls,
                    "count": int(cm[i, j]),
                })
    confusions.sort(key=lambda x: x["count"], reverse=True)
    metrics["top_confusions"] = confusions[:5]

    print("\n[1] MÉTRIQUES GLOBALES SUR LE JEU DE TEST (14 998 observations) :")
    print(f"  - Test Loss          : {metrics['test_loss']:.5f}")
    print(f"  - Accuracy           : {metrics['accuracy']*100:.2f} %")
    print(f"  - Precision (macro)  : {metrics['precision_macro']*100:.2f} %")
    print(f"  - Recall (macro)     : {metrics['recall_macro']*100:.2f} %")
    print(f"  - F1-score (macro)   : {metrics['f1_macro']*100:.2f} %")
    print(f"  - F1-score (weighted): {metrics['f1_weighted']*100:.2f} %")
    print(f"  - Confiance moyenne  : {metrics['avg_max_confidence']*100:.2f} %")

    print("\n[2] CLASSIFICATION REPORT PAR DÉPARTEMENT :")
    rep_df = pd.DataFrame(metrics["per_class"]).T
    print(rep_df.to_string())

    print("\n[3] DISTRIBUTION DES PRÉDICTIONS SUR TEST :")
    print(metrics["pred_distribution"])

    # Sauvegarde JSON
    with open(REPORTS_DIR / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # Graphique 7 : Courbes d'apprentissage du meilleur modèle
    best_hist = histories[best_model_name]
    epochs_range = range(1, len(best_hist["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epochs_range, best_hist["accuracy"], marker="o", label="Train Accuracy")
    axes[0].plot(epochs_range, best_hist["val_accuracy"], marker="s", label="Validation Accuracy")
    axes[0].set_title(f"Courbe d'Accuracy – {best_model_name}")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(epochs_range, best_hist["loss"], marker="o", label="Train Loss")
    axes[1].plot(epochs_range, best_hist["val_loss"], marker="s", label="Validation Loss")
    axes[1].set_title(f"Courbe de Loss – {best_model_name}")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Sparse Categorical Crossentropy")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(FIG_DIR / "07_learning_curves.png")
    plt.close(fig)

    # Graphique 8 : Matrice de confusion
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title(f"Matrice de confusion sur Test – {best_model_name}")
    ax.set_xlabel("Département prédit")
    ax.set_ylabel("Département réel")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "08_confusion_matrix.png")
    plt.close(fig)

    # Graphique 9 : Comparaison des 6 modèles
    comp_df = pd.DataFrame(comp_data["models"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.barplot(data=comp_df, x="val_accuracy", y="model_name", hue="model_name", legend=False, ax=axes[0], palette="viridis")
    axes[0].set_title("Validation Accuracy par modèle ANN")
    axes[0].set_xlabel("Validation Accuracy")
    axes[0].set_ylabel("")
    axes[0].set_xlim(0, max(0.30, comp_df["val_accuracy"].max() * 1.15))

    sns.barplot(data=comp_df, x="val_loss", y="model_name", hue="model_name", legend=False, ax=axes[1], palette="magma")
    axes[1].set_title("Validation Loss par modèle ANN (plus bas = meilleur)")
    axes[1].set_xlabel("Validation Loss")
    axes[1].set_ylabel("")
    axes[1].set_xlim(comp_df["val_loss"].min() * 0.995, comp_df["val_loss"].max() * 1.005)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "09_model_comparison.png")
    plt.close(fig)

    print("\n[4] Graphiques d'évaluation enregistrés dans reports/figures/ :")
    print("  - 07_learning_curves.png")
    print("  - 08_confusion_matrix.png")
    print("  - 09_model_comparison.png")


if __name__ == "__main__":
    run_evaluation()
