"""
Phases 3 & 4 - Construction, entraînement et comparaison des modèles ANN (TensorFlow/Keras)
Projet : Student Department Classification using Artificial Neural Networks (M2 IABD)

Expérimente 6 configurations ANN reproductibles :
  1. M1_ANN_Simple        : Baseline (64 -> 32, ReLU, Adam 1e-3, batch 256)
  2. M2_ANN_Profond       : Profond (256 -> 128 -> 64 -> 32, ReLU, Adam 1e-3, batch 256)
  3. M3_ANN_Dropout       : Régularisation par Dropout (128 -> Drop 0.3 -> 64 -> Drop 0.2 -> 32)
  4. M4_ANN_L1L2          : Régularisation L1/L2 (128 -> 64 -> 32, l1=1e-5, l2=1e-4)
  5. M5_ANN_BatchNorm     : Batch Normalization + Dropout (128 -> BN -> Drop -> 64 -> BN -> Drop -> 32 -> BN)
  6. M6_ANN_RMSprop_ELU   : Optimiseur RMSprop (lr=5e-4), activation ELU, BatchNorm + Dropout, batch 512

Callbacks utilisés :
  - EarlyStopping (restore_best_weights=True)
  - ModelCheckpoint (sauvegarde du meilleur checkpoint sur val_loss)
  - ReduceLROnPlateau (réduction adaptative du learning rate)
"""

from pathlib import Path
import json
import os
import pickle
import sys
import time
from typing import Callable, Dict, List

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.keras_env import get_keras
from src.metrics_utils import compute_classification_metrics

keras = get_keras()
layers = keras.layers
regularizers = keras.regularizers

RANDOM_STATE = 42
DATA_SPLITS = PROJECT_ROOT / "data" / "processed" / "splits.npz"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
CKPT_DIR = MODELS_DIR / "checkpoints"


def set_seeds(seed: int = RANDOM_STATE) -> None:
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def build_model_1_simple(input_dim: int, num_classes: int) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu"),
            layers.Dense(32, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="M1_ANN_Simple",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model_2_deep(input_dim: int, num_classes: int) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(256, activation="relu"),
            layers.Dense(128, activation="relu"),
            layers.Dense(64, activation="relu"),
            layers.Dense(32, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="M2_ANN_Profond",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model_3_dropout(input_dim: int, num_classes: int) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.30),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.20),
            layers.Dense(32, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="M3_ANN_Dropout",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model_4_l1l2(input_dim: int, num_classes: int) -> keras.Model:
    reg = regularizers.L1L2(l1=1e-5, l2=1e-4)
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(128, activation="relu", kernel_regularizer=reg),
            layers.Dense(64, activation="relu", kernel_regularizer=reg),
            layers.Dense(32, activation="relu", kernel_regularizer=reg),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="M4_ANN_L1L2",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model_5_batchnorm(input_dim: int, num_classes: int) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(128, use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Dropout(0.25),
            layers.Dense(64, use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Dropout(0.20),
            layers.Dense(32, use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="M5_ANN_BatchNorm",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model_6_rmsprop_elu(input_dim: int, num_classes: int) -> keras.Model:
    reg = regularizers.L2(1e-4)
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(96, kernel_regularizer=reg, use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("elu"),
            layers.Dropout(0.25),
            layers.Dense(48, kernel_regularizer=reg, use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("elu"),
            layers.Dropout(0.20),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="M6_ANN_RMSprop_ELU",
    )
    model.compile(
        optimizer=keras.optimizers.RMSprop(learning_rate=5e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


EXPERIMENTS: List[Dict[str, object]] = [
    {
        "name": "M1_ANN_Simple",
        "architecture": "Dense(64)-ReLU -> Dense(32)-ReLU -> Softmax(5)",
        "optimizer": "Adam (lr=1e-3)",
        "batch_size": 256,
        "epochs": 30,
        "builder": build_model_1_simple,
    },
    {
        "name": "M2_ANN_Profond",
        "architecture": "Dense(256)->128->64->32 (ReLU) -> Softmax(5)",
        "optimizer": "Adam (lr=1e-3)",
        "batch_size": 256,
        "epochs": 30,
        "builder": build_model_2_deep,
    },
    {
        "name": "M3_ANN_Dropout",
        "architecture": "Dense(128)-Drop(0.3)->64-Drop(0.2)->32 -> Softmax(5)",
        "optimizer": "Adam (lr=1e-3)",
        "batch_size": 256,
        "epochs": 30,
        "builder": build_model_3_dropout,
    },
    {
        "name": "M4_ANN_L1L2",
        "architecture": "Dense(128)->64->32 (L1=1e-5, L2=1e-4) -> Softmax(5)",
        "optimizer": "Adam (lr=1e-3)",
        "batch_size": 256,
        "epochs": 30,
        "builder": build_model_4_l1l2,
    },
    {
        "name": "M5_ANN_BatchNorm",
        "architecture": "Dense(128)-BN-Drop(0.25)->64-BN-Drop(0.2)->32-BN -> Softmax(5)",
        "optimizer": "Adam (lr=1e-3)",
        "batch_size": 256,
        "epochs": 30,
        "builder": build_model_5_batchnorm,
    },
    {
        "name": "M6_ANN_RMSprop_ELU",
        "architecture": "Dense(96)-BN-ELU-Drop(0.25)->48-BN-ELU-Drop(0.2) (L2) -> Softmax(5)",
        "optimizer": "RMSprop (lr=5e-4)",
        "batch_size": 512,
        "epochs": 30,
        "builder": build_model_6_rmsprop_elu,
    },
]


def run_training() -> None:
    print("=" * 80)
    print("PHASES 3 & 4 : ENTRAÎNEMENT ET COMPARAISON DES ARCHITECTURES ANN (KERAS 3)")
    print(f"Keras version : {keras.__version__} | Backend : {keras.backend.backend()}")
    print("=" * 80)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    splits = np.load(DATA_SPLITS)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]

    with open(MODELS_DIR / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    class_names = label_encoder.classes_.tolist()

    input_dim = X_train.shape[1]
    num_classes = len(class_names)
    print(f"Entrée : {input_dim} features | Sortie : {num_classes} classes ({class_names})")
    print(f"Train : {len(X_train):,} | Validation : {len(X_val):,}\n")

    results = []
    histories = {}
    best_model_name = None
    best_val_loss = float("inf")
    best_model_path = MODELS_DIR / "best_model.keras"

    for exp in EXPERIMENTS:
        name = str(exp["name"])
        builder: Callable = exp["builder"]
        batch_size = int(exp["batch_size"])
        epochs = int(exp["epochs"])

        print("-" * 80)
        print(f"Entraînement : {name} | {exp['architecture']} | {exp['optimizer']} | batch={batch_size}")
        set_seeds(RANDOM_STATE)

        model = builder(input_dim, num_classes)
        n_params = int(model.count_params())
        ckpt_path = CKPT_DIR / f"{name}.keras"

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-5,
                verbose=1,
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=str(ckpt_path),
                monitor="val_loss",
                save_best_only=True,
                verbose=0,
            ),
        ]

        t0 = time.perf_counter()
        hist = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=0,
        )
        train_time = time.perf_counter() - t0

        val_loss, val_acc_keras = model.evaluate(X_val, y_val, batch_size=512, verbose=0)
        train_loss, train_acc_keras = model.evaluate(X_train, y_train, batch_size=512, verbose=0)

        y_val_probs = model.predict(X_val, batch_size=512, verbose=0)
        y_val_pred = np.argmax(y_val_probs, axis=1)
        val_metrics = compute_classification_metrics(y_val, y_val_pred, class_names)

        epochs_run = len(hist.history["loss"])
        row = {
            "model_name": name,
            "architecture": exp["architecture"],
            "optimizer": exp["optimizer"],
            "batch_size": batch_size,
            "params": n_params,
            "epochs_run": epochs_run,
            "train_time_sec": round(train_time, 2),
            "train_loss": round(float(train_loss), 5),
            "train_accuracy": round(float(train_acc_keras), 5),
            "val_loss": round(float(val_loss), 5),
            "val_accuracy": val_metrics["accuracy"],
            "val_precision_macro": val_metrics["precision_macro"],
            "val_recall_macro": val_metrics["recall_macro"],
            "val_f1_macro": val_metrics["f1_macro"],
            "val_f1_weighted": val_metrics["f1_weighted"],
        }
        results.append(row)

        histories[name] = {
            k: [float(v) for v in vals] for k, vals in hist.history.items()
        }

        print(
            f"  -> Terminé en {train_time:.2f}s ({epochs_run} époques) | "
            f"train_acc={train_acc_keras:.4f}, val_loss={val_loss:.5f}, "
            f"val_acc={val_metrics['accuracy']:.4f}, val_f1_macro={val_metrics['f1_macro']:.4f}"
        )

        # Sélection sur la capacité de généralisation (meilleure val_loss sur validation)
        if float(val_loss) < best_val_loss:
            best_val_loss = float(val_loss)
            best_model_name = name
            model.save(best_model_path)

    comp_df = pd.DataFrame(results).sort_values("val_loss", ascending=True)
    print("\n" + "=" * 80)
    print("TABLEAU COMPARATIF DES MODÈLES (SUR VALIDATION, TRIÉ PAR VAL_LOSS)")
    print("=" * 80)
    print(
        comp_df[
            [
                "model_name",
                "params",
                "epochs_run",
                "train_time_sec",
                "train_accuracy",
                "val_loss",
                "val_accuracy",
                "val_f1_macro",
            ]
        ].to_string(index=False)
    )
    print(f"\nMEILLEUR MODÈLE SÉLECTIONNÉ (sur val_loss) : {best_model_name} (val_loss={best_val_loss:.5f})")
    print(f"Sauvegardé dans : {best_model_path}")

    comp_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    with open(REPORTS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model_name": best_model_name,
                "best_val_loss": round(best_val_loss, 5),
                "selection_criterion": "Minimisation de val_loss (généralisation sur l'ensemble de validation)",
                "models": comp_df.to_dict(orient="records"),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    with open(REPORTS_DIR / "training_histories.json", "w", encoding="utf-8") as f:
        json.dump(histories, f, indent=2)


if __name__ == "__main__":
    run_training()
