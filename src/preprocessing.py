"""
Phase 2 - Prétraitement des données (sans Data Leakage)
Projet : Student Department Classification using Artificial Neural Networks (M2 IABD)

Ce module implémente :
- Des transformateurs compatibles sklearn-API (TabularStandardScaler, TargetLabelEncoder)
  en pur NumPy (zéro dépendance DLL externe, sérialisables avec pickle).
- Un split stratifié reproductible 70 % Train / 15 % Validation / 15 % Test.
- L'encodage des variables catégorielles (Gender, Depression) et de la cible (Department).
- La standardisation apprise EXCLUSIVEMENT sur le jeu d'entraînement (X_train).
- La sauvegarde des objets de prétraitement dans models/ et des jeux prétraités dans data/processed/.
"""

from pathlib import Path
import json
import pickle
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "student_lifestyle_100k.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

NUMERIC_FEATURES: List[str] = [
    "Age",
    "CGPA",
    "Sleep_Duration",
    "Study_Hours",
    "Social_Media_Hours",
    "Physical_Activity",
    "Stress_Level",
]
BINARY_FEATURES: List[str] = ["Gender_Male", "Depression_True"]
ALL_FEATURES: List[str] = NUMERIC_FEATURES + BINARY_FEATURES
TARGET_COL = "Department"
DROP_COLS = ["Student_ID"]


class TabularStandardScaler:
    """Standardise les colonnes numériques : z = (x - mean) / std.

    Apprend la moyenne et l'écart-type UNIQUEMENT via fit(X_train) pour
    éviter toute fuite de données (data leakage).
    """

    def __init__(self, feature_names: List[str] | None = None):
        self.feature_names = feature_names or list(NUMERIC_FEATURES)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "TabularStandardScaler":
        X_arr = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0, ddof=0)
        # Évite la division par zéro pour une colonne constante
        self.scale_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Le scaler doit être ajusté avec fit() avant transform().")
        X_arr = np.asarray(X, dtype=np.float64)
        return ((X_arr - self.mean_) / self.scale_).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class TargetLabelEncoder:
    """Encode la variable cible catégorielle en entiers 0..K-1 (ordre alphabétique)."""

    def __init__(self):
        self.classes_: np.ndarray | None = None
        self.class_to_idx_: Dict[str, int] = {}
        self.idx_to_class_: Dict[int, str] = {}

    def fit(self, y) -> "TargetLabelEncoder":
        classes = np.sort(pd.unique(pd.Series(y).astype(str)))
        self.classes_ = classes
        self.class_to_idx_ = {cls: int(i) for i, cls in enumerate(classes)}
        self.idx_to_class_ = {int(i): cls for i, cls in enumerate(classes)}
        return self

    def transform(self, y) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Le LabelEncoder doit être ajusté avec fit() avant transform().")
        return np.array([self.class_to_idx_[str(val)] for val in y], dtype=np.int32)

    def fit_transform(self, y) -> np.ndarray:
        return self.fit(y).transform(y)

    def inverse_transform(self, y_encoded: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Le LabelEncoder doit être ajusté avec fit() avant inverse_transform().")
        return np.array([self.idx_to_class_[int(i)] for i in y_encoded], dtype=object)


def stratified_split_indices(
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Divise les indices de manière stratifiée selon y en (train, val, test)."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("La somme des ratios doit être égale à 1.0.")

    rng = np.random.default_rng(random_state)
    train_idx, val_idx, test_idx = [], [], []

    for cls in np.unique(y):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        n = len(cls_indices)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))

        train_idx.append(cls_indices[:n_train])
        val_idx.append(cls_indices[n_train : n_train + n_val])
        test_idx.append(cls_indices[n_train + n_val :])

    train_idx = np.concatenate(train_idx)
    val_idx = np.concatenate(val_idx)
    test_idx = np.concatenate(test_idx)

    # Mélange global reproductible de chaque split
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return train_idx, val_idx, test_idx


def encode_features_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime Student_ID et encode Gender et Depression en variables numériques binaires."""
    data = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()

    # Encodage binaire explicite (robuste pour l'inférence Streamlit)
    data["Gender_Male"] = (data["Gender"].astype(str).str.strip().str.lower() == "male").astype(np.float32)

    if data["Depression"].dtype == bool:
        data["Depression_True"] = data["Depression"].astype(np.float32)
    else:
        data["Depression_True"] = (
            data["Depression"].astype(str).str.strip().str.lower().isin(["true", "1", "yes", "oui"])
        ).astype(np.float32)

    return data[ALL_FEATURES].copy()


def transform_single_input(
    payload: Dict[str, object],
    scaler: TabularStandardScaler,
) -> np.ndarray:
    """Transforme un dictionnaire de saisie utilisateur (ex: formulaire Streamlit)
    en vecteur (1, 9) prêt pour le modèle ANN TensorFlow."""
    df_one = pd.DataFrame([payload])
    df_feat = encode_features_dataframe(df_one)

    num_scaled = scaler.transform(df_feat[NUMERIC_FEATURES].values)
    bin_vals = df_feat[BINARY_FEATURES].values.astype(np.float32)
    return np.hstack([num_scaled, bin_vals]).astype(np.float32)


def run_preprocessing() -> None:
    print("=" * 80)
    print("PHASE 2 : PRÉTRAITEMENT DES DONNÉES (SANS DATA LEAKAGE)")
    print("=" * 80)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Chargement
    df = pd.read_csv(DATA_PATH)
    print(f"[1] Dataset chargé : {df.shape[0]:,} lignes x {df.shape[1]} colonnes")

    # 2. Séparation X / y et suppression de Student_ID
    X_df = encode_features_dataframe(df)
    y_raw = df[TARGET_COL].values
    print(f"[2] Suppression de {DROP_COLS} et encodage catégoriel -> X shape : {X_df.shape}")
    print(f"    Variables explicatives ({len(ALL_FEATURES)}) : {ALL_FEATURES}")

    # 3. Encodage de la variable cible
    label_encoder = TargetLabelEncoder()
    y_encoded = label_encoder.fit_transform(y_raw)
    print(f"[3] Encodage de la cible ({TARGET_COL}) : {label_encoder.class_to_idx_}")

    # 4. Division stratifiée 70 / 15 / 15 AVANT toute standardisation
    train_idx, val_idx, test_idx = stratified_split_indices(
        y_encoded,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        random_state=RANDOM_STATE,
    )
    print("\n[4] Division stratifiée 70 % / 15 % / 15 % :")
    print(f"    Train : {len(train_idx):,} observations ({len(train_idx)/len(df)*100:.2f} %)")
    print(f"    Val   : {len(val_idx):,} observations ({len(val_idx)/len(df)*100:.2f} %)")
    print(f"    Test  : {len(test_idx):,} observations ({len(test_idx)/len(df)*100:.2f} %)")

    # Vérification de la stratification par classe
    print("\n    Vérification de la distribution des classes (%) :")
    strat_table = {}
    for split_name, idx in [("Train", train_idx), ("Val", val_idx), ("Test", test_idx)]:
        counts = np.bincount(y_encoded[idx], minlength=len(label_encoder.classes_))
        strat_table[split_name] = np.round(counts / len(idx) * 100, 3)
    strat_df = pd.DataFrame(strat_table, index=label_encoder.classes_)
    print(strat_df.to_string())

    # 5. Standardisation des variables numériques UNIQUEMENT sur X_train
    X_num_train = X_df.iloc[train_idx][NUMERIC_FEATURES].values
    X_num_val = X_df.iloc[val_idx][NUMERIC_FEATURES].values
    X_num_test = X_df.iloc[test_idx][NUMERIC_FEATURES].values

    scaler = TabularStandardScaler(feature_names=NUMERIC_FEATURES)
    X_num_train_s = scaler.fit_transform(X_num_train)
    X_num_val_s = scaler.transform(X_num_val)
    X_num_test_s = scaler.transform(X_num_test)

    X_bin_train = X_df.iloc[train_idx][BINARY_FEATURES].values.astype(np.float32)
    X_bin_val = X_df.iloc[val_idx][BINARY_FEATURES].values.astype(np.float32)
    X_bin_test = X_df.iloc[test_idx][BINARY_FEATURES].values.astype(np.float32)

    X_train = np.hstack([X_num_train_s, X_bin_train]).astype(np.float32)
    X_val = np.hstack([X_num_val_s, X_bin_val]).astype(np.float32)
    X_test = np.hstack([X_num_test_s, X_bin_test]).astype(np.float32)

    y_train = y_encoded[train_idx]
    y_val = y_encoded[val_idx]
    y_test = y_encoded[test_idx]

    print("\n[5] Paramètres du StandardScaler appris sur X_train uniquement :")
    scaler_stats = pd.DataFrame({
        "Variable": NUMERIC_FEATURES,
        "Mean_train": np.round(scaler.mean_, 4),
        "Std_train": np.round(scaler.scale_, 4),
        "Mean_after_train": np.round(X_num_train_s.mean(axis=0), 6),
        "Std_after_train": np.round(X_num_train_s.std(axis=0), 6),
        "Mean_after_val": np.round(X_num_val_s.mean(axis=0), 4),
        "Mean_after_test": np.round(X_num_test_s.mean(axis=0), 4),
    })
    print(scaler_stats.to_string(index=False))

    # Vérification absence de NaN / Inf
    for name, arr in [("X_train", X_train), ("X_val", X_val), ("X_test", X_test)]:
        assert not np.isnan(arr).any() and not np.isinf(arr).any(), f"NaN/Inf détecté dans {name}"
    print("\n[6] Vérification intégrité : 0 NaN, 0 Inf dans X_train, X_val, X_test.")

    # 7. Sauvegarde des artefacts de prétraitement et des splits
    # Force le module canonique pour que pickle soit portable quel que soit le point d'entrée
    TabularStandardScaler.__module__ = "src.preprocessing"
    TargetLabelEncoder.__module__ = "src.preprocessing"

    with open(MODELS_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    with open(MODELS_DIR / "label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)

    feature_config = {
        "random_state": RANDOM_STATE,
        "numeric_features": NUMERIC_FEATURES,
        "binary_features": BINARY_FEATURES,
        "all_features": ALL_FEATURES,
        "target_col": TARGET_COL,
        "classes": label_encoder.classes_.tolist(),
        "class_to_idx": label_encoder.class_to_idx_,
        "scaler_mean": {k: float(v) for k, v in zip(NUMERIC_FEATURES, scaler.mean_)},
        "scaler_std": {k: float(v) for k, v in zip(NUMERIC_FEATURES, scaler.scale_)},
        "split_sizes": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
    }
    with open(MODELS_DIR / "feature_config.json", "w", encoding="utf-8") as f:
        json.dump(feature_config, f, indent=2, ensure_ascii=False)

    np.savez_compressed(
        PROCESSED_DIR / "splits.npz",
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )

    print("\n[7] Artefacts sauvegardés :")
    print(f"    - {MODELS_DIR / 'scaler.pkl'}")
    print(f"    - {MODELS_DIR / 'label_encoder.pkl'}")
    print(f"    - {MODELS_DIR / 'feature_config.json'}")
    print(f"    - {PROCESSED_DIR / 'splits.npz'}")

    # Test unitaire rapide de transform_single_input (pour future app Streamlit)
    sample_payload = {
        "Age": 21,
        "Gender": "Female",
        "CGPA": 3.4,
        "Sleep_Duration": 7.0,
        "Study_Hours": 5.0,
        "Social_Media_Hours": 2.5,
        "Physical_Activity": 80,
        "Stress_Level": 4,
        "Depression": False,
    }
    vec = transform_single_input(sample_payload, scaler)
    print(f"\n[8] Test de transformation unitaire (inférence) : shape={vec.shape}, dtype={vec.dtype}")
    print(f"    Vecteur normalisé : {np.round(vec[0], 3)}")


if __name__ == "__main__":
    run_preprocessing()
