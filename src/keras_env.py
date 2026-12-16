"""
Configuration portable de Keras 3 (TensorFlow en priorité, fallback automatique
sur backend PyTorch si Windows Application Control bloque une DLL TensorFlow locale).

Les modèles sauvegardés au format `.keras` (Keras 3) sont 100 % indépendants du backend
et directement rechargeables avec `tensorflow.keras.models.load_model(...)` sur
Google Colab, Linux, macOS, Streamlit Community Cloud ou Windows standard.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def _ensure_system_site_packages() -> None:
    """Rend visible le site-packages système Python 3.13 (si torch y est installé)."""
    candidates = [
        Path(sys.base_prefix) / "Lib" / "site-packages",
        Path(r"C:\Users\HP\AppData\Local\Programs\Python\Python313\Lib\site-packages"),
    ]
    for path in candidates:
        if path.exists() and str(path) not in sys.path:
            sys.path.append(str(path))


def get_keras():
    """Importe et retourne le module `keras` avec le meilleur backend disponible."""
    if os.environ.get("KERAS_BACKEND") not in ("torch", "jax", "numpy"):
        try:
            import tensorflow as tf  # noqa: F401
            os.environ["KERAS_BACKEND"] = "tensorflow"
            import keras
            return keras
        except Exception:
            _ensure_system_site_packages()
            os.environ["KERAS_BACKEND"] = "torch"

    _ensure_system_site_packages()
    import keras
    return keras
