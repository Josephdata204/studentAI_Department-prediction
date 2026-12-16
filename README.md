# StudentAI – Department Prediction System (M2 IABD)

**Auteur :** OBAMA NGUINI Joseph — Master 2 Intelligence Artificielle et Big Data (M2 IABD)  
Projet académique de **Deep Learning (Artificial Neural Networks – ANN)** portant sur la classification multiclasse du département universitaire d'un étudiant à partir du jeu de données `student_lifestyle_100k.csv` (**100 000 observations**, **5 classes équilibrées** : `Arts`, `Business`, `Engineering`, `Medical`, `Science`).

---

## 1. Architecture du projet

```text
student_department_prediction/
│
├── data/
│   ├── student_lifestyle_100k.csv      # Dataset brut (100 000 x 11)
│   └── processed/
│       └── splits.npz                  # Splits stratifiés 70% / 15% / 15% (float32)
│
├── notebooks/
│   ├── 01_data_exploration.ipynb       # Phase 1 : EDA complète
│   ├── 02_preprocessing.ipynb          # Phase 2 : Prétraitement sans data leakage
│   ├── 03_ann_training.ipynb           # Phases 3 & 4 : 6 architectures ANN + comparaison
│   └── 04_model_evaluation.ipynb       # Phase 5 : Évaluation finale sur Test
│
├── models/
│   ├── best_model.keras                # Meilleur modèle ANN sauvegardé (M3_ANN_Dropout)
│   ├── scaler.pkl                      # StandardScaler appris sur X_train uniquement
│   ├── label_encoder.pkl               # LabelEncoder de la variable cible Department
│   ├── feature_config.json             # Configuration des colonnes et paramètres
│   └── checkpoints/                    # Checkpoints des 6 modèles expérimentés
│
├── src/
│   ├── eda.py                          # Script EDA + génération des 6 figures
│   ├── preprocessing.py                # Pipeline de prétraitement et inférence unitaire
│   ├── keras_env.py                    # Configuration portable Keras 3 (TF / fallback PyTorch)
│   ├── metrics_utils.py                # Métriques multiclasses (Accuracy, F1, matrice confusion)
│   ├── train.py                        # Entraînement et comparaison des 6 ANN
│   ├── evaluate.py                     # Évaluation finale sur Test + graphiques
│   └── predict.py                      # Module d'inférence pour Streamlit et CLI
│
├── app/
│   └── streamlit_app.py                # Application Streamlit 5 pages (StudentAI)
│
├── reports/
│   ├── rapport_analyse_resultats.md    # Rapport académique complet d'analyse
│   ├── model_comparison.csv            # Tableau comparatif des 6 modèles
│   ├── model_comparison.json           # Détails comparatifs structurés
│   ├── evaluation_results.json         # Métriques complètes sur Test
│   ├── training_histories.json         # Historiques d'entraînement (train/val)
│   └── figures/                        # 9 figures haute résolution (01 à 09)
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 2. Installation

### Prérequis
- Python 3.10+ (testé avec Python 3.13)

### Création de l'environnement virtuel et installation des dépendances

```powershell
cd student_department_prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note Windows (Smart App Control) :** Le module `src/keras_env.py` utilise TensorFlow/Keras par défaut. Si la stratégie de contrôle d'application Windows bloque une DLL TensorFlow locale (`_pywrap_determinism.pyd`), il bascule automatiquement sur **Keras 3** avec le backend PyTorch (`KERAS_BACKEND=torch`), tout en sauvegardant le modèle au format natif **`.keras`**, 100 % portable et rechargeable directement avec `tensorflow.keras.models.load_model()` sur Google Colab, Linux ou Streamlit Community Cloud.

---

## 3. Exécution du pipeline complet (reproductible, `seed = 42`)

```powershell
# Phase 1 : Analyse exploratoire + 6 graphiques dans reports/figures/
python -m src.eda

# Phase 2 : Prétraitement stratifié 70/15/15 sans data leakage + sauvegarde des artefacts
python -c "from src.preprocessing import run_preprocessing; run_preprocessing()"

# Phases 3 & 4 : Entraînement et comparaison des 6 architectures ANN
python -m src.train

# Phase 5 : Évaluation finale sur le jeu de test + courbes et matrice de confusion
python -m src.evaluate

# Test d'inférence unitaire
python -m src.predict
```

---

## 4. Lancement de l'application Streamlit

```powershell
streamlit run app/streamlit_app.py
```

L'application **StudentAI – Department Prediction System** s'ouvre sur `http://localhost:8501` et propose **5 pages** :
1. **🏠 Accueil** : présentation du projet, KPIs, description du dataset et fonctionnement du pipeline.
2. **📊 Exploration des données** : aperçu interactif, statistiques descriptives, distribution des classes, histogrammes/boxplots et heatmap de corrélation.
3. **🧠 Performance du modèle** : architecture du meilleur ANN (`M3_ANN_Dropout`), métriques sur Test, matrice de confusion interactive, courbes d'apprentissage et tableau comparatif des 6 modèles.
4. **🔮 Prédiction** : formulaire complet (9 variables), inférence temps réel et graphique des probabilités Softmax.
5. **ℹ️ À propos** : contexte M2 IABD, stack technique, limites scientifiques et perspectives.
