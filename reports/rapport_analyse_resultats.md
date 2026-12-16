# Rapport d'Analyse des Résultats – Projet Deep Learning ANN (M2 IABD)

**Auteur :** OBAMA NGUINI Joseph (Master 2 IABD – Session Normale)  
**Titre :** *Student Department Classification using Artificial Neural Networks*  
**Dataset :** `student_lifestyle_100k.csv` (100 000 observations, 11 colonnes)  
**Variable cible :** `Department` (5 classes : `Arts`, `Business`, `Engineering`, `Medical`, `Science`)  
**Reproductibilité :** `RANDOM_STATE = 42` sur l'ensemble du pipeline.

---

## 1. Synthèse de l'Analyse Exploratoire (EDA)

L'exploration statistique complète (`src/eda.py`, `notebooks/01_data_exploration.ipynb`) a mis en évidence les caractéristiques suivantes :

1. **Intégrité parfaite des données** : 100 000 lignes, **0 valeur manquante**, **0 doublon** (ni strict, ni sur `Student_ID`, ni hors identifiant).
2. **Audit de `Student_ID` (Data Leakage)** : identifiant strictement monotone (`1001..101000`), distribué uniformément entre les 5 départements (moyenne $\approx 51\,000$, écart-type $\approx 28\,870$). Il a été **supprimé** des variables explicatives afin d'éviter toute mémorisation artificielle.
3. **Équilibre parfait de la cible** : `Science` (20,07 %), `Engineering` (20,06 %), `Arts` (20,00 %), `Medical` (19,96 %), `Business` (19,91 %). La référence aléatoire (baseline) est donc de **20,00 %** d'accuracy et $\ln(5) \approx 1{,}60944$ en entropie croisée.
4. **Valeurs extrêmes (IQR)** : moins de 0,5 % par variable (`Sleep_Duration` 0,37 %, `Study_Hours` 0,43 %, `Social_Media_Hours` 0,33 %, `Stress_Level` 0,48 %), toutes réalistes sur le plan métier → conservées sans suppression arbitraire.
5. **Structure statistique clé (pouvoir prédictif)** :
   - Les variables de style de vie présentent entre elles des corrélations cohérentes (`Physical_Activity` vs `Stress_Level` : $r = -0{,}297$ ; `Sleep_Duration` vs `Stress_Level` : $r = -0{,}281$ ; `CGPA` vs `Depression` : $r = -0{,}179$).
   - En revanche, vis-à-vis de la cible `Department`, les moyennes par classe sont quasi identiques, les tests du $\chi^2$ sont non significatifs (`Gender` : $p = 0{,}495$ ; `Depression` : $p = 0{,}901$), 6 tests ANOVA sur 7 ont $p > 0{,}27$, et l'**information mutuelle** (qui détecte aussi les dépendances non linéaires) est **$< 0{,}0003\text{ nat}$** pour toutes les variables.

---

## 2. Prétraitement sans Data Leakage

Implémenté dans `src/preprocessing.py` (`notebooks/02_preprocessing.ipynb`) :
- **Découpage stratifié** effectué **avant** toute transformation : **70 001 Train (70 %)** / **15 001 Validation (15 %)** / **14 998 Test (15 %)**.
- **Encodages** : `Gender` → `Gender_Male` (0/1), `Depression` → `Depression_True` (0/1), `Department` → entiers `0..4` (`models/label_encoder.pkl`).
- **Standardisation** : `StandardScaler` ($z = (x - \mu)/\sigma$) appris **uniquement sur `X_train`**, puis appliqué à `X_val` et `X_test` (`models/scaler.pkl`). Vérification : moyenne = `0.0000` et écart-type = `1.0000` sur le Train, proches de 0 sur Val/Test sans être nulles (preuve d'absence de data leakage).

---

## 3. Comparaison Expérimentale des 6 Architectures ANN

Six configurations ANN ont été entraînées avec `EarlyStopping` (`patience=5`, `restore_best_weights=True`), `ReduceLROnPlateau` (`factor=0.5`, `patience=2`) et `ModelCheckpoint` (`src/train.py`, `notebooks/03_ann_training.ipynb`) :

| Modèle | Architecture | Optimiseur | Paramètres | Époques | Temps (s) | Train Acc | Val Loss | Val Acc | Val F1 (macro) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M3_ANN_Dropout** *(retenu)* | `128-Drop(0.3)->64-Drop(0.2)->32->5` | Adam `1e-3` | 11 781 | 9 | 10,83 | 20,19 % | **1,60946** | **20,12 %** | 12,28 % |
| M2_ANN_Profond | `256->128->64->32->5` | Adam `1e-3` | 45 957 | 6 | 7,47 | 20,81 % | 1,60948 | 19,83 % | 17,40 % |
| M4_ANN_L1L2 | `128->64->32->5` (`L1=1e-5, L2=1e-4`) | Adam `1e-3` | 11 781 | 27 | 30,50 | 20,84 % | 1,61004 | 19,77 % | 17,86 % |
| M5_ANN_BatchNorm | `128-BN-Drop->64-BN-Drop->32-BN->5` | Adam `1e-3` | 12 453 | 20 | 38,71 | 21,87 % | 1,61079 | 19,57 % | 19,44 % |
| M1_ANN_Simple | `64->32->5` | Adam `1e-3` | 2 885 | 9 | 8,18 | 21,64 % | 1,61097 | 19,86 % | 19,24 % |
| M6_ANN_RMSprop_ELU | `96-BN-ELU-Drop->48-BN-ELU-Drop->5` (L2) | RMSprop `5e-4` | 6 293 | 30 | 29,38 | 21,07 % | 1,61267 | 19,90 % | 19,45 % |

### Analyse de l'overfitting et de la sélection
- Le critère de sélection retenu est la **capacité de généralisation sur l'ensemble de validation** (`val_loss`), et non l'accuracy d'entraînement.
- Les modèles moins contraints (`M1_ANN_Simple`, `M5_ANN_BatchNorm`) montent à `21,6–21,9 %` sur le Train mais redescendent sous `19,9 %` en Validation (début de mémorisation du bruit).
- **`M3_ANN_Dropout`** contrôle le mieux ce phénomène : son écart Train/Validation est minimal (`20,19 %` vs `20,12 %`), sa `val_loss` (`1,60946`) est la plus faible des 6 modèles et sa `val_accuracy` (`20,12 %`) est la plus élevée. Il a donc été sauvegardé dans `models/best_model.keras`.

---

## 4. Évaluation Finale sur le Jeu de Test (14 998 observations)

L'évaluation finale de **`M3_ANN_Dropout`** sur le jeu de test (`src/evaluate.py`, `notebooks/04_model_evaluation.ipynb`) confirme la stabilité du modèle :

- **Test Loss** : `1,60945` (quasiment identique à la validation : `1,60946`)
- **Test Accuracy** : **20,00 %**
- **Precision (macro)** : **19,47 %**
- **Recall (macro)** : **19,93 %**
- **F1-score (macro)** : **11,91 %** | **F1-score (weighted)** : **11,94 %**
- **Confiance moyenne (max Softmax)** : **20,20 %** (probabilités parfaitement calibrées)

### Analyse des erreurs et interprétation académique
1. **Validation empirique de l'hypothèse issue de l'EDA** : même en augmentant la capacité du réseau (jusqu'à 45 957 paramètres sur `M2_ANN_Profond`), en variant les activations (`ReLU`, `ELU`), les optimiseurs (`Adam`, `RMSprop`) et les régularisations (`Dropout`, `L1/L2`, `BatchNormalization`), aucun ANN ne dépasse significativement la borne de Bayes ($\approx 20\,\%$, loss $\approx \ln(5) = 1{,}60944$). Cela confirme que la cible `Department` dans `student_lifestyle_100k.csv` est statistiquement quasi indépendante des 9 variables de style de vie disponibles.
2. **Effet de la légère asymétrie de fréquence** : `Science` étant très légèrement la classe la plus fréquente du jeu d'entraînement (`20,07 %`), un classifieur bien calibré dont les probabilités oscillent entre `19,8 %` et `20,4 %` prédit plus souvent `Science` (11 324 fois sur Test) et `Engineering` (3 009 fois), d'où un F1-macro (`11,91 %`) inférieur à l'accuracy (`20,00 %`).
3. **Recommandation métier** : pour résoudre réellement la prédiction d'orientation académique, il faudrait enrichir le jeu de données avec des variables académiques discriminantes (notes par discipline : mathématiques, physique, biologie, littérature, gestion ; options de spécialité ; centres d'intérêt).
