"""
Phase 1 - Analyse Exploratoire des Données (EDA)
Projet : Student Department Classification using Artificial Neural Networks
Dataset : student_lifestyle_100k.csv
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Configuration visuelle et reproductibilité
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "student_lifestyle_100k.csv"
FIG_DIR = BASE_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def run_eda() -> None:
    print("=" * 80)
    print("PHASE 1 : EXPLORATION ET COMPRÉHENSION DES DONNÉES (EDA)")
    print("=" * 80)

    # 1. Chargement
    df = pd.read_csv(DATA_PATH)
    print(f"\n[1] DIMENSIONS DU DATASET : {df.shape[0]:,} lignes x {df.shape[1]} colonnes")

    print("\n[2] PREMIÈRES OBSERVATIONS (head) :")
    print(df.head(5).to_string())

    print("\n[3] DERNIÈRES OBSERVATIONS (tail) :")
    print(df.tail(5).to_string())

    print("\n[4] TYPES DE VARIABLES ET MÉMOIRE :")
    info_df = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "non_null": df.notnull().sum(),
        "null_count": df.isnull().sum(),
        "null_pct": (df.isnull().mean() * 100).round(4),
        "n_unique": df.nunique(),
    })
    print(info_df.to_string())
    print(f"Mémoire utilisée : {df.memory_usage(deep=True).sum() / (1024**2):.2f} Mo")

    # 5. Doublons
    dup_all = int(df.duplicated().sum())
    dup_id = int(df["Student_ID"].duplicated().sum())
    feature_cols_no_id = [c for c in df.columns if c != "Student_ID"]
    dup_no_id = int(df.duplicated(subset=feature_cols_no_id).sum())
    print("\n[5] ANALYSE DES DOUBLONS :")
    print(f"  - Lignes strictement dupliquées : {dup_all}")
    print(f"  - Student_ID dupliqués          : {dup_id}")
    print(f"  - Lignes identiques hors ID     : {dup_no_id}")

    # Vérification de Student_ID (monotonie / corrélation avec la cible -> data leakage)
    print("\n[5b] ANALYSE DE Student_ID (RISQUE DE DATA LEAKAGE) :")
    print(f"  - Min: {df['Student_ID'].min()}, Max: {df['Student_ID'].max()}, Monotone croissant: {df['Student_ID'].is_monotonic_increasing}")
    id_by_dept = df.groupby("Department")["Student_ID"].agg(["count", "mean", "std", "min", "max"])
    print(id_by_dept.to_string())

    # 6. Statistiques descriptives numériques
    num_cols = [
        "Age",
        "CGPA",
        "Sleep_Duration",
        "Study_Hours",
        "Social_Media_Hours",
        "Physical_Activity",
        "Stress_Level",
    ]
    cat_cols = ["Gender", "Depression"]
    target_col = "Department"

    print("\n[6] STATISTIQUES DESCRIPTIVES (VARIABLES NUMÉRIQUES) :")
    desc = df[num_cols].describe().T
    desc["skewness"] = df[num_cols].skew()
    desc["kurtosis"] = df[num_cols].kurtosis()
    print(desc.round(4).to_string())

    # 7. Valeurs aberrantes (IQR)
    print("\n[7] ANALYSE DES VALEURS ABERRANTES (MÉTHODE IQR = 1.5 * IQR) :")
    outlier_rows = []
    for col in num_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_low = int((df[col] < lower).sum())
        n_high = int((df[col] > upper).sum())
        n_tot = n_low + n_high
        outlier_rows.append({
            "variable": col,
            "Q1": round(q1, 3),
            "Q3": round(q3, 3),
            "IQR": round(iqr, 3),
            "borne_inf": round(lower, 3),
            "borne_sup": round(upper, 3),
            "outliers_inf": n_low,
            "outliers_sup": n_high,
            "total_outliers": n_tot,
            "pct_outliers": round(n_tot / len(df) * 100, 3),
        })
    outlier_df = pd.DataFrame(outlier_rows)
    print(outlier_df.to_string(index=False))

    # 8. Distribution de la variable cible
    print("\n[8] DISTRIBUTION DE LA VARIABLE CIBLE (Department) :")
    target_counts = df[target_col].value_counts()
    target_pct = (df[target_col].value_counts(normalize=True) * 100).round(3)
    target_summary = pd.DataFrame({"Effectif": target_counts, "Pourcentage (%)": target_pct})
    print(target_summary.to_string())

    # 9. Variables catégorielles et tableaux croisés
    print("\n[9] VARIABLES CATÉGORIELLES ET TESTS CHI-2 AVEC Department :")
    for col in cat_cols:
        print(f"\n  --- {col} ---")
        vc = df[col].value_counts()
        vp = (df[col].value_counts(normalize=True) * 100).round(3)
        print(pd.DataFrame({"Effectif": vc, "Pourcentage (%)": vp}).to_string())
        ct = pd.crosstab(df[col], df[target_col])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        print(f"  Tableau croisé ({col} x Department) :")
        print(ct.to_string())
        print(f"  Chi2 = {chi2:.4f}, ddl = {dof}, p-value = {p_val:.6f}")

    # 10. Comparaison des variables numériques par département + ANOVA F-test
    print("\n[10] MOYENNES DES VARIABLES NUMÉRIQUES PAR DÉPARTEMENT + TEST ANOVA :")
    dept_means = df.groupby(target_col)[num_cols].mean().round(4)
    print(dept_means.to_string())

    print("\n  --- Test ANOVA (F-stat et p-value) par variable numérique ---")
    anova_rows = []
    groups = [g for _, g in df.groupby(target_col)]
    for col in num_cols:
        f_stat, p_val = stats.f_oneway(*(g[col].values for g in groups))
        anova_rows.append({"variable": col, "F_stat": round(f_stat, 4), "p_value": round(p_val, 6)})
    print(pd.DataFrame(anova_rows).to_string(index=False))

    # 11. Corrélations (Pearson) et Information Mutuelle avec la cible
    print("\n[11] MATRICE DE CORRÉLATION (PEARSON) :")
    df_corr = df[num_cols].copy()
    df_corr["Gender_Male"] = (df["Gender"] == "Male").astype(int)
    df_corr["Depression_True"] = df["Depression"].astype(int)
    corr_matrix = df_corr.corr()
    print(corr_matrix.round(4).to_string())

    # Information mutuelle discrétisée (entropie de Shannon : I(X; Y) = H(X) + H(Y) - H(X, Y))
    print("\n[11b] INFORMATION MUTUELLE AVEC Department (100 000 observations) :")
    y_codes = pd.Categorical(df[target_col]).codes
    mi_rows = []
    for col in df_corr.columns:
        x_vals = df_corr[col]
        if x_vals.nunique() > 15:
            x_bins = pd.qcut(x_vals, q=10, duplicates="drop").cat.codes.values
        else:
            x_bins = pd.Categorical(x_vals).codes
        joint = pd.crosstab(x_bins, y_codes).values.astype(float)
        p_xy = joint / joint.sum()
        p_x = p_xy.sum(axis=1, keepdims=True)
        p_y = p_xy.sum(axis=0, keepdims=True)
        mask = p_xy > 0
        mi = float(np.sum(p_xy[mask] * np.log(p_xy[mask] / (p_x @ p_y)[mask])))
        mi_rows.append({"variable": col, "mutual_info_nats": mi})
    mi_df = pd.DataFrame(mi_rows).sort_values("mutual_info_nats", ascending=False)
    print(mi_df.round(6).to_string(index=False))

    # 12. Génération des visualisations
    print("\n[12] GÉNÉRATION DES GRAPHIQUES DANS reports/figures/ ...")

    # Fig 1 : Distribution de Department
    fig, ax = plt.subplots(figsize=(8, 5))
    order = df[target_col].value_counts().index
    sns.countplot(data=df, x=target_col, order=order, hue=target_col, legend=False, ax=ax)
    ax.set_title("Distribution de la variable cible (Department)")
    ax.set_xlabel("Département")
    ax.set_ylabel("Nombre d'étudiants")
    for p in ax.patches:
        h = int(p.get_height())
        ax.annotate(
            f"{h:,}\n({h/len(df)*100:.2f}%)",
            (p.get_x() + p.get_width() / 2.0, h),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, target_counts.max() * 1.15)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_target_distribution.png")
    plt.close(fig)

    # Fig 2 : Histogrammes des variables numériques
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        sns.histplot(df[col], bins=30, kde=False, ax=axes[i], color="#2b7bba")
        axes[i].set_title(f"Distribution de {col}")
    for j in range(len(num_cols), len(axes)):
        axes[j].axis("off")
    plt.suptitle("Histogrammes des variables numériques", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_numeric_histograms.png")
    plt.close(fig)

    # Fig 3 : Boxplots des variables numériques
    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        sns.boxplot(x=df[col], ax=axes[i], color="#66c2a5")
        axes[i].set_title(f"Boxplot de {col}")
    for j in range(len(num_cols), len(axes)):
        axes[j].axis("off")
    plt.suptitle("Détection visuelle des valeurs aberrantes (Boxplots)", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_numeric_boxplots.png")
    plt.close(fig)

    # Fig 4 : Countplots des variables catégorielles par département
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.countplot(data=df, x=target_col, hue="Gender", order=order, ax=axes[0])
    axes[0].set_title("Répartition de Gender par Department")
    axes[0].set_xlabel("Département")
    axes[0].set_ylabel("Effectif")

    sns.countplot(data=df, x=target_col, hue="Depression", order=order, ax=axes[1])
    axes[1].set_title("Répartition de Depression par Department")
    axes[1].set_xlabel("Département")
    axes[1].set_ylabel("Effectif")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_categorical_countplots.png")
    plt.close(fig)

    # Fig 5 : Heatmap de corrélation
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
    )
    ax.set_title("Matrice de corrélation de Pearson")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "05_correlation_heatmap.png")
    plt.close(fig)

    # Fig 6 : Comparaison des variables numériques selon les départements
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        sns.boxplot(data=df, x=target_col, y=col, order=order, hue=target_col, legend=False, ax=axes[i])
        axes[i].set_title(f"{col} par Department")
        axes[i].set_xlabel("")
        axes[i].tick_params(axis="x", rotation=20)
    for j in range(len(num_cols), len(axes)):
        axes[j].axis("off")
    plt.suptitle("Comparaison des variables numériques selon les départements", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "06_numeric_by_department.png")
    plt.close(fig)

    print("Graphiques enregistrés avec succès :")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  - {p.name}")


if __name__ == "__main__":
    run_eda()
