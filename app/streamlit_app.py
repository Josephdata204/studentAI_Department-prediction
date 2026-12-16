"""
StudentAI – Department Prediction System
Application Streamlit moderne et interactive (5 pages) pour la classification
multiclasse du département d'un étudiant par Réseau de Neurones Artificiels (ANN).

Projet académique – Master 2 Intelligence Artificielle et Big Data (M2 IABD)
Auteur : OBAMA NGUINI Joseph
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_PATH = PROJECT_ROOT / "data" / "student_lifestyle_100k.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

NUM_COLS = [
    "Age",
    "CGPA",
    "Sleep_Duration",
    "Study_Hours",
    "Social_Media_Hours",
    "Physical_Activity",
    "Stress_Level",
]

PRESET_PROFILES = {
    "Personnalisé": None,
    "Équilibré": {
        "Age": 21,
        "Gender": "Female",
        "CGPA": 3.25,
        "Sleep_Duration": 7.5,
        "Study_Hours": 4.8,
        "Social_Media_Hours": 2.8,
        "Physical_Activity": 90,
        "Stress_Level": 3,
        "Depression": False,
    },
    "Intensif & stressé": {
        "Age": 23,
        "Gender": "Male",
        "CGPA": 3.70,
        "Sleep_Duration": 5.0,
        "Study_Hours": 9.2,
        "Social_Media_Hours": 1.2,
        "Physical_Activity": 25,
        "Stress_Level": 8,
        "Depression": True,
    },
    "Sportif & reposé": {
        "Age": 19,
        "Gender": "Male",
        "CGPA": 2.95,
        "Sleep_Duration": 8.5,
        "Study_Hours": 3.5,
        "Social_Media_Hours": 3.0,
        "Physical_Activity": 135,
        "Stress_Level": 2,
        "Depression": False,
    },
}

st.set_page_config(
    page_title="StudentAI – Department Prediction System",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Accueil"


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data(show_spinner=False)
def load_reports():
    with open(REPORTS_DIR / "model_comparison.json", "r", encoding="utf-8") as f:
        comp = json.load(f)
    with open(REPORTS_DIR / "evaluation_results.json", "r", encoding="utf-8") as f:
        eval_res = json.load(f)
    with open(REPORTS_DIR / "training_histories.json", "r", encoding="utf-8") as f:
        histories = json.load(f)
    with open(MODELS_DIR / "feature_config.json", "r", encoding="utf-8") as f:
        feat_cfg = json.load(f)
    return comp, eval_res, histories, feat_cfg


@st.cache_resource(show_spinner="Chargement du modèle ANN...")
def get_model_bundle():
    from src.predict import load_artifacts
    return load_artifacts()


def render_sidebar() -> str:
    st.sidebar.title("StudentAI", anchor=False)
    st.sidebar.caption("Department Prediction System · M2 IABD")

    nav_options = {
        "Accueil": ":material/home: Accueil",
        "Exploration": ":material/analytics: Exploration des données",
        "Performance": ":material/psychology: Performance du modèle",
        "Prédiction": ":material/auto_awesome: Prédiction",
        "À propos": ":material/info: À propos",
    }
    keys = list(nav_options.keys())
    current_idx = keys.index(st.session_state["active_page"])

    chosen = st.sidebar.radio(
        "Navigation principale",
        options=keys,
        index=current_idx,
        format_func=lambda k: nav_options[k],
        label_visibility="collapsed",
        key="nav_radio",
    )
    st.session_state["active_page"] = chosen

    st.sidebar.space("small")
    with st.sidebar.container(border=True):
        st.caption("Modèle actif")
        st.markdown("**M3_ANN_Dropout** (`best_model.keras`)")
        st.markdown(":blue-badge[TensorFlow / Keras 3] :green-badge[5 classes]")
        st.caption("Dataset : `student_lifestyle_100k.csv` (100 000 lignes)")

    return chosen


def page_accueil(df: pd.DataFrame, comp: dict, eval_res: dict) -> None:
    st.title("StudentAI – Department prediction system", anchor=False)
    st.caption(
        "Classification multiclasse de départements universitaires par Réseau de Neurones Artificiels (ANN) · Master 2 IABD"
    )

    with st.container(horizontal=True):
        st.badge("TensorFlow / Keras 3", icon=":material/memory:", color="blue")
        st.badge("100 000 étudiants", icon=":material/groups:", color="green")
        st.badge("5 classes équilibrées", icon=":material/balance:", color="violet")
        st.badge("Zéro data leakage", icon=":material/verified_user:", color="orange")

    st.space("small")

    # Cartes KPI bordées uniformes
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Observations",
        f"{len(df):,}",
        delta="0 valeur manquante",
        delta_color="normal",
        border=True,
    )
    k2.metric(
        "Départements cibles",
        "5 classes",
        delta="~20 % par classe",
        delta_color="off",
        border=True,
    )
    k3.metric(
        "Architectures ANN",
        f"{len(comp['models'])} modèles",
        delta="Meilleur : M3_ANN_Dropout",
        delta_color="off",
        border=True,
    )
    k4.metric(
        "Test loss (Test acc)",
        f"{eval_res['test_loss']:.5f}",
        delta=f"Accuracy : {eval_res['accuracy']*100:.2f} %",
        delta_color="off",
        border=True,
    )

    st.space("small")

    # Actions rapides
    with st.container(horizontal=True):
        if st.button(
            "Lancer une prédiction",
            icon=":material/auto_awesome:",
            type="primary",
            key="home_go_pred",
        ):
            st.session_state["active_page"] = "Prédiction"
            st.rerun()
        if st.button(
            "Explorer le dataset",
            icon=":material/analytics:",
            key="home_go_eda",
        ):
            st.session_state["active_page"] = "Exploration"
            st.rerun()
        if st.button(
            "Comparer les 6 modèles ANN",
            icon=":material/psychology:",
            key="home_go_perf",
        ):
            st.session_state["active_page"] = "Performance"
            st.rerun()

    st.space("small")

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True, height="stretch"):
            st.subheader("Objectif & jeu de données", icon=":material/database:")
            st.markdown(
                "Ce projet de **Master 2 Intelligence Artificielle et Big Data** conçoit, optimise et "
                "évalue un réseau de neurones artificiels (ANN) pour prédire le département universitaire "
                "d'un étudiant (**Arts, Business, Engineering, Medical, Science**).\n\n"
                "- **Variables explicatives (9)** : `Age`, `Gender`, `CGPA`, `Sleep_Duration`, "
                "`Study_Hours`, `Social_Media_Hours`, `Physical_Activity`, `Stress_Level`, `Depression`\n"
                "- **Variable exclue** : `Student_ID` (identifiant séquentiel sans lien métier)\n"
                "- **Split stratifié** : **70 % Train** (70 001) · **15 % Validation** (15 001) · **15 % Test** (14 998)"
            )

    with col_right:
        with st.container(border=True, height="stretch"):
            st.subheader("Pipeline de prédiction", icon=":material/account_tree:")
            st.markdown(
                "1. **Saisie ou import CSV** : profil étudiant complet sur 9 critères.\n"
                "2. **Prétraitement reproductible** : encodage binaire (`Gender`, `Depression`) et "
                "`StandardScaler` appris **uniquement sur `X_train`** (`models/scaler.pkl`).\n"
                "3. **Inférence ANN (`best_model.keras`)** : réseau `128 → Dropout(0.3) → 64 → Dropout(0.2) → 32 → Softmax(5)`.\n"
                "4. **Restitution visuelle** : département prédit, distribution Softmax et profil radar comparatif."
            )

    st.subheader("Stack technique", icon=":material/build:")
    t1, t2, t3, t4, t5 = st.columns(5)
    for col, title, desc in [
        (t1, "TensorFlow / Keras 3", "Modélisation ANN, callbacks & format `.keras`"),
        (t2, "Pandas & NumPy", "EDA, métriques et prétraitement sans leakage"),
        (t3, "SciPy & Stats", "ANOVA, Chi-2 et information mutuelle"),
        (t4, "Plotly", "Visualisations interactives & profils radar"),
        (t5, "Streamlit", "Application web multipage & thème dual-mode"),
    ]:
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            st.caption(desc)


@st.fragment
def exploration_interactive_section(df: pd.DataFrame) -> None:
    """Fragment interactif pour filtrer et visualiser le dataset sans recharger toute la page."""
    with st.container(border=True):
        st.subheader("Filtres interactifs", icon=":material/filter_list:")
        all_depts = sorted(df["Department"].unique().tolist())

        f1, f2, f3 = st.columns([2, 1, 1])
        with f1:
            selected_depts = st.pills(
                "Départements",
                options=all_depts,
                default=all_depts,
                selection_mode="multi",
                key="eda_dept_pills",
            )
        with f2:
            gender_filter = st.segmented_control(
                "Genre",
                options=["Tous", "Female", "Male"],
                default="Tous",
                key="eda_gender_seg",
            )
        with f3:
            dep_filter = st.segmented_control(
                "Dépression",
                options=["Tous", "Non", "Oui"],
                default="Tous",
                key="eda_dep_seg",
            )

        cgpa_range = st.slider(
            "Plage de CGPA",
            min_value=float(df["CGPA"].min()),
            max_value=float(df["CGPA"].max()),
            value=(float(df["CGPA"].min()), float(df["CGPA"].max())),
            step=0.05,
            key="eda_cgpa_slider",
        )

    if not selected_depts:
        st.warning("Sélectionnez au moins un département pour afficher les analyses.", icon=":material/warning:")
        return

    mask = (
        df["Department"].isin(selected_depts)
        & df["CGPA"].between(cgpa_range[0], cgpa_range[1])
    )
    if gender_filter and gender_filter != "Tous":
        mask &= df["Gender"] == gender_filter
    if dep_filter == "Oui":
        mask &= df["Depression"] == True  # noqa: E712
    elif dep_filter == "Non":
        mask &= df["Depression"] == False  # noqa: E712

    filtered = df[mask]

    # KPIs dynamiques sur le sous-ensemble filtré
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Étudiants filtrés", f"{len(filtered):,}", delta=f"{len(filtered)/len(df)*100:.1f} % du total", delta_color="off", border=True)
    m2.metric("CGPA moyen", f"{filtered['CGPA'].mean():.2f}" if len(filtered) else "—", border=True)
    m3.metric("Stress moyen", f"{filtered['Stress_Level'].mean():.2f} / 10" if len(filtered) else "—", border=True)
    m4.metric(
        "Taux de dépression",
        f"{filtered['Depression'].mean()*100:.1f} %" if len(filtered) else "—",
        border=True,
    )

    if filtered.empty:
        st.info("Aucune observation ne correspond à ces filtres.")
        return

    st.space("small")

    # Distribution des départements + export
    col_d1, col_d2 = st.columns([2, 1])
    dept_counts = filtered["Department"].value_counts().reset_index()
    dept_counts.columns = ["Department", "Effectif"]
    dept_counts["Pourcentage (%)"] = (dept_counts["Effectif"] / len(filtered) * 100).round(2)

    with col_d1:
        fig_dept = px.bar(
            dept_counts,
            x="Department",
            y="Effectif",
            color="Department",
            text="Pourcentage (%)",
            title="Répartition des départements (sous-ensemble filtré)",
        )
        fig_dept.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_dept.update_layout(showlegend=False, yaxis_range=[0, dept_counts["Effectif"].max() * 1.18])
        st.plotly_chart(
            fig_dept,
            width="stretch",
            alt="Distribution équilibrée des effectifs étudiants entre les départements sélectionnés",
        )
    with col_d2:
        st.dataframe(
            dept_counts,
            width="stretch",
            hide_index=True,
            alt="Tableau des effectifs et pourcentages par département",
        )
        sample_csv = filtered.head(500).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Télécharger un extrait (500 lignes CSV)",
            data=sample_csv,
            file_name="student_lifestyle_filtre.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
            key="eda_dl_csv",
        )

    # Analyse univariée et bivariée interactive
    sample_n = min(8000, len(filtered))
    sample_df = filtered.sample(n=sample_n, random_state=42)

    st.subheader("Analyse visuelle interactive des variables", icon=":material/bar_chart:")
    c_var, c_type = st.columns([2, 2], vertical_alignment="bottom")
    with c_var:
        var_choice = st.selectbox("Variable numérique principale", NUM_COLS, index=1, key="eda_var_select")
    with c_type:
        chart_type = st.segmented_control(
            "Type de graphique par département",
            options=["Boxplot", "Violon", "Histogramme empilé"],
            default="Boxplot",
            key="eda_chart_type",
        )

    g1, g2 = st.columns(2)
    with g1:
        fig_hist = px.histogram(
            sample_df,
            x=var_choice,
            nbins=30,
            marginal="box",
            title=f"Distribution de {var_choice} (n = {sample_n:,})",
        )
        st.plotly_chart(
            fig_hist,
            width="stretch",
            alt=f"Distribution statistique de {var_choice} avec boîte à moustaches marginale",
        )
    with g2:
        if chart_type == "Violon":
            fig_cmp = px.violin(
                sample_df,
                x="Department",
                y=var_choice,
                color="Department",
                box=True,
                title=f"{var_choice} par département (violon)",
            )
        elif chart_type == "Histogramme empilé":
            fig_cmp = px.histogram(
                sample_df,
                x=var_choice,
                color="Department",
                barmode="overlay",
                opacity=0.6,
                nbins=25,
                title=f"Superposition de {var_choice} par département",
            )
        else:
            fig_cmp = px.box(
                sample_df,
                x="Department",
                y=var_choice,
                color="Department",
                title=f"{var_choice} par département (boxplot)",
            )
        fig_cmp.update_layout(showlegend=(chart_type == "Histogramme empilé"))
        st.plotly_chart(
            fig_cmp,
            width="stretch",
            alt=f"Comparaison de {var_choice} entre les départements montrant des distributions très proches",
        )

    # Nuage de points bivarié interactif
    st.subheader("Relation entre deux variables (nuage de points)", icon=":material/scatter_plot:")
    s1, s2 = st.columns(2)
    with s1:
        x_var = st.selectbox("Axe X", NUM_COLS, index=5, key="eda_scatter_x")
    with s2:
        y_var = st.selectbox("Axe Y", NUM_COLS, index=6, key="eda_scatter_y")

    scatter_sample = filtered.sample(n=min(2500, len(filtered)), random_state=42)
    fig_sc = px.scatter(
        scatter_sample,
        x=x_var,
        y=y_var,
        color="Department",
        opacity=0.65,
        title=f"{y_var} en fonction de {x_var} (n = {len(scatter_sample):,})",
    )
    st.plotly_chart(
        fig_sc,
        width="stretch",
        alt=f"Nuage de points reliant {x_var} et {y_var} coloré par département",
    )

    with st.expander("Aperçu tabulaire & statistiques descriptives", icon=":material/table_chart:"):
        st.dataframe(
            filtered.head(30),
            width="stretch",
            alt="Extrait des 30 premières lignes filtrées du dataset étudiant",
        )
        st.dataframe(
            filtered[NUM_COLS].describe().T.round(3),
            width="stretch",
            alt="Statistiques descriptives des 7 variables numériques filtrées",
        )


def page_exploration(df: pd.DataFrame) -> None:
    st.title("Exploration interactive des données", anchor=False)
    st.caption("Explorez librement les 100 000 observations de `student_lifestyle_100k.csv` avec filtres temps réel.")

    exploration_interactive_section(df)

    st.subheader("Matrice de corrélation de Pearson", icon=":material/grid_on:")
    corr_df = df[NUM_COLS].copy()
    corr_df["Gender_Male"] = (df["Gender"] == "Male").astype(int)
    corr_df["Depression_True"] = df["Depression"].astype(int)
    corr = corr_df.corr().round(3)

    fig_corr = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Corrélations entre variables explicatives (100 000 observations)",
    )
    st.plotly_chart(
        fig_corr,
        width="stretch",
        alt="Matrice de corrélation mettant en évidence les liens négatifs entre stress, sommeil et activité physique",
    )


@st.fragment
def performance_comparison_charts(comp: dict, histories: dict, best_name: str) -> None:
    model_names = [m["model_name"] for m in comp["models"]]
    selected_models = st.pills(
        "Modèles à comparer sur les courbes d'apprentissage",
        options=model_names,
        default=[best_name, "M1_ANN_Simple", "M5_ANN_BatchNorm"],
        selection_mode="multi",
        key="perf_model_pills",
    )

    if not selected_models:
        st.info("Sélectionnez au moins un modèle ci-dessus pour afficher ses courbes.")
        return

    c1, c2 = st.columns(2)
    with c1:
        fig_loss = go.Figure()
        for name in selected_models:
            h = histories[name]
            ep = list(range(1, len(h["val_loss"]) + 1))
            fig_loss.add_trace(
                go.Scatter(x=ep, y=h["val_loss"], mode="lines+markers", name=f"{name} (Val)")
            )
            fig_loss.add_trace(
                go.Scatter(
                    x=ep,
                    y=h["loss"],
                    mode="lines",
                    line={"dash": "dot"},
                    opacity=0.65,
                    name=f"{name} (Train)",
                )
            )
        fig_loss.add_hline(
            y=float(np.log(5)),
            line_dash="dash",
            line_color="#DC2626",
            annotation_text="Borne théorique ln(5) = 1.6094",
        )
        fig_loss.update_layout(
            title="Évolution de la Loss (Train vs Validation)",
            xaxis_title="Époque",
            yaxis_title="Sparse Categorical Crossentropy",
        )
        st.plotly_chart(
            fig_loss,
            width="stretch",
            alt="Courbes de perte d'entraînement et de validation comparées à la borne théorique ln(5)",
        )

    with c2:
        fig_acc = go.Figure()
        for name in selected_models:
            h = histories[name]
            ep = list(range(1, len(h["val_accuracy"]) + 1))
            fig_acc.add_trace(
                go.Scatter(x=ep, y=h["val_accuracy"], mode="lines+markers", name=f"{name} (Val)")
            )
            fig_acc.add_trace(
                go.Scatter(
                    x=ep,
                    y=h["accuracy"],
                    mode="lines",
                    line={"dash": "dot"},
                    opacity=0.65,
                    name=f"{name} (Train)",
                )
            )
        fig_acc.add_hline(
            y=0.20,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text="Référence aléatoire (20 %)",
        )
        fig_acc.update_layout(
            title="Évolution de l'Accuracy (Train vs Validation)",
            xaxis_title="Époque",
            yaxis_title="Accuracy",
        )
        st.plotly_chart(
            fig_acc,
            width="stretch",
            alt="Courbes d'accuracy d'entraînement et de validation comparées au niveau aléatoire de 20 pour cent",
        )


def page_performance(comp: dict, eval_res: dict, histories: dict) -> None:
    st.title("Performance & analyse scientifique du modèle ANN", anchor=False)
    best_name = eval_res["best_model_name"]
    best_info = next(m for m in comp["models"] if m["model_name"] == best_name)

    st.info(
        f"**Architecture :** `{best_info['architecture']}` · **Optimiseur :** `{best_info['optimizer']}` · "
        f"**Paramètres :** `{best_info['params']:,}` · **Époques retenues :** `{best_info['epochs_run']}`",
        title=f"Meilleur modèle sélectionné sur validation : {best_name}",
        icon=":material/verified:",
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Test accuracy", f"{eval_res['accuracy']*100:.2f} %", border=True)
    m2.metric("Test loss", f"{eval_res['test_loss']:.5f}", border=True)
    m3.metric("Precision (macro)", f"{eval_res['precision_macro']*100:.2f} %", border=True)
    m4.metric("Recall (macro)", f"{eval_res['recall_macro']*100:.2f} %", border=True)
    m5.metric("F1-score (weighted)", f"{eval_res['f1_weighted']*100:.2f} %", border=True)

    st.subheader("Courbes d'apprentissage multi-modèles", icon=":material/show_chart:")
    performance_comparison_charts(comp, histories, best_name)

    col_cm, col_rep = st.columns([1.2, 1])
    with col_cm:
        st.subheader("Matrice de confusion (Test)", icon=":material/grid_view:")
        cm_mode = st.segmented_control(
            "Affichage de la matrice",
            options=["Effectifs", "Pourcentages (%)"],
            default="Effectifs",
            key="perf_cm_mode",
        )
        classes = list(eval_res["per_class"].keys())
        cm = np.array(eval_res["confusion_matrix"], dtype=float)
        if cm_mode == "Pourcentages (%)":
            cm_display = np.round(cm / cm.sum(axis=1, keepdims=True) * 100, 1)
            fmt = ".1f"
            color_label = "%"
        else:
            cm_display = cm.astype(int)
            fmt = "d"
            color_label = "Effectif"

        fig_cm = px.imshow(
            cm_display,
            x=classes,
            y=classes,
            text_auto=fmt,
            color_continuous_scale="Blues",
            labels={"x": "Département prédit", "y": "Département réel", "color": color_label},
            title=f"Matrice de confusion sur Test – {best_name}",
        )
        st.plotly_chart(
            fig_cm,
            width="stretch",
            alt="Matrice de confusion du meilleur modèle sur les 14 998 observations de test",
        )

    with col_rep:
        st.subheader("Rapport par département", icon=":material/fact_check:")
        rep_df = pd.DataFrame(eval_res["per_class"]).T
        rep_df.index.name = "Département"
        st.dataframe(
            rep_df.style.format({"precision": "{:.4f}", "recall": "{:.4f}", "f1_score": "{:.4f}"}),
            width="stretch",
            alt="Précision, rappel, F1-score et support pour chacun des cinq départements",
        )

        st.warning(
            "En théorie de l'information, la perte minimale atteignable sur données nouvelles vaut "
            "$H(Y \\mid X) = H(Y) - I(X; Y)$. Ici, les 5 classes sont équilibrées ($H(Y) = \\ln(5) \\approx 1{,}6094$) "
            "et l'information mutuelle mesurée en EDA est $< 0{,}0003\\text{ nat}$. "
            "**Aucun modèle ne peut atteindre une `val_loss` proche de 0 sans data leakage.** "
            "Forcer `train_loss → 0` provoquerait uniquement un surapprentissage massif (explosion de `val_loss`).",
            title="Pourquoi la loss reste proche de 1,6094 ? (Borne de Bayes)",
            icon=":material/school:",
        )

    st.subheader("Tableau comparatif des 6 architectures ANN", icon=":material/leaderboard:")
    comp_df = pd.DataFrame(comp["models"])
    st.dataframe(
        comp_df[
            [
                "model_name",
                "architecture",
                "optimizer",
                "params",
                "epochs_run",
                "train_time_sec",
                "train_accuracy",
                "val_loss",
                "val_accuracy",
                "val_f1_macro",
            ]
        ],
        width="stretch",
        hide_index=True,
        alt="Comparaison des six architectures ANN sur leurs paramètres, temps et performances de validation",
    )


def build_profile_radar(payload: dict, feat_cfg: dict) -> go.Figure:
    """Compare le profil saisi à la moyenne globale (scores z standardisés)."""
    means = feat_cfg["scaler_mean"]
    stds = feat_cfg["scaler_std"]
    labels = [
        "Âge",
        "CGPA",
        "Sommeil",
        "Étude",
        "Réseaux sociaux",
        "Sport",
        "Stress",
    ]
    z_vals = [
        float((payload[col] - means[col]) / stds[col]) for col in NUM_COLS
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=z_vals + [z_vals[0]],
            theta=labels + [labels[0]],
            fill="toself",
            name="Profil saisi (z-score)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=[0.0] * (len(labels) + 1),
            theta=labels + [labels[0]],
            mode="lines",
            line={"dash": "dash", "color": "#64748B"},
            name="Moyenne dataset (0)",
        )
    )
    fig.update_layout(
        polar={"radialaxis": {"visible": True, "range": [-3, 3]}},
        title="Positionnement du profil (z-scores vs moyenne)",
        showlegend=True,
    )
    return fig


def page_prediction(feat_cfg: dict) -> None:
    st.title("Prédiction du département universitaire", anchor=False)
    st.caption(
        "Testez un profil prédéfini, personnalisez les 9 caractéristiques ou importez un fichier CSV pour prédire en lot."
    )

    preset_choice = st.segmented_control(
        "Charger un profil de démonstration",
        options=list(PRESET_PROFILES.keys()),
        default="Personnalisé",
        key="pred_preset_seg",
    )
    defaults = PRESET_PROFILES.get(preset_choice) or {
        "Age": 21,
        "Gender": "Female",
        "CGPA": 3.10,
        "Sleep_Duration": 7.0,
        "Study_Hours": 4.5,
        "Social_Media_Hours": 3.5,
        "Physical_Activity": 75,
        "Stress_Level": 4,
        "Depression": False,
    }

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.slider("Âge (ans)", 18, 24, int(defaults["Age"]), step=1)
            gender = st.segmented_control(
                "Genre",
                options=["Female", "Male"],
                default=str(defaults["Gender"]),
            )
            cgpa = st.slider("CGPA (moyenne académique)", 1.50, 4.00, float(defaults["CGPA"]), step=0.01)
        with c2:
            sleep_duration = st.slider("Durée de sommeil (h/jour)", 3.0, 12.0, float(defaults["Sleep_Duration"]), step=0.1)
            study_hours = st.slider("Heures d'étude (h/jour)", 0.0, 13.0, float(defaults["Study_Hours"]), step=0.1)
            social_media_hours = st.slider("Réseaux sociaux (h/jour)", 0.0, 10.0, float(defaults["Social_Media_Hours"]), step=0.1)
        with c3:
            physical_activity = st.slider("Activité physique (min/sem.)", 0, 150, int(defaults["Physical_Activity"]), step=1)
            stress_level = st.slider("Niveau de stress (2 à 10)", 2, 10, int(defaults["Stress_Level"]), step=1)
            depression_str = st.segmented_control(
                "Dépression déclarée",
                options=["Non", "Oui"],
                default="Oui" if defaults["Depression"] else "Non",
            )

        submitted = st.form_submit_button(
            "Prédire le département",
            icon=":material/auto_awesome:",
            type="primary",
            width="stretch",
        )

    if submitted:
        from src.predict import predict_department
        model, scaler, label_encoder = get_model_bundle()
        payload = {
            "Age": age,
            "Gender": gender or "Female",
            "CGPA": cgpa,
            "Sleep_Duration": sleep_duration,
            "Study_Hours": study_hours,
            "Social_Media_Hours": social_media_hours,
            "Physical_Activity": physical_activity,
            "Stress_Level": stress_level,
            "Depression": (depression_str == "Oui"),
        }

        result = predict_department(payload, model=model, scaler=scaler, label_encoder=label_encoder)
        pred_dept = result["predicted_department"]
        conf = result["confidence"] * 100
        probs_dict = result["probabilities"]

        st.toast(f"Prédiction calculée : {pred_dept} ({conf:.2f} %)", icon=":material/check_circle:")

        # Enregistrement dans l'historique de session
        st.session_state["prediction_history"].insert(
            0,
            {
                "Profil": preset_choice,
                "Âge": age,
                "Genre": payload["Gender"],
                "CGPA": cgpa,
                "Étude (h)": study_hours,
                "Stress": stress_level,
                "Département prédit": pred_dept,
                "Confiance (%)": round(conf, 2),
            },
        )

        # Résultat principal en cartes bordées
        r1, r2, r3 = st.columns(3)
        r1.metric("Département prédit", pred_dept, border=True)
        r2.metric("Probabilité Softmax", f"{conf:.2f} %", border=True)
        sorted_probs = sorted(probs_dict.items(), key=lambda x: x[1], reverse=True)
        r3.metric(
            "2e département probable",
            sorted_probs[1][0],
            delta=f"{sorted_probs[1][1]*100:.2f} %",
            delta_color="off",
            border=True,
        )

        probs_df = pd.DataFrame(
            [{"Département": dept, "Probabilité (%)": round(prob * 100, 2)} for dept, prob in probs_dict.items()]
        ).sort_values("Probabilité (%)", ascending=True)

        v1, v2 = st.columns([1.2, 1])
        with v1:
            fig_prob = px.bar(
                probs_df,
                x="Probabilité (%)",
                y="Département",
                orientation="h",
                text="Probabilité (%)",
                color="Probabilité (%)",
                color_continuous_scale="Blues",
                title="Distribution des probabilités Softmax par département",
            )
            fig_prob.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_prob.update_layout(xaxis_range=[0, max(35, probs_df["Probabilité (%)"].max() * 1.25)])
            st.plotly_chart(
                fig_prob,
                width="stretch",
                alt=f"Probabilités Softmax des cinq départements avec {pred_dept} en tête à {conf:.2f} pour cent",
            )
        with v2:
            fig_radar = build_profile_radar(payload, feat_cfg)
            st.plotly_chart(
                fig_radar,
                width="stretch",
                alt="Graphique radar comparant le profil étudiant saisi aux moyennes du dataset",
            )

    # Historique de la session
    if st.session_state["prediction_history"]:
        st.subheader("Historique des prédictions de la session", icon=":material/history:")
        hist_df = pd.DataFrame(st.session_state["prediction_history"])
        st.dataframe(
            hist_df,
            width="stretch",
            hide_index=True,
            alt="Historique des profils testés et des départements prédits pendant la session",
        )
        h1, h2 = st.columns([1, 3])
        with h1:
            st.download_button(
                "Exporter l'historique (CSV)",
                data=hist_df.to_csv(index=False).encode("utf-8"),
                file_name="historique_predictions_studentai.csv",
                mime="text/csv",
                icon=":material/download:",
                key="pred_dl_hist",
            )
        with h2:
            if st.button("Effacer l'historique", icon=":material/delete:", key="pred_clear_hist"):
                st.session_state["prediction_history"] = []
                st.rerun()

    # Prédiction par lot (CSV)
    with st.expander("Prédiction par lot (importer un fichier CSV)", icon=":material/upload_file:"):
        st.caption(
            "Colonnes attendues : `Age`, `Gender`, `CGPA`, `Sleep_Duration`, `Study_Hours`, "
            "`Social_Media_Hours`, `Physical_Activity`, `Stress_Level`, `Depression`"
        )
        template_df = pd.DataFrame([PRESET_PROFILES["Équilibré"], PRESET_PROFILES["Intensif & stressé"]])
        st.download_button(
            "Télécharger un modèle CSV exemple",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="modele_lot_etudiants.csv",
            mime="text/csv",
            icon=":material/description:",
            key="batch_dl_tpl",
        )
        uploaded = st.file_uploader("Choisir un fichier CSV", type=["csv"], key="batch_uploader")
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            required = {
                "Age",
                "Gender",
                "CGPA",
                "Sleep_Duration",
                "Study_Hours",
                "Social_Media_Hours",
                "Physical_Activity",
                "Stress_Level",
                "Depression",
            }
            missing = required - set(batch_df.columns)
            if missing:
                st.error(f"Colonnes manquantes dans le CSV : {sorted(missing)}", icon=":material/error:")
            else:
                from src.predict import predict_department
                model, scaler, label_encoder = get_model_bundle()
                preds, confs = [], []
                for rec in batch_df.to_dict(orient="records"):
                    res = predict_department(rec, model=model, scaler=scaler, label_encoder=label_encoder)
                    preds.append(res["predicted_department"])
                    confs.append(round(res["confidence"] * 100, 2))
                out_df = batch_df.copy()
                out_df["Predicted_Department"] = preds
                out_df["Confidence (%)"] = confs
                st.dataframe(
                    out_df,
                    width="stretch",
                    alt="Résultats des prédictions en lot pour le fichier CSV importé",
                )
                st.download_button(
                    "Télécharger les prédictions (CSV)",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="predictions_studentai_lot.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    key="batch_dl_out",
                )


def page_a_propos() -> None:
    st.title("À propos du projet", anchor=False)
    st.caption("Contexte académique, méthodologie et analyse critique des résultats")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True, height="stretch"):
            st.subheader("Présentation & contexte académique", icon=":material/school:")
            st.markdown(
                "- **Auteur :** OBAMA NGUINI Joseph\n"
                "- **Formation :** Master 2 Intelligence Artificielle et Big Data (**M2 IABD**)\n"
                "- **Session :** Session Normale – Projets Deep Learning ANN\n"
                "- **Sujet :** *Student Department Classification using Artificial Neural Networks*\n"
                "- **Dataset :** `student_lifestyle_100k.csv` (100 000 observations, 5 classes)"
            )
    with c2:
        with st.container(border=True, height="stretch"):
            st.subheader("Architecture & reproductibilité", icon=":material/verified:")
            st.markdown(
                "- **Graine aléatoire fixée :** `RANDOM_STATE = 42`\n"
                "- **Zéro data leakage :** split stratifié 70 / 15 / 15 avant standardisation\n"
                "- **6 modèles ANN évalués :** Baseline, Profond, Dropout, L1/L2, BatchNorm, RMSprop+ELU\n"
                "- **Callbacks :** `EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`\n"
                "- **Format portable :** `models/best_model.keras` (Keras 3 / TensorFlow)"
            )

    with st.container(border=True):
        st.subheader("Limites scientifiques & perspectives", icon=":material/lightbulb:")
        st.markdown(
            "1. **Borne théorique de Bayes sur `Department` :** Les tests statistiques (ANOVA, $\\chi^2$, "
            "information mutuelle $< 0{,}0003\\text{ nat}$) démontrent que `Department` dans ce jeu de données "
            "synthétique est quasi indépendant des variables de style de vie. La perte minimale sans surapprentissage "
            "est donc bornée par $\\ln(5) \\approx 1{,}6094$ (accuracy $\\approx 20\\,\\%$).\n"
            "2. **Variables métier recommandées :** Pour améliorer réellement la séparation des filières, il faudrait "
            "collecter des variables académiques discriminantes (notes par matière : mathématiques, biologie, "
            "informatique, littérature, économie ; spécialités du lycée ; centres d'intérêt).\n"
            "3. **Perspectives techniques :** Explicabilité locale (SHAP / Integrated Gradients), "
            "suivi d'expériences MLflow et déploiement continu sur Streamlit Community Cloud."
        )


def main() -> None:
    init_session_state()
    page = render_sidebar()
    df = load_dataset()
    comp, eval_res, histories, feat_cfg = load_reports()

    if page == "Accueil":
        page_accueil(df, comp, eval_res)
    elif page == "Exploration":
        page_exploration(df)
    elif page == "Performance":
        page_performance(comp, eval_res, histories)
    elif page == "Prédiction":
        page_prediction(feat_cfg)
    elif page == "À propos":
        page_a_propos()


if __name__ == "__main__":
    main()
