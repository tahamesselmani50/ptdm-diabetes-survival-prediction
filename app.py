"""
PTDM Predictor - best-model-only Streamlit app.
- Trains candidate models and keeps only the best by CV PR-AUC.
- Builds prediction form from the 20 most important features.
"""

from pathlib import Path
import hashlib
import re
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TARGET_COL = "diabetes"
DEFAULT_DATA_PATH = Path("archive (1)") / "Survival_Predictions.csv"
MODEL_CACHE_DIR = Path(".model_cache")
MODEL_CACHE_DIR.mkdir(exist_ok=True)


st.set_page_config(
    page_title="PTDM Predictor",
    page_icon="\U0001fa7a",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
    --bg: #f4f7fb;
    --bg-soft: #ffffff;
    --bg-card: #ffffff;
    --txt: #0b2545; /* deep navy for text */
    --muted: #50607a; /* muted slate */
    --line: #e6eef9;
    --primary: #0b6ff2; /* vivid blue */
    --accent: #06b6d4; /* teal */
    --mint: #14b8a6;
    --rose: #ef4444;
    --amber: #f59e0b;
}

html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Manrope', sans-serif;
    background:
        radial-gradient(circle at top left, rgba(11,111,242,0.10), transparent 28%),
        radial-gradient(circle at top right, rgba(6,182,212,0.10), transparent 25%),
        linear-gradient(180deg, #f7faff 0%, #f4f7fb 55%, #f3f6fb 100%);
    color: var(--txt);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    display: none;
}

.block-container {
    padding-top: 2.1rem;
    padding-bottom: 2.8rem;
    max-width: 1200px;
}

.hero {
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(11,111,242,0.10);
    border-radius: 24px;
    background:
        linear-gradient(135deg, rgba(11,111,242,0.10), rgba(6,182,212,0.04) 60%, rgba(255,255,255,0.96)),
        #ffffff;
    padding: 2rem 2rem 1.9rem;
    margin-bottom: 1.4rem;
    box-shadow: 0 18px 48px rgba(11,111,242,0.08);
}

.hero h1 {
    margin: 0;
    font-size: 2.35rem;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, var(--primary), var(--accent));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    margin: .7rem 0 0;
    color: var(--muted);
    font-weight: 500;
}

.kpi {
    border: 1px solid var(--line);
    border-radius: 18px;
    background: linear-gradient(180deg, #ffffff, #fbfdff);
    padding: 1rem 1.05rem;
    display: flex;
    align-items: center;
    box-shadow: 0 12px 28px rgba(2,6,23,0.04);
}

.kpi .label {
    color: var(--muted);
    font-size: .76rem;
    text-transform: uppercase;
    letter-spacing: .08em;
    font-weight: 700;
}

.kpi .val {
    color: var(--txt);
    margin-top: .4rem;
    font-size: 1.7rem;
    font-weight: 800;
    font-family: 'IBM Plex Mono', monospace;
}

.kpi .icon {
    font-size: 1.6rem;
    margin-right: .75rem;
}

.panel {
    border: 1px solid var(--line);
    border-radius: 20px;
    background: linear-gradient(180deg, #ffffff, #fbfdff);
    padding: 1.15rem 1.2rem;
    margin-top: 1rem;
    margin-bottom: 1rem;
    box-shadow: 0 12px 28px rgba(2,6,23,0.05);
}

.section-title {
    margin: 0 0 1rem;
    color: var(--txt);
    font-size: 1rem;
    font-weight: 800;
    letter-spacing: .04em;
    text-transform: uppercase;
    line-height: 1.2;
}

.badge-ok {
    display: inline-block;
    font-size: .8rem;
    padding: .32rem .58rem;
    border-radius: 999px;
    border: 1px solid rgba(14,165,164,.45);
    color: var(--mint);
    background: rgba(14,165,164,.08);
    margin-bottom: .65rem;
}

.pred-box {
    border-radius: 24px;
    border: 1px solid rgba(11,111,242,.12);
    background: linear-gradient(180deg, rgba(11,111,242,.06), rgba(255,255,255,.98));
    padding: 1.3rem 1.25rem;
    box-shadow: 0 14px 34px rgba(11,111,242,0.08);
}

.pred-title {
    color: var(--muted);
    font-size: .8rem;
    letter-spacing: .08em;
    text-transform: uppercase;
    font-weight: 700;
}

.pred-value {
    margin-top: .35rem;
    font-size: 2.25rem;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 800;
    color: var(--txt);
}

.small-note {
    color: var(--muted);
    font-size: .88rem;
}

[data-testid="stForm"] {
    border: 1px solid var(--line);
    border-radius: 20px;
    padding: 1.15rem;
    background: #ffffff;
    box-shadow: 0 12px 28px rgba(2,6,23,0.05);
}

[data-testid="stFileUploader"] {
    border-radius: 20px;
    border: 1px dashed rgba(11,111,242,0.22);
    background: linear-gradient(180deg, #ffffff, #f8fbff);
    padding: .35rem;
}

[data-baseweb="tab-list"] {
    gap: .7rem;
    margin-top: .45rem;
    margin-bottom: 1.25rem;
    padding-bottom: .2rem;
}

[data-testid="stTabs"] button {
    border-radius: 999px !important;
    border: 1px solid var(--line) !important;
    background: #ffffff !important;
    color: var(--muted) !important;
    padding: .62rem 1.1rem !important;
    margin-right: .15rem !important;
    font-weight: 700 !important;
    box-shadow: 0 8px 18px rgba(2,6,23,0.03) !important;
}

[data-testid="stTabs"] button[aria-selected="true"] {
    background: linear-gradient(90deg, rgba(11,111,242,0.12), rgba(6,182,212,0.12)) !important;
    color: var(--txt) !important;
    border-color: rgba(11,111,242,0.20) !important;
}

[data-testid="stButton"] button,
[data-testid="stDownloadButton"] button {
    border-radius: 999px !important;
    border: 1px solid rgba(11,111,242,0.18) !important;
    background: linear-gradient(90deg, var(--primary), var(--accent)) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    box-shadow: 0 10px 24px rgba(11,111,242,0.16) !important;
}

[data-testid="stFormSubmitButton"] button {
    min-width: 240px !important;
    padding: 0.9rem 1.8rem !important;
    font-size: 1.02rem !important;
    letter-spacing: .02em;
}

[data-testid="stExpander"] {
    border: 1px solid var(--line);
    border-radius: 18px;
    background: #ffffff;
    box-shadow: 0 10px 20px rgba(2,6,23,0.04);
    margin-bottom: .7rem;
}

[data-testid="stExpander"] summary {
    padding: .45rem .65rem;
    font-weight: 700;
}

/* Hide default Streamlit footer links for a cleaner production look */
footer {visibility: hidden}
</style>
""",
    unsafe_allow_html=True,
)


def normalize_text_value(x):
    if pd.isna(x):
        return x
    if not isinstance(x, str):
        return x
    x = x.strip()
    x = re.sub(r"\s+", " ", x)
    if x in {"", "NA", "N/A", "n/a", "None"}:
        return np.nan
    return x


def make_onehot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def threshold_search(y_true, y_proba, beta=2, grid=None):
    if grid is None:
        grid = np.linspace(0.05, 0.95, 181)

    rows = []
    for threshold in grid:
        y_pred = (y_proba >= threshold).astype(int)
        rows.append(
            {
                "threshold": threshold,
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                f"f{beta}": fbeta_score(y_true, y_pred, beta=beta, zero_division=0),
            }
        )

    threshold_df = pd.DataFrame(rows)
    best_row = threshold_df.sort_values(
        by=[f"f{beta}", "recall", "precision"],
        ascending=[False, False, False],
    ).iloc[0]
    return threshold_df, best_row


def clean_data(df_raw):
    df = df_raw.copy()

    leakage_cols = ["ID", "efs", "efs_time"]
    df = df.drop(columns=[c for c in leakage_cols if c in df.columns], errors="ignore")

    object_cols = df.select_dtypes(include="object").columns
    for col in object_cols:
        df[col] = df[col].apply(normalize_text_value)

    if TARGET_COL not in df.columns:
        raise ValueError(f"La cible '{TARGET_COL}' est introuvable.")

    df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0})
    df = df.dropna(subset=[TARGET_COL]).copy()
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    ordinal_mappings = {
        "dri_score": {"Low": 1, "Intermediate": 2, "High": 3, "Very high": 4},
        "cyto_score": {"Favorable": 1, "Intermediate": 2, "Poor": 3},
    }
    for col, mapping in ordinal_mappings.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)

    yes_no_cols = [
        "psych_disturb", "arrhythmia", "renal_issue", "pulm_severe", "obesity",
        "vent_hist", "rituximab", "in_vivo_tcd", "hepatic_mild", "hepatic_severe",
        "prior_tumor", "peptic_ulcer", "rheum_issue", "cardiac", "pulm_moderate",
    ]
    for col in yes_no_cols:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0})

    special_binary = {
        "melphalan_dose": {"MEL": 1, "N/A, Mel not given": 0},
        "mrd_hct": {"Positive": 1, "Negative": 0},
    }
    for col, mapping in special_binary.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)

    if "conditioning_intensity" in df.columns:
        df["conditioning_intensity"] = df["conditioning_intensity"].replace(
            {
                "TBD": "Unknown",
                "No drugs reported": "Unknown",
                "N/A, F(pre-TED) not submitted": "Unknown",
            }
        )

    return df.drop_duplicates().copy()


def detect_column_types(X_train):
    ordinal_cols = [c for c in ["dri_score", "cyto_score"] if c in X_train.columns]

    binary_cols = []
    for col in X_train.columns:
        values = set(pd.Series(X_train[col].dropna().unique()).tolist())
        if values and values.issubset({0, 1}) and col not in ordinal_cols:
            binary_cols.append(col)

    numeric_cols = [
        col
        for col in X_train.select_dtypes(include=[np.number]).columns
        if col not in binary_cols + ordinal_cols
    ]

    categorical_cols = [
        col
        for col in X_train.columns
        if col not in binary_cols + ordinal_cols + numeric_cols
    ]

    return binary_cols, ordinal_cols, numeric_cols, categorical_cols


def build_preprocessor(binary_cols, ordinal_cols, numeric_cols, categorical_cols):
    binary_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))])
    ordinal_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_onehot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("bin", binary_pipe, binary_cols),
            ("ord", ordinal_pipe, ordinal_cols),
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def infer_raw_column_from_feature(feature_name, raw_columns):
    if "__" in feature_name:
        feature_tail = feature_name.split("__", 1)[1]
    else:
        feature_tail = feature_name

    if feature_tail in raw_columns:
        return feature_tail

    matches = []
    for raw_col in raw_columns:
        if feature_tail == raw_col or feature_tail.startswith(f"{raw_col}_"):
            matches.append(raw_col)

    if matches:
        return sorted(matches, key=len, reverse=True)[0]

    return None


def build_importance_df(best_pipeline):
    feature_names = best_pipeline.named_steps["preprocess"].get_feature_names_out()
    selected_features = np.array(feature_names)

    if "selector" in best_pipeline.named_steps:
        support_mask = best_pipeline.named_steps["selector"].get_support()
        selected_features = np.array(feature_names)[support_mask]

    clf = best_pipeline.named_steps["clf"]
    if hasattr(clf, "coef_"):
        importance_values = clf.coef_[0]
    elif hasattr(clf, "feature_importances_"):
        importance_values = clf.feature_importances_
    else:
        importance_values = np.zeros(len(selected_features))

    importance_df = pd.DataFrame(
        {
            "feature": selected_features,
            "importance": importance_values,
            "abs_importance": np.abs(importance_values),
        }
    ).sort_values("abs_importance", ascending=False)

    return importance_df


def dataframe_signature(df_raw):
    """Create a stable content signature for cache reuse across app runs."""
    safe_df = df_raw.copy()
    obj_cols = safe_df.select_dtypes(include="object").columns
    for col in obj_cols:
        safe_df[col] = safe_df[col].fillna("<NA>").astype(str)

    hashed = pd.util.hash_pandas_object(safe_df, index=True).values
    return hashlib.sha1(hashed.tobytes()).hexdigest()[:16]


def get_model_cache_path(data_sig):
    return MODEL_CACHE_DIR / f"ptdm_best_{data_sig}.joblib"


def load_cached_result(data_sig):
    cache_path = get_model_cache_path(data_sig)
    if not cache_path.exists():
        return None, cache_path

    try:
        cached = joblib.load(cache_path)
        return cached, cache_path
    except Exception:
        return None, cache_path


def save_cached_result(data_sig, result):
    cache_path = get_model_cache_path(data_sig)
    joblib.dump(result, cache_path, compress=3)
    return cache_path


@st.cache_data(show_spinner=False)
def load_dataset(path_or_file):
    if isinstance(path_or_file, (str, Path)):
        return pd.read_csv(path_or_file, encoding="latin1")
    return pd.read_csv(path_or_file, encoding="latin1")


def find_latest_cache():
    files = list(MODEL_CACHE_DIR.glob("ptdm_best_*.joblib"))
    if not files:
        return None
    files_sorted = sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)
    return files_sorted[0]


def train_best_model(df_raw):
    df = clean_data(df_raw)

    X = df.drop(columns=[TARGET_COL]).copy()
    y = df[TARGET_COL].copy()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )

    binary_cols, ordinal_cols, numeric_cols, categorical_cols = detect_column_types(X_train)
    preprocess = build_preprocessor(binary_cols, ordinal_cols, numeric_cols, categorical_cols)

    embedded_selector = SelectFromModel(
        estimator=LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=0.05,
            class_weight="balanced",
            max_iter=4000,
            random_state=RANDOM_STATE,
        ),
        threshold="mean",
    )

    candidate_models = {
        "LR_embedded": Pipeline(
            steps=[
                ("preprocess", preprocess),
                ("selector", clone(embedded_selector)),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        solver="liblinear",
                        class_weight="balanced",
                        max_iter=4000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "RF_embedded": Pipeline(
            steps=[
                ("preprocess", preprocess),
                ("selector", clone(embedded_selector)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=500,
                        max_depth=None,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    scoring = {
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
        "recall": "recall",
        "f1": "f1",
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_rows = []
    for name, model in candidate_models.items():
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        cv_rows.append(
            {
                "model": name,
                "cv_pr_auc_mean": scores["test_pr_auc"].mean(),
                "cv_roc_auc_mean": scores["test_roc_auc"].mean(),
                "cv_recall_mean": scores["test_recall"].mean(),
                "cv_f1_mean": scores["test_f1"].mean(),
            }
        )

    cv_df = pd.DataFrame(cv_rows).sort_values("cv_pr_auc_mean", ascending=False).reset_index(drop=True)

    best_model_name = cv_df.iloc[0]["model"]
    best_pipeline = candidate_models[best_model_name]
    best_pipeline.fit(X_train, y_train)

    y_val_proba = best_pipeline.predict_proba(X_val)[:, 1]
    _, best_threshold_row = threshold_search(y_val, y_val_proba, beta=2)
    optimal_threshold = float(best_threshold_row["threshold"])

    y_test_proba = best_pipeline.predict_proba(X_test)[:, 1]
    y_test_pred = (y_test_proba >= optimal_threshold).astype(int)

    metrics = {
        "pr_auc": average_precision_score(y_test, y_test_proba),
        "roc_auc": roc_auc_score(y_test, y_test_proba),
        "precision": precision_score(y_test, y_test_pred, zero_division=0),
        "recall": recall_score(y_test, y_test_pred, zero_division=0),
        "f1": f1_score(y_test, y_test_pred, zero_division=0),
        "f2": fbeta_score(y_test, y_test_pred, beta=2, zero_division=0),
        "threshold": optimal_threshold,
    }

    importance_df = build_importance_df(best_pipeline)

    top20_features = importance_df.head(20).copy().reset_index(drop=True)
    top20_raw = []
    raw_cols = X_train.columns.tolist()
    for feat in top20_features["feature"]:
        raw_col = infer_raw_column_from_feature(feat, raw_cols)
        if raw_col and raw_col not in top20_raw:
            top20_raw.append(raw_col)
        if len(top20_raw) == 20:
            break

    return {
        "df": df,
        "X_train": X_train,
        "best_model_name": best_model_name,
        "cv_df": cv_df,
        "best_pipeline": best_pipeline,
        "metrics": metrics,
        "importance_df": importance_df,
        "top20_features": top20_features,
        "top20_raw": top20_raw,
    }


def get_or_train_best_model(df_raw, force_retrain=False):
    data_sig = dataframe_signature(df_raw)

    if not force_retrain:
        cached_result, cache_path = load_cached_result(data_sig)
        if cached_result is not None:
            return cached_result, "cache", cache_path

    trained_result = train_best_model(df_raw)
    cache_path = save_cached_result(data_sig, trained_result)
    return trained_result, "trained", cache_path


def kpi_card(label, value):
        st.markdown(
                f"""
<div class="kpi">
    <div style="display:flex; flex-direction:column;">
        <div class="label">{label}</div>
        <div class="val">{value}</div>
    </div>
</div>
""",
                unsafe_allow_html=True,
        )


def feature_description(feature_name):
    explanations = {
        "dri_score": "Score de risque de la maladie avant greffe (Disease Risk Index).",
        "psych_disturb": "Presence d'un trouble psychique ou psychiatrique documente.",
        "cyto_score": "Score cytogenetique resume du risque genetique de la maladie.",
        "hla_match_c_high": "Niveau d'appariement HLA C haute resolution.",
        "hla_high_res_8": "Nombre ou score d'appariements HLA haute resolution sur 8 loci.",
        "tbi_status": "Utilisation d'une irradiation corporelle totale (TBI) dans le conditionnement.",
        "arrhythmia": "Presence d'antécédent d'arythmie cardiaque.",
        "hla_low_res_6": "Niveau d'appariement HLA basse resolution sur 6 loci.",
        "graft_type": "Type de greffon utilise pour la transplantation.",
        "vent_hist": "Antecedent de ventilation mecanique ou respiratoire.",
        "renal_issue": "Presence d'une atteinte ou d'un antecedent renal.",
        "pulm_severe": "Atteinte pulmonaire severe documentee.",
        "prim_disease_hct": "Maladie primitive motiveant la greffe de cellules hematopoietiques.",
        "hla_high_res_6": "Niveau d'appariement HLA haute resolution sur 6 loci.",
        "cmv_status": "Statut CMV du couple donneur/receveur.",
        "hla_high_res_10": "Niveau d'appariement HLA haute resolution sur 10 loci.",
        "hla_match_dqb1_high": "Appariement HLA DQB1 en haute resolution.",
        "tce_imm_match": "Compatibilite immunologique T-cell epitope.",
        "hla_nmdp_6": "Appariement HLA selon le standard NMDP sur 6 loci.",
        "hla_match_c_low": "Appariement HLA C en basse resolution.",
        "rituximab": "Utilisation de rituximab dans le protocole de soin.",
        "hla_match_drb1_low": "Appariement HLA DRB1 en basse resolution.",
        "hla_match_dqb1_low": "Appariement HLA DQB1 en basse resolution.",
        "prod_type": "Type de produit cellulaire greffe ou preparation associee.",
        "cyto_score_detail": "Detail ou precision du score cytogenetique.",
        "conditioning_intensity": "Intensite du conditionnement avant transplantation.",
        "ethnicity": "Origine ethnique declaree du patient.",
        "year_hct": "Annee de la transplantation hematopoietique.",
        "obesity": "Presence d'obesite.",
        "mrd_hct": "Statut de maladie residuelle minimale avant la greffe.",
        "in_vivo_tcd": "Depletion in vivo des lymphocytes T avant la greffe.",
        "tce_match": "Correspondance T-cell epitope globale.",
        "hla_match_a_high": "Appariement HLA A en haute resolution.",
        "hepatic_severe": "Atteinte hepatique severe documentee.",
        "donor_age": "Age du donneur au moment du don.",
        "prior_tumor": "Antecedent de tumeur ou de cancer precedent.",
        "hla_match_b_low": "Appariement HLA B en basse resolution.",
        "peptic_ulcer": "Antecedent d'ulcere gastro-duodenal.",
        "age_at_hct": "Age du patient au moment de la greffe.",
        "hla_match_a_low": "Appariement HLA A en basse resolution.",
        "gvhd_proph": "Prophylaxie utilisee contre la GVHD.",
        "rheum_issue": "Antecedent de trouble rheumatologique.",
        "sex_match": "Compatibilite de sexe entre donneur et receveur.",
        "hla_match_b_high": "Appariement HLA B en haute resolution.",
        "race_group": "Groupe racial declare du patient.",
        "comorbidity_score": "Score global de comorbidites pre-greffe.",
        "karnofsky_score": "Score de performance fonctionnelle de Karnofsky.",
        "hepatic_mild": "Atteinte hepatique legere documentee.",
        "tce_div_match": "Compatibilite T-cell epitope de type divergent.",
        "donor_related": "Relation du donneur avec le receveur.",
        "melphalan_dose": "Administration ou non de melphalan dans le conditionnement.",
        "hla_low_res_8": "Appariement HLA basse resolution sur 8 loci.",
        "cardiac": "Antecedent de maladie cardiaque significative.",
        "hla_match_drb1_high": "Appariement HLA DRB1 en haute resolution.",
        "pulm_moderate": "Atteinte pulmonaire moderee documentee.",
        "hla_low_res_10": "Appariement HLA basse resolution sur 10 loci.",
    }

    return explanations.get(feature_name, f"Variable clinique: {feature_name.replace('_', ' ')}.")


def pretty_feature_name(feature_name):
    label_map = {
        "age_at_hct": "Age au moment de la greffe",
        "donor_age": "Age du donneur",
        "year_hct": "Annee de transplantation",
        "dri_score": "Indice de risque de la maladie",
        "cyto_score": "Score cytogenetique",
        "comorbidity_score": "Score de comorbidite",
        "karnofsky_score": "Score de performance Karnofsky",
        "psych_disturb": "Trouble psychologique",
        "arrhythmia": "Antécédent d'arythmie",
        "renal_issue": "Atteinte renale",
        "pulm_severe": "Atteinte pulmonaire severe",
        "pulm_moderate": "Atteinte pulmonaire moderee",
        "hepatic_mild": "Atteinte hepatique legere",
        "hepatic_severe": "Atteinte hepatique severe",
        "cardiac": "Pathologie cardiaque",
        "prior_tumor": "Antecedent tumoral",
        "peptic_ulcer": "Ulcere peptique",
        "conditioning_intensity": "Intensite du conditionnement",
        "melphalan_dose": "Administration de melphalan",
        "rituximab": "Utilisation de rituximab",
        "in_vivo_tcd": "Depletion T in vivo",
        "graft_type": "Type de greffon",
        "prod_type": "Type de produit cellulaire",
        "donor_related": "Lien avec le donneur",
        "sex_match": "Compatibilite du sexe",
        "cmv_status": "Statut CMV",
        "ethnicity": "Ethnicite",
        "race_group": "Groupe ethnique/racial",
        "obesity": "Obesite",
        "prim_disease_hct": "Maladie hematologique primitive",
        "tbi_status": "Radiotherapie corporelle totale",
        "tce_match": "Compatibilite TCE",
        "tce_imm_match": "Compatibilite immunologique TCE",
        "tce_div_match": "Compatibilite divergente TCE",
        "hla_match_a_low": "Appariement HLA A - basse resolution",
        "hla_match_a_high": "Appariement HLA A - haute resolution",
        "hla_match_b_low": "Appariement HLA B - basse resolution",
        "hla_match_b_high": "Appariement HLA B - haute resolution",
        "hla_match_c_low": "Appariement HLA C - basse resolution",
        "hla_match_c_high": "Appariement HLA C - haute resolution",
        "hla_match_drb1_low": "Appariement HLA DRB1 - basse resolution",
        "hla_match_drb1_high": "Appariement HLA DRB1 - haute resolution",
        "hla_match_dqb1_low": "Appariement HLA DQB1 - basse resolution",
        "hla_match_dqb1_high": "Appariement HLA DQB1 - haute resolution",
        "hla_low_res_6": "HLA basse resolution - 6 loci",
        "hla_low_res_8": "HLA basse resolution - 8 loci",
        "hla_low_res_10": "HLA basse resolution - 10 loci",
        "hla_high_res_6": "HLA haute resolution - 6 loci",
        "hla_high_res_8": "HLA haute resolution - 8 loci",
        "hla_high_res_10": "HLA haute resolution - 10 loci",
        "ID": "Identifiant patient",
    }

    return label_map.get(feature_name, feature_name.replace("_", " ").strip().title())


def clean_prediction_data(df_raw, feature_columns):
    df = df_raw.copy()

    drop_cols = [c for c in [TARGET_COL, "efs", "efs_time", "ID"] if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols, errors="ignore")

    object_cols = df.select_dtypes(include="object").columns
    for col in object_cols:
        df[col] = df[col].apply(normalize_text_value)

    ordinal_mappings = {
        "dri_score": {"Low": 1, "Intermediate": 2, "High": 3, "Very high": 4},
        "cyto_score": {"Favorable": 1, "Intermediate": 2, "Poor": 3},
    }
    for col, mapping in ordinal_mappings.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)

    yes_no_cols = [
        "psych_disturb", "arrhythmia", "renal_issue", "pulm_severe", "obesity",
        "vent_hist", "rituximab", "in_vivo_tcd", "hepatic_mild", "hepatic_severe",
        "prior_tumor", "peptic_ulcer", "rheum_issue", "cardiac", "pulm_moderate",
    ]
    for col in yes_no_cols:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0})

    special_binary = {
        "melphalan_dose": {"MEL": 1, "N/A, Mel not given": 0},
        "mrd_hct": {"Positive": 1, "Negative": 0},
    }
    for col, mapping in special_binary.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)

    if "conditioning_intensity" in df.columns:
        df["conditioning_intensity"] = df["conditioning_intensity"].replace(
            {
                "TBD": "Unknown",
                "No drugs reported": "Unknown",
                "N/A, F(pre-TED) not submitted": "Unknown",
            }
        )

    for col in feature_columns:
        if col not in df.columns:
            df[col] = np.nan

    extra_cols = [col for col in df.columns if col not in feature_columns]
    if extra_cols:
        df = df.drop(columns=extra_cols, errors="ignore")

    return df[feature_columns].copy()


def risk_description(probability, threshold):
    gap = probability - threshold
    if gap >= 0.10:
        return (
            "Risque eleve: la probabilite depasse nettement le seuil optimal. "
            "Priorite a une revue clinique rapprochee et a une surveillance renforcee."
        )
    if gap >= 0:
        return (
            "Risque au-dessus du seuil: le modele classe ce dossier en zone a vigilance. "
            "Une surveillance renforcee est recommandee."
        )
    if gap <= -0.10:
        return (
            "Risque faible: la probabilite reste clairement sous le seuil. "
            "Le suivi habituel est en adequation avec cette sortie du modele."
        )
    return (
        "Zone intermediaire: la probabilite est proche du seuil de decision. "
        "La lecture clinique doit prevaloir et un suivi attentif est prudent."
    )


def build_prediction_output(prediction_df, result):
    threshold = float(result["metrics"]["threshold"])
    out_df = prediction_df.copy()
    out_df["prediction_probability"] = out_df["__probability__"]
    out_df["prediction_label"] = np.where(out_df["prediction_probability"] >= threshold, "PTDM eleve", "PTDM faible")
    out_df["description"] = out_df["prediction_probability"].apply(lambda p: risk_description(float(p), threshold))
    out_df["decision_threshold"] = threshold
    out_df = out_df.drop(columns=["__probability__"])
    return out_df


def build_prediction_form(X_ref, top_columns):
    values = {}

    num_cols = [c for c in top_columns if pd.api.types.is_numeric_dtype(X_ref[c])]
    cat_cols = [c for c in top_columns if c not in num_cols]

    if num_cols:
        cols = st.columns(3)
        for i, col in enumerate(num_cols):
            with cols[i % 3]:
                default = float(X_ref[col].median()) if not X_ref[col].dropna().empty else 0.0
                values[col] = st.number_input(
                    pretty_feature_name(col),
                    value=default,
                    help=feature_description(col),
                    key=f"num_{col}",
                )

    if cat_cols:
        cols = st.columns(3)
        for i, col in enumerate(cat_cols):
            with cols[i % 3]:
                options = X_ref[col].dropna().astype(str).unique().tolist()
                if not options:
                    options = ["Unknown"]
                values[col] = st.selectbox(
                    pretty_feature_name(col),
                    options,
                    help=feature_description(col),
                    key=f"cat_{col}",
                )

    return values


def predict_single_patient(patient_df, result, metrics, feature_columns):
    patient_row = patient_df.iloc[[0]].reset_index(drop=True).copy()
    missing_cols = [col for col in feature_columns if col not in patient_row.columns]
    extra_cols = [col for col in patient_row.columns if col not in feature_columns and col not in {TARGET_COL, 'ID'}]

    patient_features = clean_prediction_data(patient_row, feature_columns)
    proba = float(result["best_pipeline"].predict_proba(patient_features)[:, 1][0])
    pred = int(proba >= metrics["threshold"])

    return {
        "patient_row": patient_row,
        "missing_cols": missing_cols,
        "extra_cols": extra_cols,
        "proba": proba,
        "pred": pred,
    }


def get_feature_sections(feature_columns):
    section_map = {
        "Identite patient et chronologie": ["age_at_hct", "donor_age", "year_hct", "ID"],
        "Scores cliniques de base": ["dri_score", "cyto_score", "comorbidity_score", "karnofsky_score"],
        "Antecedents medicaux": [
            "psych_disturb", "arrhythmia", "renal_issue", "pulm_severe", "pulm_moderate",
            "hepatic_mild", "hepatic_severe", "cardiac", "prior_tumor", "peptic_ulcer",
        ],
        "Compatibilite HLA": [
            "hla_match_a_low", "hla_match_a_high", "hla_match_b_low", "hla_match_b_high",
            "hla_match_c_low", "hla_match_c_high", "hla_match_drb1_low", "hla_match_drb1_high",
            "hla_match_dqb1_low", "hla_match_dqb1_high",
        ],
        "Greffe et traitement": ["donor_related", "graft_type", "prod_type", "tce_match", "tce_imm_match", "conditioning_intensity", "melphalan_dose", "rituximab", "in_vivo_tcd"],
        "Profil clinique du patient": ["ethnicity", "race_group", "sex_match", "obesity", "cmv_status", "prim_disease_hct"],
        "Mesures HLA complementaires": ["hla_low_res_6", "hla_low_res_8", "hla_low_res_10", "hla_high_res_6", "hla_high_res_8", "hla_high_res_10", "tce_div_match", "tce_match"],
    }

    used = set()
    sections = []
    for section_name, cols in section_map.items():
        present_cols = [col for col in cols if col in feature_columns and col not in used]
        if present_cols:
            sections.append((section_name, present_cols))
            used.update(present_cols)

    remaining = [col for col in feature_columns if col not in used]
    if remaining:
        sections.append(("Autres variables", remaining))

    return sections


def render_manual_section(X_ref, section_name, section_cols):
    st.markdown(
        f"""
<div style='margin: 0.65rem 0 1rem; padding: 0.95rem 1rem; border-radius: 16px; background: linear-gradient(90deg, rgba(11,111,242,0.06), rgba(6,182,212,0.03)); border: 1px solid rgba(11,111,242,0.10);'>
  <div style='font-size: 0.9rem; font-weight: 800; letter-spacing: .05em; text-transform: uppercase; color: var(--txt);'>{section_name}</div>
</div>
""",
        unsafe_allow_html=True,
    )

    num_cols = [c for c in section_cols if pd.api.types.is_numeric_dtype(X_ref[c])]
    cat_cols = [c for c in section_cols if c not in num_cols]

    for col_group in [num_cols, cat_cols]:
        if not col_group:
            continue
        cols = st.columns(2)
        for i, col in enumerate(col_group):
            with cols[i % 2]:
                if pd.api.types.is_numeric_dtype(X_ref[col]):
                    default = float(X_ref[col].median()) if not X_ref[col].dropna().empty else 0.0
                    value = st.number_input(
                        pretty_feature_name(col),
                        value=default,
                        help=feature_description(col),
                        key=f"manual_num_{col}",
                    )
                else:
                    options = X_ref[col].dropna().astype(str).unique().tolist()
                    if not options:
                        options = ["Unknown"]
                    value = st.selectbox(
                        pretty_feature_name(col),
                        options,
                        help=feature_description(col),
                        key=f"manual_cat_{col}",
                    )
                yield col, value


st.markdown(
    """
<div class="hero">
    <h1>PTDM Predictor</h1>
</div>
""",
    unsafe_allow_html=True,
)

force_retrain = False
raw_df = None
latest_cache = find_latest_cache()
try:
    if DEFAULT_DATA_PATH.exists():
        raw_df = load_dataset(DEFAULT_DATA_PATH)
except Exception as ex:
    st.error(f"Erreur de lecture du fichier: {ex}")

with st.spinner("Initialisation de l'application..."):
    try:
        if raw_df is not None and TARGET_COL in raw_df.columns:
            # training dataset provided
            result, run_mode, cache_path = get_or_train_best_model(raw_df, force_retrain=force_retrain)
        elif latest_cache is not None:
            # no training data — load latest cached trained model for prediction/manual use
            result = joblib.load(latest_cache)
            run_mode = "cached"
            cache_path = latest_cache
        else:
            # no model available yet — still render UI but disable predictions
            result = None
            run_mode = "none"
            cache_path = None
            st.warning("Aucun modèle entraîné trouvé. Chargez un jeu d'entraînement contenant la cible pour lancer l'entraînement, ou fournissez un modèle en cache.")
    except Exception as ex:
        st.error(f"Erreur pendant l'initialisation: {ex}")
        st.stop()

# feature_columns reference for form rendering — use trained model if available, else fall back to example CSV if present
if result is not None:
    feature_columns = result["X_train"].columns.tolist()
else:
    try:
        sample = load_dataset(Path("ptdm_single_patient.csv"))
        feature_columns = sample.columns.tolist()
    except Exception:
        feature_columns = []

metrics = result["metrics"]

feature_columns = result["X_train"].columns.tolist()

st.markdown(
    """
<div class="panel">
    <h3 class="section-title">DOSSIER CLINIQUE ET PRÉDICTION</h3>
</div>
""",
    unsafe_allow_html=True,
)

tab_csv, tab_manual, tab_schema = st.tabs(["Import patient", "Saisie clinique", "Référentiel médical"])

with tab_csv:
    uploaded_pred = st.file_uploader(
        "Importer un dossier patient (CSV)",
        type=["csv"],
        key="prediction_upload",
        help="Le fichier peut contenir un seul patient ; les variables manquantes seront complétées automatiquement.",
    )

    if uploaded_pred is None:
        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    else:
        try:
            prediction_raw = load_dataset(uploaded_pred)
            if prediction_raw.shape[0] > 1:
                st.warning("Plusieurs patients detectes — seul le premier dossier sera analysé.")

            prediction = predict_single_patient(prediction_raw, result, metrics, feature_columns)
            patient_row = prediction["patient_row"]
            missing_cols = prediction["missing_cols"]
            extra_cols = prediction["extra_cols"]
            proba = prediction["proba"]
            pred = prediction["pred"]

            # Prepare the display
            risk_label = "Risque eleve de PTDM" if pred == 1 else "Risque faible de PTDM"
            risk_color = "#ef4444" if pred == 1 else "#06b6d4"

            # Large prediction card + patient summary
            card_col, info_col = st.columns([2, 3])
            with card_col:
                st.markdown(
                    f"""
<div style='border-radius:14px; padding:18px; background:linear-gradient(180deg, rgba(11,111,242,0.06), #ffffff); box-shadow: 0 8px 24px rgba(11,111,242,0.06);'>
    <div style='font-size:0.85rem; color:var(--muted); font-weight:700;'>Analyse clinique</div>
  <div style='font-family: IBM Plex Mono, monospace; font-size:2.6rem; font-weight:800; color:{risk_color}; margin-top:8px;'>{proba:.1%}</div>
  <div style='margin-top:6px; font-weight:700; color:{risk_color};'>{risk_label}</div>
  <div style='margin-top:10px; color:var(--muted); font-size:0.92rem;'>{risk_description(proba, metrics['threshold'])}</div>
</div>
""",
                    unsafe_allow_html=True,
                )

            with info_col:
                st.markdown("**Résumé du dossier patient**")
                display_df = patient_row.copy().astype(str)
                if 'ID' not in display_df.columns:
                    display_df.insert(0, 'ID', 1)
                summary_df = display_df.T.reset_index().rename(columns={'index': 'Champ', 0: 'Valeur'})
                summary_df = summary_df.astype(str)
                st.table(summary_df)

            if extra_cols:
                st.write(f"Colonnes ignorees: {', '.join(extra_cols[:8])}" + ("..." if len(extra_cols) > 8 else ""))

            # Single-result download
            result_df = patient_row.copy()
            result_df.insert(0, '__probability__', proba)
            result_df.insert(0, 'prediction_label', 'PTDM eleve' if pred==1 else 'PTDM faible')
            csv_bytes = result_df.to_csv(index=False).encode('utf-8')
            st.download_button("Télécharger le compte rendu (CSV)", data=csv_bytes, file_name='ptdm_single_result.csv', mime='text/csv', key='download_pred_csv')

        except Exception as ex:
            st.error(f"Erreur pendant la prediction: {ex}")

with tab_manual:
    st.markdown("### Saisie clinique manuelle")

    with st.form("manual_prediction_form"):
        manual_values = {}
        for section_name, section_cols in get_feature_sections(feature_columns):
            for col, value in render_manual_section(result["X_train"], section_name, section_cols):
                manual_values[col] = value

        btn_left, btn_center, btn_right = st.columns([1, 1.3, 1])
        with btn_center:
            manual_submit = st.form_submit_button("Predire le patient", use_container_width=True)

    if manual_submit:
        if result is None:
            st.error("Aucun modèle chargé — impossible d'effectuer la prédiction. Chargez un jeu d'entraînement ou un modèle en cache.")
        else:
            try:
                patient_row = pd.DataFrame([manual_values])
                if "ID" not in patient_row.columns:
                    patient_row.insert(0, "ID", 1)

                prediction = predict_single_patient(patient_row, result, metrics, feature_columns)
                proba = prediction["proba"]
                pred = prediction["pred"]
                risk_label = "Risque eleve de PTDM" if pred == 1 else "Risque faible de PTDM"
                risk_color = "#ef4444" if pred == 1 else "#06b6d4"

                card_col, info_col = st.columns([2, 3])
                with card_col:
                    st.markdown(
                        f"""
<div style='border-radius:14px; padding:18px; background:linear-gradient(180deg, rgba(11,111,242,0.06), #ffffff); box-shadow: 0 8px 24px rgba(11,111,242,0.06);'>
    <div style='font-size:0.85rem; color:var(--muted); font-weight:700;'>Analyse clinique</div>
  <div style='font-family: IBM Plex Mono, monospace; font-size:2.6rem; font-weight:800; color:{risk_color}; margin-top:8px;'>{proba:.1%}</div>
  <div style='margin-top:6px; font-weight:700; color:{risk_color};'>{risk_label}</div>
  <div style='margin-top:10px; color:var(--muted); font-size:0.92rem;'>{risk_description(proba, metrics['threshold'])}</div>
</div>
""",
                        unsafe_allow_html=True,
                    )

                with info_col:
                    st.markdown("**Dossier clinique saisi**")
                    summary_df = patient_row.copy().astype(str).T.reset_index().rename(columns={'index': 'Champ', 0: 'Valeur'})
                    summary_df = summary_df.astype(str)
                    st.table(summary_df)

                result_df = patient_row.copy()
                result_df.insert(0, 'prediction_label', 'PTDM eleve' if pred == 1 else 'PTDM faible')
                result_df.insert(0, '__probability__', proba)
                csv_bytes = result_df.to_csv(index=False).encode('utf-8')
                st.download_button("Télécharger le compte rendu (CSV)", data=csv_bytes, file_name='ptdm_single_result.csv', mime='text/csv', key='download_manual_csv')

            except Exception as ex:
                st.error(f"Erreur pendant la prediction: {ex}")

with tab_schema:
    st.markdown("### Référentiel des variables")
    # schema reference (compact)
    # Group columns into simple categories for readability
    categories = {
        "Identifiers & Timing": ["age_at_hct", "donor_age", "year_hct", "ID"],
        "Scores & Indices": ["dri_score", "cyto_score", "comorbidity_score", "karnofsky_score"],
        "Clinical History": [
            "psych_disturb", "arrhythmia", "renal_issue", "pulm_severe", "pulm_moderate",
            "hepatic_mild", "hepatic_severe", "cardiac", "prior_tumor", "peptic_ulcer",
        ],
        "HLA & Matching": [
            "hla_match_a_low", "hla_match_a_high", "hla_match_b_low", "hla_match_b_high",
            "hla_match_c_low", "hla_match_c_high", "hla_match_drb1_low", "hla_match_drb1_high",
            "hla_match_dqb1_low", "hla_match_dqb1_high",
        ],
        "Donor & Graft": ["donor_related", "graft_type", "prod_type", "tce_match", "tce_imm_match"],
        "Conditioning & Drugs": ["conditioning_intensity", "melphalan_dose", "rituximab", "in_vivo_tcd"],
        "Demographics": ["ethnicity", "race_group", "sex_match", "obesity"],
        "Other HLA Metrics": ["hla_low_res_6", "hla_low_res_8", "hla_low_res_10", "hla_high_res_6", "hla_high_res_8", "hla_high_res_10"],
    }

    # For columns not in categories, put them in 'Misc'
    remaining = [c for c in feature_columns if not any(c in lst for lst in categories.values())]
    categories["Miscellaneous"] = remaining

    for cat, cols in categories.items():
        with st.expander(f"{cat} ({len(cols)})", expanded=False):
            for col in cols:
                if col in feature_columns:
                    st.write(f"**{pretty_feature_name(col)}** — {feature_description(col)}")
