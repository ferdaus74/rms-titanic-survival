import base64
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="RMS Titanic • Survival Intelligence",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Background Image & Luxury Maritime Glassmorphism Styling
# -----------------------------------------------------------------------------
def get_base64_image(image_path: str) -> str:
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    return ""

bg_base64 = get_base64_image("titanic_bg.png")
bg_css = (
    f'url("data:image/png;base64,{bg_base64}")'
    if bg_base64
    else "radial-gradient(circle at 80% 20%, #1b3358 0%, #070d19 100%)"
)

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    /* Full-Screen Cinematic Titanic Backdrop */
    .stApp {{
        background-image:
            linear-gradient(180deg, rgba(5, 10, 22, 0.58) 0%, rgba(6, 13, 28, 0.72) 50%, rgba(4, 9, 18, 0.86) 100%),
            {bg_css};
        background-size: cover;
        background-position: center center;
        background-attachment: fixed;
        color: #F8FAFC;
        font-family: 'Plus Jakarta Sans', sans-serif;
    }}

    /* Hide Streamlit Deploy Button, Menu & Footer */
    .stDeployButton,
    [data-testid="stAppDeployButton"],
    [data-testid="stToolbar"],
    #MainMenu,
    footer {{
        display: none !important;
        visibility: hidden !important;
    }}

    /* Minimal Transparent Header */
    header[data-testid="stHeader"] {{
        background: transparent !important;
    }}

    /* Sidebar Frosted Maritime Panel */
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, rgba(7, 14, 28, 0.90) 0%, rgba(10, 21, 42, 0.92) 100%) !important;
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border-right: 1px solid rgba(212, 175, 55, 0.28);
        box-shadow: 6px 0 28px rgba(0, 0, 0, 0.45);
    }}
    section[data-testid="stSidebar"] * {{
        color: #E2E8F0;
    }}

    /* Executive Hero Banner */
    .hero-wrap {{
        background: linear-gradient(135deg, rgba(11, 22, 44, 0.74) 0%, rgba(18, 36, 68, 0.56) 100%);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(212, 175, 55, 0.38);
        border-radius: 18px;
        padding: 1.75rem 2.2rem;
        margin-bottom: 1.35rem;
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.48), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        position: relative;
        overflow: hidden;
    }}
    .hero-top-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        align-items: center;
        margin-bottom: 0.65rem;
    }}
    .hero-pill {{
        background: rgba(212, 175, 55, 0.16);
        color: #F5C451;
        border: 1px solid rgba(212, 175, 55, 0.45);
        border-radius: 999px;
        padding: 0.22rem 0.85rem;
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
    }}
    .hero-pill-blue {{
        background: rgba(56, 189, 248, 0.14);
        color: #7DD3FC;
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 999px;
        padding: 0.22rem 0.85rem;
        font-size: 0.73rem;
        font-weight: 600;
        letter-spacing: 0.06em;
    }}
    .hero-title {{
        font-family: 'Cinzel', serif;
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #FFFFFF 0%, #FDE68A 55%, #F5C451 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: 0.03em;
        line-height: 1.18;
    }}
    .hero-subtitle {{
        color: #CBD5E1;
        font-size: 0.96rem;
        margin-top: 0.45rem;
        margin-bottom: 0;
        font-weight: 400;
    }}

    /* Luxury KPI Cards */
    .kpi-card {{
        background: linear-gradient(160deg, rgba(12, 24, 46, 0.78) 0%, rgba(8, 17, 34, 0.82) 100%);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-top: 3px solid #D4AF37;
        border-radius: 16px;
        padding: 1.15rem 1.35rem;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.38);
        transition: all 0.22s ease;
    }}
    .kpi-card:hover {{
        transform: translateY(-3px);
        border-color: rgba(245, 196, 81, 0.65);
        box-shadow: 0 14px 32px rgba(212, 175, 55, 0.14);
    }}
    .kpi-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.4rem;
    }}
    .kpi-label {{
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94A3B8;
        font-weight: 700;
    }}
    .kpi-icon {{
        font-size: 1.1rem;
        opacity: 0.9;
    }}
    .kpi-value {{
        font-size: 1.95rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.1;
    }}
    .kpi-sub {{
        font-size: 0.78rem;
        color: #F5C451;
        margin-top: 0.4rem;
        font-weight: 500;
    }}

    /* Section Header Bar */
    .section-bar {{
        background: rgba(10, 20, 38, 0.74);
        backdrop-filter: blur(12px);
        border-left: 4px solid #F5C451;
        border-top: 1px solid rgba(148, 163, 184, 0.18);
        border-right: 1px solid rgba(148, 163, 184, 0.18);
        border-bottom: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.85rem 1.2rem;
        margin-bottom: 0.95rem;
    }}
    .section-bar h4 {{
        margin: 0;
        color: #F8FAFC;
        font-size: 1.05rem;
        font-weight: 700;
    }}
    .section-bar p {{
        margin: 0.2rem 0 0 0;
        color: #94A3B8;
        font-size: 0.82rem;
    }}

    /* Navigation Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        background: rgba(9, 18, 36, 0.78);
        backdrop-filter: blur(14px);
        padding: 0.45rem;
        border-radius: 14px;
        border: 1px solid rgba(212, 175, 55, 0.25);
    }}
    .stTabs [data-baseweb="tab"] {{
        height: 44px;
        border-radius: 10px;
        color: #CBD5E1;
        font-weight: 600;
        font-size: 0.9rem;
        padding: 0 18px;
        transition: all 0.2s ease;
    }}
    .stTabs [data-baseweb="tab"]:hover {{
        color: #FFFFFF;
        background: rgba(255, 255, 255, 0.05);
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, rgba(212, 175, 55, 0.30), rgba(56, 189, 248, 0.20)) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(245, 196, 81, 0.55) !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
    }}

    /* DataFrames & Tables */
    [data-testid="stDataFrame"] {{
        background: rgba(10, 20, 38, 0.80);
        border-radius: 14px;
        padding: 6px;
        border: 1px solid rgba(148, 163, 184, 0.22);
    }}

    /* Primary Action Button */
    .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #F5C451 0%, #D4AF37 100%);
        color: #070D19;
        font-weight: 700;
        letter-spacing: 0.03em;
        border: none;
        border-radius: 12px;
        padding: 0.6rem 1rem;
        box-shadow: 0 6px 18px rgba(212, 175, 55, 0.35);
        transition: all 0.2s ease;
    }}
    .stButton > button[kind="primary"]:hover {{
        background: linear-gradient(135deg, #FDE68A 0%, #F5C451 100%);
        transform: translateY(-1px);
        box-shadow: 0 8px 22px rgba(245, 196, 81, 0.45);
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Load Datasets
# -----------------------------------------------------------------------------
@st.cache_data
def load_datasets():
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
    sub_df = pd.read_csv("gender_submission.csv")
    return train_df, test_df, sub_df

try:
    train, test, gender_submission = load_datasets()
except FileNotFoundError as e:
    st.error(f"Required dataset missing: {e}. Ensure train.csv, test.csv, and gender_submission.csv exist.")
    st.stop()

features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
numeric_features = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
categorical_features = ["Sex", "Embarked"]

def build_preprocessor():
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

@st.cache_resource
def train_and_evaluate(train_df, test_df):
    X = train_df[features]
    y = train_df["Survived"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    dt_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", DecisionTreeClassifier(random_state=42)),
        ]
    )
    dt_pipeline.fit(X_train, y_train)
    dt_preds = dt_pipeline.predict(X_val)
    dt_prob = dt_pipeline.predict_proba(X_val)[:, 1]

    rf_base_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )
    rf_base_pipeline.fit(X_train, y_train)
    rf_base_preds = rf_base_pipeline.predict(X_val)
    rf_base_prob = rf_base_pipeline.predict_proba(X_val)[:, 1]

    rf_tuned_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=500,
                    min_samples_split=5,
                    min_samples_leaf=1,
                    max_features="log2",
                    max_depth=10,
                    class_weight=None,
                    random_state=42,
                ),
            ),
        ]
    )
    rf_tuned_pipeline.fit(X_train, y_train)
    rf_tuned_preds = rf_tuned_pipeline.predict(X_val)
    rf_tuned_prob = rf_tuned_pipeline.predict_proba(X_val)[:, 1]

    final_model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=500,
                    min_samples_split=5,
                    min_samples_leaf=1,
                    max_features="log2",
                    max_depth=10,
                    random_state=42,
                ),
            ),
        ]
    )
    final_model.fit(X, y)

    test_preds = final_model.predict(test_df[features])
    test_probs = final_model.predict_proba(test_df[features])[:, 1]

    def calc_metrics(y_true, y_pred, y_score):
        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred),
            "Recall": recall_score(y_true, y_pred),
            "F1 Score": f1_score(y_true, y_pred),
            "ROC-AUC": roc_auc_score(y_true, y_score),
        }

    metrics_df = pd.DataFrame(
        [
            {"Model": "Decision Tree", **calc_metrics(y_val, dt_preds, dt_prob)},
            {"Model": "Random Forest (200)", **calc_metrics(y_val, rf_base_preds, rf_base_prob)},
            {"Model": "Tuned Random Forest (500)", **calc_metrics(y_val, rf_tuned_preds, rf_tuned_prob)},
        ]
    )

    return {
        "X_val": X_val,
        "y_val": y_val,
        "dt_preds": dt_preds,
        "dt_prob": dt_prob,
        "rf_base_preds": rf_base_preds,
        "rf_base_prob": rf_base_prob,
        "rf_tuned_preds": rf_tuned_preds,
        "rf_tuned_prob": rf_tuned_prob,
        "metrics_df": metrics_df,
        "final_model": final_model,
        "test_preds": test_preds,
        "test_probs": test_probs,
    }

results = train_and_evaluate(train, test)
final_model = results["final_model"]

def style_plotly(fig, height=380):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(10, 20, 38, 0.74)",
        plot_bgcolor="rgba(14, 28, 52, 0.42)",
        font=dict(color="#E2E8F0", family="Plus Jakarta Sans, sans-serif", size=12),
        title_font=dict(color="#FFFFFF", size=15, family="Plus Jakarta Sans, sans-serif"),
        margin=dict(l=22, r=22, t=54, b=24),
        legend=dict(
            bgcolor="rgba(7, 14, 28, 0.70)",
            bordercolor="rgba(212, 175, 55, 0.25)",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.18)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.18)")
    return fig

COLOR_SURVIVED = "#F5C451"   # Maritime Gold
COLOR_PERISHED = "#38BDF8"   # North Atlantic Ice Blue

# -----------------------------------------------------------------------------
# Sidebar: Live Passenger Survival Simulator + Radial Gauge
# -----------------------------------------------------------------------------
st.sidebar.markdown(
    """
    <div style="border-bottom: 1px solid rgba(212, 175, 55, 0.25); padding-bottom: 10px; margin-bottom: 14px;">
        <div style="font-family: 'Cinzel', serif; font-size: 1.15rem; font-weight: 700; color: #F5C451;">🧭 Passenger Simulator</div>
        <div style="font-size: 0.78rem; color: #94A3B8; margin-top: 2px;">Test real-time survival probability on RMS Titanic</div>
    </div>
    """,
    unsafe_allow_html=True,
)

pclass = st.sidebar.selectbox(
    "Ticket Class (Pclass)",
    options=[1, 2, 3],
    format_func=lambda x: {1: "1st Class • Upper Promenade", 2: "2nd Class • Middle Deck", 3: "3rd Class • Lower Steerage"}[x],
    index=0,
)
sex = st.sidebar.radio("Gender (Sex)", options=["female", "male"], horizontal=True)
age = st.sidebar.slider("Age (Years)", min_value=1, max_value=80, value=25)
col_sb1, col_sb2 = st.sidebar.columns(2)
sibsp = col_sb1.number_input("SibSp", min_value=0, max_value=8, value=0, help="Siblings / Spouses aboard")
parch = col_sb2.number_input("Parch", min_value=0, max_value=6, value=0, help="Parents / Children aboard")
fare = st.sidebar.slider("Ticket Fare ($)", min_value=0.0, max_value=515.0, value=80.0, step=2.5)
embarked = st.sidebar.selectbox(
    "Port of Embarkation",
    options=["S", "C", "Q"],
    format_func=lambda x: {"S": "Southampton (S)", "C": "Cherbourg (C)", "Q": "Queenstown (Q)"}[x],
)

passenger_df = pd.DataFrame(
    {
        "Pclass": [pclass],
        "Sex": [sex],
        "Age": [age],
        "SibSp": [sibsp],
        "Parch": [parch],
        "Fare": [fare],
        "Embarked": [embarked],
    }
)
pred = final_model.predict(passenger_df)[0]
prob = final_model.predict_proba(passenger_df)[0][1] * 100

gauge_color = "#10B981" if prob >= 50 else "#EF4444"
fig_gauge = go.Figure(
    go.Indicator(
        mode="gauge+number",
        value=prob,
        number={"suffix": "%", "font": {"size": 28, "color": "#FFFFFF", "family": "Plus Jakarta Sans"}},
        title={"text": "Survival Probability", "font": {"size": 13, "color": "#CBD5E1"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B"},
            "bar": {"color": gauge_color},
            "bgcolor": "rgba(15, 29, 54, 0.6)",
            "borderwidth": 1,
            "bordercolor": "rgba(212, 175, 55, 0.35)",
            "steps": [
                {"range": [0, 40], "color": "rgba(239, 68, 68, 0.16)"},
                {"range": [40, 70], "color": "rgba(245, 196, 81, 0.16)"},
                {"range": [70, 100], "color": "rgba(16, 185, 129, 0.16)"},
            ],
        },
    )
)
fig_gauge.update_layout(
    height=190,
    margin=dict(l=18, r=18, t=36, b=8),
    paper_bgcolor="rgba(0,0,0,0)",
    font={"color": "#E2E8F0"},
)
st.sidebar.plotly_chart(fig_gauge, use_container_width=True)

if pred == 1:
    st.sidebar.markdown(
        """
        <div style="background: rgba(16, 185, 129, 0.16); border: 1px solid rgba(16, 185, 129, 0.55); border-radius: 12px; padding: 11px 14px; text-align: center;">
            <span style="color: #6EE7B7; font-weight: 700; font-size: 0.92rem; letter-spacing: 0.04em;">✅ OUTCOME: LIKELY SURVIVED</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.sidebar.markdown(
        """
        <div style="background: rgba(239, 68, 68, 0.16); border: 1px solid rgba(239, 68, 68, 0.55); border-radius: 12px; padding: 11px 14px; text-align: center;">
            <span style="color: #FCA5A5; font-weight: 700; font-size: 0.92rem; letter-spacing: 0.04em;">⚠️ OUTCOME: HIGH RISK (PERISHED)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# Executive Hero Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-top-row">
            <span class="hero-pill">🚢 CIS313L Lab Project</span>
            <span class="hero-pill-blue">North Atlantic Voyage • April 1912</span>
            <span class="hero-pill-blue">Random Forest & Fairness Analytics</span>
        </div>
        <h1 class="hero-title">RMS Titanic Survival Intelligence</h1>
        <p class="hero-subtitle">Interactive Exploratory Data Analysis, Ensemble Classifier Benchmarking & Demographic Fairness Audit</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Luxury KPI Cards
# -----------------------------------------------------------------------------
survival_rate = train["Survived"].mean() * 100
best_acc = results["metrics_df"]["Accuracy"].max() * 100
best_auc = results["metrics_df"]["ROC-AUC"].max()

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-header">
                <span class="kpi-label">Training Manifest</span>
                <span class="kpi-icon">📋</span>
            </div>
            <div class="kpi-value">{len(train):,}</div>
            <div class="kpi-sub">342 Survived • 549 Perished</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-header">
                <span class="kpi-label">Test Manifest</span>
                <span class="kpi-icon">🧭</span>
            </div>
            <div class="kpi-value">{len(test):,}</div>
            <div class="kpi-sub">Unseen Passenger Records</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-header">
                <span class="kpi-label">Survival Rate</span>
                <span class="kpi-icon">🛟</span>
            </div>
            <div class="kpi-value">{survival_rate:.2f}%</div>
            <div class="kpi-sub">Female: 74.2% • Male: 18.9%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-header">
                <span class="kpi-label">Model Accuracy</span>
                <span class="kpi-icon">🎯</span>
            </div>
            <div class="kpi-value">{best_acc:.2f}%</div>
            <div class="kpi-sub">Peak ROC-AUC: {best_auc:.4f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Main Navigation Tabs
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📊 Voyage & EDA Analytics",
        "🤖 Model Benchmarking",
        "⚖️ Fairness & Feature Drivers",
        "🧪 Test Set Predictions",
        "📋 Manifest & Data Audit",
    ]
)

train_viz = train.copy()
train_viz["Outcome"] = train_viz["Survived"].map({0: "Did Not Survive", 1: "Survived"})
train_viz["Class Label"] = train_viz["Pclass"].map({1: "1st Class", 2: "2nd Class", 3: "3rd Class"})
train_viz["Gender"] = train_viz["Sex"].str.capitalize()

# TAB 1: VOYAGE & EDA ANALYTICS
with tab1:
    c1, c2, c3 = st.columns(3)

    with c1:
        # Sunburst Hierarchy: Class -> Gender -> Survival
        fig_sun = px.sunburst(
            train_viz,
            path=["Class Label", "Gender", "Outcome"],
            title="Survival Hierarchy (Class → Gender → Outcome)",
            color="Outcome",
            color_discrete_map={
                "(?)": "#1E293B",
                "Survived": COLOR_SURVIVED,
                "Did Not Survive": COLOR_PERISHED,
            },
        )
        fig_sun.update_traces(textinfo="label+percent parent")
        st.plotly_chart(style_plotly(fig_sun, 380), use_container_width=True)

    with c2:
        gender_grp = train_viz.groupby(["Gender", "Outcome"]).size().reset_index(name="Passengers")
        fig2 = px.bar(
            gender_grp,
            x="Gender",
            y="Passengers",
            color="Outcome",
            barmode="group",
            title="Passenger Survival by Gender",
            color_discrete_map={"Survived": COLOR_SURVIVED, "Did Not Survive": COLOR_PERISHED},
            text_auto=True,
        )
        st.plotly_chart(style_plotly(fig2, 380), use_container_width=True)

    with c3:
        class_grp = train_viz.groupby(["Class Label", "Outcome"]).size().reset_index(name="Passengers")
        fig3 = px.bar(
            class_grp,
            x="Class Label",
            y="Passengers",
            color="Outcome",
            barmode="group",
            title="Passenger Survival by Ticket Class",
            category_orders={"Class Label": ["1st Class", "2nd Class", "3rd Class"]},
            color_discrete_map={"Survived": COLOR_SURVIVED, "Did Not Survive": COLOR_PERISHED},
            text_auto=True,
        )
        st.plotly_chart(style_plotly(fig3, 380), use_container_width=True)

    c4, c5 = st.columns(2)
    with c4:
        fig4 = px.histogram(
            train_viz.dropna(subset=["Age"]),
            x="Age",
            color="Outcome",
            nbins=28,
            barmode="overlay",
            opacity=0.78,
            title="Age Distribution by Survival Outcome",
            color_discrete_map={"Survived": COLOR_SURVIVED, "Did Not Survive": COLOR_PERISHED},
        )
        st.plotly_chart(style_plotly(fig4, 370), use_container_width=True)

    with c5:
        fig5 = px.box(
            train_viz,
            x="Class Label",
            y="Fare",
            color="Outcome",
            title="Ticket Fare Distribution Across Classes & Survival",
            category_orders={"Class Label": ["1st Class", "2nd Class", "3rd Class"]},
            color_discrete_map={"Survived": COLOR_SURVIVED, "Did Not Survive": COLOR_PERISHED},
        )
        fig5.update_yaxes(range=[0, 280])
        st.plotly_chart(style_plotly(fig5, 370), use_container_width=True)

# TAB 2: MODEL BENCHMARKING
with tab2:
    st.markdown(
        '<div class="section-bar"><h4>Classifier Validation Performance (80/20 Stratified Split)</h4><p>Comparing Decision Tree against Baseline (200 trees) and Hyperparameter-Tuned (500 trees) Random Forest</p></div>',
        unsafe_allow_html=True,
    )
    st.dataframe(
        results["metrics_df"].style.format(
            {
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1 Score": "{:.2%}",
                "ROC-AUC": "{:.4f}",
            }
        ),
        use_container_width=True,
    )

    m_col1, m_col2 = st.columns([1.15, 1])
    with m_col1:
        fig_roc = go.Figure()
        models_roc = [
            ("Decision Tree", results["dt_prob"], "#38BDF8"),
            ("Random Forest (200)", results["rf_base_prob"], "#34D399"),
            ("Tuned Random Forest (500)", results["rf_tuned_prob"], "#F5C451"),
        ]
        for name, probs, col in models_roc:
            fpr, tpr, _ = roc_curve(results["y_val"], probs)
            auc_val = roc_auc_score(results["y_val"], probs)
            fig_roc.add_trace(
                go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC = {auc_val:.3f})", line=dict(color=col, width=3))
            )
        fig_roc.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Guess", line=dict(color="#64748B", dash="dash"))
        )
        fig_roc.update_layout(
            title="ROC-AUC Curve Comparison",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
        )
        st.plotly_chart(style_plotly(fig_roc, 400), use_container_width=True)

    with m_col2:
        # Multi-Metric Radar Chart
        metric_cols = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
        fig_radar = go.Figure()
        radar_colors = ["#38BDF8", "#34D399", "#F5C451"]
        for idx, row in results["metrics_df"].iterrows():
            vals = [row[m] for m in metric_cols]
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=metric_cols + [metric_cols[0]],
                    fill="toself",
                    name=row["Model"],
                    line=dict(color=radar_colors[idx], width=2.5),
                    opacity=0.75,
                )
            )
        fig_radar.update_layout(
            title="Multi-Metric Classifier Radar Profile",
            polar=dict(
                bgcolor="rgba(14, 28, 52, 0.5)",
                radialaxis=dict(visible=True, range=[0.6, 0.9], gridcolor="rgba(148,163,184,0.2)"),
                angularaxis=dict(gridcolor="rgba(148,163,184,0.2)"),
            ),
        )
        st.plotly_chart(style_plotly(fig_radar, 400), use_container_width=True)

    cm1, cm2, cm3 = st.columns(3)
    cms = [
        (cm1, "Decision Tree Matrix", results["dt_preds"], "Blues"),
        (cm2, "Random Forest (200) Matrix", results["rf_base_preds"], "Teal"),
        (cm3, "Tuned Random Forest (500) Matrix", results["rf_tuned_preds"], "YlOrBr"),
    ]
    for container, title, preds, scale in cms:
        with container:
            cm = confusion_matrix(results["y_val"], preds)
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Pred: No (0)", "Pred: Yes (1)"],
                y=["Actual: No (0)", "Actual: Yes (1)"],
                color_continuous_scale=scale,
                title=title,
            )
            fig_cm.update_coloraxes(showscale=False)
            st.plotly_chart(style_plotly(fig_cm, 330), use_container_width=True)

# TAB 3: FAIRNESS & FEATURE DRIVERS
with tab3:
    fairness_df = pd.DataFrame(
        {
            "Sex": results["X_val"]["Sex"].values,
            "Pclass": results["X_val"]["Pclass"].values,
            "Actual": results["y_val"].values,
            "Predicted": results["rf_tuned_preds"],
        }
    )

    f1, f2 = st.columns(2)
    with f1:
        gender_rows = []
        for grp in fairness_df["Sex"].unique():
            sub = fairness_df[fairness_df["Sex"] == grp]
            gender_rows.append(
                {
                    "Gender": grp.capitalize(),
                    "Samples": len(sub),
                    "Accuracy": accuracy_score(sub["Actual"], sub["Predicted"]),
                    "Precision": precision_score(sub["Actual"], sub["Predicted"], zero_division=0),
                    "Recall": recall_score(sub["Actual"], sub["Predicted"], zero_division=0),
                }
            )
        gender_fairness = pd.DataFrame(gender_rows)
        st.markdown('<div class="section-bar"><h4>Subgroup Fairness: Gender</h4><p>Evaluating disparity between male and female validation cohorts</p></div>', unsafe_allow_html=True)
        st.dataframe(
            gender_fairness.style.format({"Accuracy": "{:.2%}", "Precision": "{:.2%}", "Recall": "{:.2%}"}),
            use_container_width=True,
        )
        fig_gf = px.bar(
            gender_fairness.melt(id_vars=["Gender", "Samples"], var_name="Metric", value_name="Score"),
            x="Gender",
            y="Score",
            color="Metric",
            barmode="group",
            title="Accuracy, Precision & Recall by Gender",
            color_discrete_sequence=["#F5C451", "#38BDF8", "#34D399"],
            text_auto=".2f",
        )
        fig_gf.update_yaxes(range=[0, 1.08])
        st.plotly_chart(style_plotly(fig_gf, 360), use_container_width=True)

    with f2:
        class_rows = []
        for grp in sorted(fairness_df["Pclass"].unique()):
            sub = fairness_df[fairness_df["Pclass"] == grp]
            class_rows.append(
                {
                    "Class": f"Class {grp}",
                    "Samples": len(sub),
                    "Accuracy": accuracy_score(sub["Actual"], sub["Predicted"]),
                    "Precision": precision_score(sub["Actual"], sub["Predicted"], zero_division=0),
                    "Recall": recall_score(sub["Actual"], sub["Predicted"], zero_division=0),
                }
            )
        class_fairness = pd.DataFrame(class_rows)
        st.markdown('<div class="section-bar"><h4>Subgroup Fairness: Ticket Class</h4><p>Evaluating predictive consistency across 1st, 2nd & 3rd class cabins</p></div>', unsafe_allow_html=True)
        st.dataframe(
            class_fairness.style.format({"Accuracy": "{:.2%}", "Precision": "{:.2%}", "Recall": "{:.2%}"}),
            use_container_width=True,
        )
        fig_cf = px.bar(
            class_fairness.melt(id_vars=["Class", "Samples"], var_name="Metric", value_name="Score"),
            x="Class",
            y="Score",
            color="Metric",
            barmode="group",
            title="Accuracy, Precision & Recall by Passenger Class",
            color_discrete_sequence=["#F5C451", "#38BDF8", "#34D399"],
            text_auto=".2f",
        )
        fig_cf.update_yaxes(range=[0, 1.08])
        st.plotly_chart(style_plotly(fig_cf, 360), use_container_width=True)

    rf_clf = final_model.named_steps["classifier"]
    feat_names = final_model.named_steps["preprocessor"].get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feat_names]
    imp_df = pd.DataFrame(
        {"Feature": clean_names, "Importance": rf_clf.feature_importances_}
    ).sort_values(by="Importance", ascending=True)

    fig_imp = px.bar(
        imp_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Random Forest Feature Importance Drivers",
        color="Importance",
        color_continuous_scale=["#38BDF8", "#F5C451"],
        text=imp_df["Importance"].map(lambda v: f"{v:.3f}"),
    )
    fig_imp.update_coloraxes(showscale=False)
    st.plotly_chart(style_plotly(fig_imp, 420), use_container_width=True)

# TAB 4: TEST SET PREDICTIONS
with tab4:
    test_output = test[["PassengerId", "Name", "Pclass", "Sex", "Age", "Fare"]].copy()
    test_output["Predicted_Survived"] = results["test_preds"]
    test_output["Outcome"] = test_output["Predicted_Survived"].map({1: "Survived", 0: "Did Not Survive"})
    test_output["Survival_Probability (%)"] = (results["test_probs"] * 100).round(2)
    test_output["Gender_Baseline"] = gender_submission["Survived"]

    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Predicted Survivors</span><span class="kpi-icon">✅</span></div>
                <div class="kpi-value">{int(test_output['Predicted_Survived'].sum())}</div>
                <div class="kpi-sub">Out of 418 Test Passengers</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with t2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Predicted Perished</span><span class="kpi-icon">🌊</span></div>
                <div class="kpi-value">{int((test_output['Predicted_Survived'] == 0).sum())}</div>
                <div class="kpi-sub">{(1 - test_output['Predicted_Survived'].mean()) * 100:.1f}% of Test Set</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with t3:
        agreement = (test_output["Predicted_Survived"] == test_output["Gender_Baseline"]).mean() * 100
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Baseline Alignment</span><span class="kpi-icon">📊</span></div>
                <div class="kpi-value">{agreement:.2f}%</div>
                <div class="kpi-sub">Match with gender_submission.csv</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # Interactive Filters for Test Manifest
    flt1, flt2, flt3 = st.columns(3)
    outcome_filter = flt1.selectbox("Filter by Predicted Outcome", ["All", "Survived", "Did Not Survive"])
    class_filter = flt2.multiselect("Filter by Ticket Class", [1, 2, 3], default=[1, 2, 3])
    gender_filter = flt3.multiselect("Filter by Gender", ["female", "male"], default=["female", "male"])

    filtered_test = test_output[
        (test_output["Pclass"].isin(class_filter)) & (test_output["Sex"].isin(gender_filter))
    ]
    if outcome_filter != "All":
        filtered_test = filtered_test[filtered_test["Outcome"] == outcome_filter]

    st.dataframe(filtered_test, use_container_width=True)

    submission_csv = (
        test_output[["PassengerId", "Predicted_Survived"]]
        .rename(columns={"Predicted_Survived": "Survived"})
        .to_csv(index=False)
        .encode("utf-8")
    )
    st.download_button(
        label="⬇️ Download Kaggle Submission CSV",
        data=submission_csv,
        file_name="titanic_final_submission.csv",
        mime="text/csv",
    )

# TAB 5: MANIFEST & DATA AUDIT
with tab5:
    st.markdown('<div class="section-bar"><h4>Training Dataset Preview (First 15 Records)</h4><p>Raw passenger manifest features before preprocessing pipeline</p></div>', unsafe_allow_html=True)
    st.dataframe(train.head(15), use_container_width=True)

    s1, s2 = st.columns(2)
    with s1:
        st.markdown('<div class="section-bar"><h4>Numerical Feature Statistics</h4><p>Summary distribution across 891 records</p></div>', unsafe_allow_html=True)
        st.dataframe(train[numeric_features].describe().T, use_container_width=True)
    with s2:
        st.markdown('<div class="section-bar"><h4>Missing Data Audit</h4><p>Null count and percentage across columns</p></div>', unsafe_allow_html=True)
        missing_df = pd.DataFrame(
            {
                "Missing Count": train.isnull().sum(),
                "Missing (%)": (train.isnull().mean() * 100).round(2),
            }
        )
        st.dataframe(missing_df, use_container_width=True)
