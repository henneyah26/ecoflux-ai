from __future__ import annotations

from pathlib import Path
from typing import Any
import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from cloud_obs import get_data_path
from agent import config as agent_config, render_agent

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:  # The app can still run with Random Forest.
    XGBRegressor = None
    XGBOOST_AVAILABLE = False


APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "dataset.csv"
APP_TITLE = "ECOFLUX AI"
NAVY = "#F3F8F5"
PANEL = "#FFFFFF"
CYAN = "#0E8C99"
TEAL = "#0F7A5A"
BLUE = "#2F6FB0"
AMBER = "#E0A100"
RED = "#C2413B"
MUTED = "#52665E"

NUMERIC_FEATURES = [
    "elapsed_min",
    "inlet_co2_pct",
    "outlet_co2_pct",
    "temperature_c",
    "relative_humidity_pct",
    "pressure_kpa",
    "delta_pressure_kpa",
    "flow_l_min",
    "adsorbent_mass_g",
]
CATEGORICAL_FEATURES = ["adsorbent"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "remaining_time_min"


# -----------------------------------------------------------------------------
# App configuration and visual system
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Ecoflux AI | CO₂ Capture Intelligence",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Sora:wght@600;700&display=swap');
html, body, .stApp { font-family:'IBM Plex Sans',sans-serif; }
.block-container { padding-top:3.5rem; padding-bottom:3rem; max-width:1400px; }
h1,h2,h3,.ef-title,.ef-section,.ef-brand-name { font-family:'Sora',sans-serif !important; }
.ef-brand { display:flex; align-items:center; gap:12px; padding:4px 0 18px; }
.ef-brand-mark { width:40px; height:40px; display:flex; align-items:center; justify-content:center; border-radius:50% 50% 50% 6px; background:#7BE0AD; color:#0D3B2E; font-weight:700; font-size:18px; }
.ef-brand-name { color:#fff; font-weight:700; font-size:16px; }
.ef-brand-sub { color:#B7D4C6; font-size:11px; }
.ef-eyebrow { color:#0F7A5A; font-size:13px; font-weight:600; margin-bottom:4px; }
.ef-title { color:#12261F; font-size:clamp(1.7rem,3vw,2.4rem); font-weight:700; line-height:1.15; }
.ef-title::after { content:""; display:block; width:140px; height:5px; border-radius:3px; margin:10px 0 12px; background:linear-gradient(90deg,#0F7A5A 0 60%,#E0A100 60% 85%,#C2413B 85%); }
.ef-subtitle { color:#52665E; font-size:15px; max-width:75ch; line-height:1.6; margin-bottom:18px; }
.ef-banner { background:#FFF6DD; border-left:4px solid #E0A100; color:#634A00; border-radius:6px; padding:11px 14px; font-size:13px; margin:6px 0 18px; }
.ef-card { background:#fff; border:1px solid #D8E5DE; border-radius:12px; padding:18px; }
.ef-card-label { color:#52665E; font-size:13px; font-weight:600; }
.ef-card-value { color:#12261F; font-family:'Sora',sans-serif; font-size:26px; font-weight:700; margin-top:8px; }
.ef-card-foot,.ef-muted { color:#52665E; font-size:12px; }
.ef-section { color:#12261F; font-weight:600; font-size:17px; margin:18px 0 8px; }
.ef-tag,.ef-status { display:inline-block; padding:4px 10px; border-radius:999px; font-size:11px; font-weight:600; }
.ef-tag { background:#7BE0AD; color:#0D3B2E; }
.ef-status-demo { color:#8A2420; background:#FBE3E1; }
.ef-status-off { color:#0B5C43; background:#DDF3E8; }
[data-testid="stMetric"] { background:#fff; border:1px solid #D8E5DE; border-top:4px solid #0F7A5A; border-radius:10px; padding:14px 16px; }
[data-testid="stMetricLabel"] { color:#52665E; }
[data-testid="stMetricValue"] { color:#12261F; font-family:'Sora',sans-serif; }
[data-testid="stPlotlyChart"] { background:#fff; border:1px solid #D8E5DE; border-radius:12px; padding:6px; }
footer { visibility:hidden; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Data loading and transformations
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    numeric_cols = [
        "elapsed_min", "inlet_co2_pct", "outlet_co2_pct", "breakthrough_ratio",
        "capture_efficiency_pct", "temperature_c", "relative_humidity_pct",
        "pressure_kpa", "delta_pressure_kpa", "flow_l_min", "adsorbent_mass_g",
        "breakthrough_time_min", "remaining_time_min", "breakthrough_flag",
        "co2_captured_g_cumulative", "recovery_efficiency_pct",
        "regeneration_energy_wh_cycle",
    ]
    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data.sort_values(["timestamp", "experiment_id"]).reset_index(drop=True)


def cycle_summary(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return pd.DataFrame()
    results: list[dict[str, Any]] = []
    for experiment_id, group in data.groupby("experiment_id"):
        group = group.sort_values("elapsed_min")
        first = group.iloc[0]
        last = group.iloc[-1]
        before_breakthrough = group[group["breakthrough_ratio"] < 0.10]
        captured_g = float(last["co2_captured_g_cumulative"])
        adsorbent_mass_g = float(first["adsorbent_mass_g"])
        recovered_g = captured_g * float(first["recovery_efficiency_pct"]) / 100.0
        energy_wh = float(first["regeneration_energy_wh_cycle"])
        results.append(
            {
                "experiment_id": experiment_id,
                "timestamp": first["timestamp"],
                "adsorbent": first["adsorbent"],
                "breakthrough_time_min": float(first["breakthrough_time_min"]),
                "adsorbent_mass_g": adsorbent_mass_g,
                "capacity_g_kg": captured_g / max(adsorbent_mass_g / 1000.0, 1e-9),
                "co2_captured_g": captured_g,
                "co2_recovered_g": recovered_g,
                "recovery_efficiency_pct": float(first["recovery_efficiency_pct"]),
                "energy_wh": energy_wh,
                "energy_wh_per_g_recovered": energy_wh / max(recovered_g, 1e-9),
                "mean_capture_efficiency_pct": float(before_breakthrough["capture_efficiency_pct"].mean()) if not before_breakthrough.empty else float(group["capture_efficiency_pct"].mean()),
                "max_delta_pressure_kpa": float(group["delta_pressure_kpa"].max()),
                "data_origin": str(first["data_origin"]),
            }
        )
    return pd.DataFrame(results).sort_values("timestamp").reset_index(drop=True)


def apply_global_filters(data: pd.DataFrame) -> pd.DataFrame:
    filtered = data.copy()
    selected_materials = st.session_state.get("filter_materials", list(sorted(data["adsorbent"].dropna().unique())))
    if selected_materials:
        filtered = filtered[filtered["adsorbent"].isin(selected_materials)]
    date_range = st.session_state.get("filter_dates")
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
        filtered = filtered[(filtered["timestamp"] >= start) & (filtered["timestamp"] < end)]
    selected_experiment = st.session_state.get("filter_experiment", "Toutes les expériences")
    if selected_experiment != "Toutes les expériences":
        filtered = filtered[filtered["experiment_id"] == selected_experiment]
    return filtered.reset_index(drop=True)


def moneyless_number(value: float, decimals: int = 1) -> str:
    return f"{value:,.{decimals}f}".replace(",", " ")


def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='ef-eyebrow'>{eyebrow}</div><div class='ef-title'>{title}</div><div class='ef-subtitle'>{subtitle}</div>",
        unsafe_allow_html=True,
    )


def section(title: str, caption: str | None = None) -> None:
    st.markdown(f"<div class='ef-section'>{title}</div>", unsafe_allow_html=True)
    if caption:
        st.caption(caption)


def metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"<div class='ef-card'><div class='ef-card-label'>{label}</div><div class='ef-card-value'>{value}</div><div class='ef-card-foot'>{note}</div></div>",
        unsafe_allow_html=True,
    )


def style_figure(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="IBM Plex Sans, sans-serif", color="#12261F", size=11),
        margin=dict(l=18, r=18, t=35, b=18),
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="#12261F", font_color="#FFFFFF"),
    )
    fig.update_xaxes(gridcolor="rgba(18,38,31,.09)", zerolinecolor="rgba(18,38,31,.15)")
    fig.update_yaxes(gridcolor="rgba(18,38,31,.09)", zerolinecolor="rgba(18,38,31,.15)")
    return fig


@st.cache_resource(show_spinner="Entraînement du modèle de démonstration...")
def train_demo_model(model_name: str, path: str):
    data = load_dataset(path)
    clean = data.dropna(subset=MODEL_FEATURES + [TARGET, "experiment_id"]).copy()
    X = clean[MODEL_FEATURES]
    y = clean[TARGET]
    groups = clean["experiment_id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    numeric_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("categorical", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    if model_name == "XGBoost":
        if not XGBOOST_AVAILABLE:
            raise RuntimeError("XGBoost n'est pas installé. Installez les dépendances de requirements.txt.")
        regressor = XGBRegressor(
            n_estimators=280,
            max_depth=4,
            learning_rate=0.045,
            subsample=0.90,
            colsample_bytree=0.90,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )
    else:
        regressor = RandomForestRegressor(
            n_estimators=260,
            max_features=0.90,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])
    pipeline.fit(X_train, y_train)
    predictions = np.maximum(0, pipeline.predict(X_test))
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_experiments": int(clean.iloc[train_idx]["experiment_id"].nunique()),
        "test_experiments": int(clean.iloc[test_idx]["experiment_id"].nunique()),
    }
    evaluation = pd.DataFrame(
        {
            "Temps restant réel (min)": y_test.to_numpy(),
            "Temps restant prédit (min)": predictions,
            "Experiment": clean.iloc[test_idx]["experiment_id"].to_numpy(),
        }
    )
    return pipeline, metrics, evaluation


def predict_remaining(model, values: dict[str, Any]) -> float:
    frame = pd.DataFrame([values], columns=MODEL_FEATURES)
    prediction = float(model.predict(frame)[0])
    return max(0.0, prediction)


def no_data_message() -> None:
    st.warning("Aucune donnée ne correspond aux filtres sélectionnés. Modifiez les filtres dans la barre latérale.")


# -----------------------------------------------------------------------------
# Pages
# -----------------------------------------------------------------------------
def page_overview() -> None:
    data = st.session_state.get("filtered_data", pd.DataFrame())
    if data.empty:
        no_data_message()
        return
    page_header("Pilotage du procédé", "Vue générale", "Une lecture synthétique des performances de capture, des conditions de fonctionnement et de l'état des essais.")
    st.markdown("<div class='ef-banner'><b>MODE DÉMONSTRATION — DONNÉES SIMULÉES.</b> Les valeurs affichées servent à tester l'interface et le pipeline IA. Elles ne constituent pas des résultats expérimentaux d'Ecoflux.</div>", unsafe_allow_html=True)

    summary = cycle_summary(data)
    last = data.sort_values("timestamp").iloc[-1]
    total_captured = float(summary["co2_captured_g"].sum()) if not summary.empty else 0.0
    mean_capture = float(summary["mean_capture_efficiency_pct"].mean()) if not summary.empty else 0.0
    mean_breakthrough = float(summary["breakthrough_time_min"].mean()) if not summary.empty else 0.0
    total_recovered = float(summary["co2_recovered_g"].sum()) if not summary.empty else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("CO₂ adsorbé cumulé", f"{moneyless_number(total_captured, 2)} g", help="Somme des masses capturées estimées dans les cycles simulés.")
    with k2:
        st.metric("Efficacité moyenne avant percée", f"{mean_capture:.1f} %")
    with k3:
        st.metric("Temps moyen avant percée", f"{mean_breakthrough:.1f} min")
    with k4:
        st.metric("CO₂ récupérable estimé", f"{moneyless_number(total_recovered, 2)} g", help="Calcul illustratif à partir du rendement de récupération simulé.")

    st.write("")
    latest_exp = str(last["experiment_id"])
    latest_cycle = data[data["experiment_id"] == latest_exp].sort_values("elapsed_min")
    c1, c2 = st.columns([1.55, 1])
    with c1:
        section("Évolution du CO₂ — dernier essai du filtre", f"Essai {latest_exp} · {last['adsorbent']}")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=latest_cycle["elapsed_min"], y=latest_cycle["inlet_co2_pct"], name="CO₂ entrée", line=dict(color=BLUE, width=2.2)))
        fig.add_trace(go.Scatter(x=latest_cycle["elapsed_min"], y=latest_cycle["outlet_co2_pct"], name="CO₂ sortie", line=dict(color=TEAL, width=2.6)))
        fig.update_layout(xaxis_title="Temps écoulé (min)", yaxis_title="Concentration CO₂ (%)")
        st.plotly_chart(style_figure(fig, 360), width="stretch")
    with c2:
        section("Répartition des temps de percée", "Comparaison descriptive des essais affichés.")
        if not summary.empty:
            fig2 = px.box(summary, x="adsorbent", y="breakthrough_time_min", color="adsorbent", color_discrete_map={"Zéolite 13X": TEAL, "Charbon actif": BLUE}, points="all")
            fig2.update_layout(xaxis_title="Adsorbant", yaxis_title="Temps avant percée (min)", showlegend=False)
            st.plotly_chart(style_figure(fig2, 360), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        section("État de la dernière mesure", "La dernière ligne du jeu de données filtré — pas une télémétrie en direct.")
        ratio = float(last["breakthrough_ratio"])
        status = "Seuil de percée atteint" if ratio >= 0.10 else "Avant le seuil de percée"
        color = RED if ratio >= 0.10 else TEAL
        fig3 = go.Figure(go.Indicator(mode="gauge+number", value=ratio * 100, number={"suffix": "%", "font": {"color": "#12261F"}}, title={"text": "CO₂ sortie / CO₂ entrée", "font": {"color": MUTED}}, gauge={"axis": {"range": [0, 100], "tickcolor": MUTED}, "bar": {"color": color}, "steps": [{"range": [0, 10], "color": "rgba(15,122,90,.18)"}, {"range": [10, 100], "color": "rgba(194,65,59,.14)"}], "threshold": {"line": {"color": AMBER, "width": 3}, "thickness": 0.8, "value": 10}}))
        st.plotly_chart(style_figure(fig3, 300), width="stretch")
        st.markdown(f"<span class='ef-status {'ef-status-demo' if ratio >= 0.10 else 'ef-status-off'}'>{status.upper()}</span>", unsafe_allow_html=True)
    with c4:
        section("Indicateurs des cycles", "Synthèse calculée par expérience.")
        if not summary.empty:
            display = summary[["experiment_id", "adsorbent", "breakthrough_time_min", "capacity_g_kg", "energy_wh_per_g_recovered"]].copy()
            display.columns = ["Essai", "Adsorbant", "Percée (min)", "Capacité (g/kg)", "Énergie (Wh/g récupéré)"]
            st.dataframe(display.sort_values("Essai", ascending=False), width="stretch", hide_index=True, height=285)


def page_monitoring() -> None:
    data = st.session_state.get("filtered_data", pd.DataFrame())
    if data.empty:
        no_data_message()
        return
    page_header("Surveillance du banc", "Monitoring des capteurs", "Explore les séries temporelles d'un essai : concentrations, conditions opératoires et perte de charge.")
    experiments = sorted(data["experiment_id"].unique().tolist())
    default_exp = experiments[-1]
    exp = st.selectbox("Expérience à analyser", experiments, index=experiments.index(default_exp), key="monitor_experiment")
    cycle = data[data["experiment_id"] == exp].sort_values("elapsed_min")
    last = cycle.iloc[-1]
    a, b, c, d = st.columns(4)
    a.metric("Adsorbant", str(last["adsorbent"] ))
    b.metric("CO₂ entrée", f"{last['inlet_co2_pct']:.2f} %")
    c.metric("CO₂ sortie", f"{last['outlet_co2_pct']:.2f} %")
    d.metric("Perte de charge max.", f"{cycle['delta_pressure_kpa'].max():.3f} kPa")

    section("Concentrations et percée", "Le seuil de percée illustratif est défini à Csortie / Centrée = 0,10 ; à confirmer expérimentalement par l'équipe.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cycle["elapsed_min"], y=cycle["inlet_co2_pct"], name="CO₂ entrée (%)", line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=cycle["elapsed_min"], y=cycle["outlet_co2_pct"], name="CO₂ sortie (%)", line=dict(color=TEAL, width=2.5)))
    fig.update_layout(xaxis_title="Temps (min)", yaxis_title="Concentration (%)")
    st.plotly_chart(style_figure(fig, 380), width="stretch")

    section("Conditions opératoires")
    variable_options = {
        "Température (°C)": "temperature_c",
        "Humidité relative (%)": "relative_humidity_pct",
        "Débit (L/min)": "flow_l_min",
        "Pression (kPa)": "pressure_kpa",
        "Différence de pression (kPa)": "delta_pressure_kpa",
        "Efficacité de capture (%)": "capture_efficiency_pct",
        "Rapport de percée": "breakthrough_ratio",
    }
    selected_label = st.selectbox("Paramètre à visualiser", list(variable_options.keys()), key="monitor_variable")
    selected_col = variable_options[selected_label]
    fig2 = px.line(cycle, x="elapsed_min", y=selected_col, markers=True)
    fig2.update_traces(line_color=CYAN, marker=dict(size=4))
    fig2.update_layout(xaxis_title="Temps (min)", yaxis_title=selected_label, showlegend=False)
    st.plotly_chart(style_figure(fig2, 310), width="stretch")

    st.download_button(
        "Télécharger les mesures de cet essai (CSV)",
        cycle.to_csv(index=False).encode("utf-8"),
        file_name=f"{exp.lower()}_mesures.csv",
        mime="text/csv",
    )


def page_comparison() -> None:
    data = st.session_state.get("filtered_data", pd.DataFrame())
    summary = cycle_summary(data)
    if summary.empty:
        no_data_message()
        return
    page_header("Analyse comparative", "Comparaison des adsorbants", "Compare les indicateurs calculés sur les cycles simulés de zéolite 13X et de charbon actif.")
    st.markdown("<div class='ef-banner'><b>INTERPRÉTATION :</b> les différences observées proviennent des paramètres et hypothèses du générateur synthétique. Elles ne permettent pas de conclure qu'un matériau est meilleur en laboratoire.</div>", unsafe_allow_html=True)

    cols = ["breakthrough_time_min", "capacity_g_kg", "mean_capture_efficiency_pct", "energy_wh_per_g_recovered", "recovery_efficiency_pct", "max_delta_pressure_kpa"]
    labels = {
        "breakthrough_time_min": "Temps avant percée (min)",
        "capacity_g_kg": "Capacité estimée (g/kg)",
        "mean_capture_efficiency_pct": "Efficacité moyenne avant percée (%)",
        "energy_wh_per_g_recovered": "Énergie (Wh/g récupéré)",
        "recovery_efficiency_pct": "Récupération (%)",
        "max_delta_pressure_kpa": "Perte de charge max. (kPa)",
    }
    chosen = st.selectbox("Indicateur de comparaison", cols, format_func=lambda x: labels[x], key="comparison_metric")
    fig = px.box(summary, x="adsorbent", y=chosen, color="adsorbent", points="all", color_discrete_map={"Zéolite 13X": TEAL, "Charbon actif": BLUE})
    fig.update_layout(xaxis_title="Adsorbant", yaxis_title=labels[chosen], showlegend=False)
    st.plotly_chart(style_figure(fig, 390), width="stretch")

    section("Synthèse statistique par matériau")
    stats = summary.groupby("adsorbent")[cols].agg(["mean", "std", "min", "max"]).round(3)
    st.dataframe(stats, width="stretch")
    section("Cycles disponibles")
    st.dataframe(summary, width="stretch", hide_index=True)


def page_prediction() -> None:
    page_header("Intelligence artificielle", "Prédiction de saturation", "Entraîne et évalue un modèle de démonstration, puis teste une estimation sur des conditions opératoires choisies.")
    st.markdown("<div class='ef-banner'><b>DONNÉES SIMULÉES :</b> les métriques ci-dessous évaluent uniquement le comportement du modèle sur le dataset synthétique fourni. Elles ne représentent pas une validation scientifique du prototype réel.</div>", unsafe_allow_html=True)

    model_choice = st.radio("Modèle à évaluer", ["Random Forest", "XGBoost"], horizontal=True, key="model_choice")
    if model_choice == "XGBoost" and not XGBOOST_AVAILABLE:
        st.error("XGBoost n'est pas disponible. Installe les dépendances avec : pip install -r requirements.txt")
        return

    try:
        with st.spinner("Entraînement et évaluation par groupes d'expériences..."):
            model, metrics, evaluation = train_demo_model(model_choice, st.session_state["data_path"])
    except Exception as exc:
        st.error(f"Impossible d'entraîner le modèle : {exc}")
        return

    section("Performance sur des expériences jamais vues pendant l'entraînement", "La séparation est faite par identifiant d'expérience afin d'éviter de répartir les points d'un même cycle entre train et test.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE", f"{metrics['mae']:.2f} min")
    m2.metric("RMSE", f"{metrics['rmse']:.2f} min")
    m3.metric("R²", f"{metrics['r2']:.3f}")
    m4.metric("Expériences test", str(metrics["test_experiments"]))
    st.caption(f"Échantillons : {metrics['train_rows']} entraînement · {metrics['test_rows']} test · {metrics['train_experiments']} essais train · {metrics['test_experiments']} essais test.")

    c1, c2 = st.columns(2)
    with c1:
        section("Prédit vs réel", "Chaque point représente une mesure d'un essai du jeu de test.")
        fig = px.scatter(evaluation, x="Temps restant réel (min)", y="Temps restant prédit (min)", color="Experiment", opacity=0.65)
        upper = max(float(evaluation.iloc[:, :2].max().max()), 1.0)
        fig.add_trace(go.Scatter(x=[0, upper], y=[0, upper], mode="lines", name="Prédiction parfaite", line=dict(color=AMBER, dash="dash")))
        st.plotly_chart(style_figure(fig, 340), width="stretch")
    with c2:
        section("Distribution des erreurs")
        evaluation["Erreur absolue (min)"] = (evaluation["Temps restant réel (min)"] - evaluation["Temps restant prédit (min)"]).abs()
        fig2 = px.histogram(evaluation, x="Erreur absolue (min)", nbins=24, color_discrete_sequence=[CYAN])
        fig2.update_layout(xaxis_title="Erreur absolue (min)", yaxis_title="Nombre de mesures")
        st.plotly_chart(style_figure(fig2, 340), width="stretch")

    section("Tester une nouvelle condition opératoire")
    st.write("Saisis un scénario pour obtenir une estimation illustrative. Les valeurs doivent rester dans le domaine couvert par les essais.")
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            adsorbent = st.selectbox("Adsorbant", ["Zéolite 13X", "Charbon actif"])
            elapsed = st.number_input("Temps écoulé (min)", min_value=0.0, max_value=180.0, value=25.0, step=1.0)
            inlet = st.number_input("CO₂ entrée (%)", min_value=5.0, max_value=20.0, value=12.0, step=0.5)
        with c2:
            outlet = st.number_input("CO₂ sortie (%)", min_value=0.0, max_value=20.0, value=0.8, step=0.1)
            temperature = st.number_input("Température (°C)", min_value=10.0, max_value=60.0, value=27.0, step=1.0)
            humidity = st.number_input("Humidité relative (%)", min_value=0.0, max_value=100.0, value=35.0, step=1.0)
        with c3:
            pressure = st.number_input("Pression (kPa)", min_value=80.0, max_value=160.0, value=110.0, step=1.0)
            flow = st.number_input("Débit (L/min)", min_value=0.5, max_value=10.0, value=4.5, step=0.1)
            delta_p = st.number_input("Différence de pression (kPa)", min_value=0.0, max_value=2.0, value=0.10, step=0.01)
        mass = st.number_input("Masse d'adsorbant (g)", min_value=20.0, max_value=300.0, value=100.0, step=5.0)
        submitted = st.form_submit_button("Estimer le temps restant", type="primary")
    if submitted:
        features = {
            "elapsed_min": elapsed,
            "inlet_co2_pct": inlet,
            "outlet_co2_pct": outlet,
            "temperature_c": temperature,
            "relative_humidity_pct": humidity,
            "pressure_kpa": pressure,
            "delta_pressure_kpa": delta_p,
            "flow_l_min": flow,
            "adsorbent_mass_g": mass,
            "adsorbent": adsorbent,
        }
        estimate = predict_remaining(model, features)
        relative_ratio = outlet / max(inlet, 1e-9)
        st.markdown("<div class='ef-section'>Résultat de la prédiction</div>", unsafe_allow_html=True)
        r1, r2 = st.columns(2)
        with r1:
            st.metric("Temps restant estimé", f"{estimate:.1f} min")
        with r2:
            st.metric("Rapport CO₂ sortie / entrée", f"{relative_ratio * 100:.1f} %")
        if relative_ratio >= 0.10 or estimate <= 5:
            st.warning("Scénario proche ou au-delà du seuil de percée de démonstration. Préparer une vérification opérateur et envisager la régénération selon le protocole validé.")
        else:
            st.success("Le scénario est sous le seuil de percée de démonstration. Continuer la surveillance et réévaluer à chaque nouvelle mesure.")
        st.caption("Cette estimation est produite par un modèle entraîné sur des données synthétiques. Elle ne doit pas commander un équipement ni être utilisée comme consigne expérimentale réelle.")

    with st.expander("Comprendre le protocole d'évaluation"):
        st.markdown("""
        - Cible : temps restant avant le seuil de percée défini dans le générateur de démonstration.
        - Variables : concentrations, température, humidité, pression, débit, perte de charge, masse et type d'adsorbant.
        - Validation : séparation par `experiment_id` avec `GroupShuffleSplit`.
        - Métriques : MAE, RMSE et R².
        - Étape indispensable avant compétition : remplacer le dataset synthétique par plusieurs cycles expérimentaux indépendants et refaire l'évaluation.
        """)


def page_experiments() -> None:
    data = st.session_state.get("filtered_data", pd.DataFrame())
    summary = cycle_summary(data)
    if data.empty:
        no_data_message()
        return
    page_header("Traçabilité expérimentale", "Données & expériences", "Explore les mesures, consulte les métadonnées des essais et exporte les données utilisées par l'application.")
    st.markdown("<div class='ef-banner'><b>PROVENANCE :</b> dataset généré artificiellement pour la démonstration du logiciel. Aucun point ne provient encore d'un banc Ecoflux réel.</div>", unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric("Nombre de mesures", f"{len(data):,}".replace(",", " "))
    b.metric("Nombre d'expériences", str(data["experiment_id"].nunique()))
    c.metric("Matériaux", str(data["adsorbent"].nunique()))

    section("Résumé des expériences")
    st.dataframe(summary, width="stretch", hide_index=True, height=280)
    section("Mesures détaillées")
    columns = [
        "timestamp", "experiment_id", "adsorbent", "elapsed_min", "inlet_co2_pct",
        "outlet_co2_pct", "capture_efficiency_pct", "temperature_c",
        "relative_humidity_pct", "pressure_kpa", "delta_pressure_kpa", "flow_l_min",
        "breakthrough_ratio", "remaining_time_min", "co2_captured_g_cumulative", "data_origin",
    ]
    st.dataframe(data[columns], width="stretch", hide_index=True, height=390)
    st.download_button("Télécharger les mesures filtrées (CSV)", data.to_csv(index=False).encode("utf-8"), file_name="ecoflux_dataset_filtre.csv", mime="text/csv")
    st.download_button("Télécharger le résumé des expériences (CSV)", summary.to_csv(index=False).encode("utf-8"), file_name="ecoflux_resume_experiences.csv", mime="text/csv")


def page_assistant() -> None:
    data = st.session_state.get("filtered_data", pd.DataFrame())
    if data.empty:
        no_data_message()
        return
    page_header("Aide à la décision", "Ecoflux Assistant", "Une démonstration locale de réponses basées sur les indicateurs du dataset et le modèle prédictif.")
    cfg = agent_config()
    if cfg:
        render_agent(cfg, data)
        return
    st.markdown("<div class='ef-banner'><b>ASSISTANT DE DÉMONSTRATION :</b> cet espace utilise des règles locales et le modèle de démonstration. Il n'est pas encore connecté à un LLM ni à un AI Agent Huawei Cloud.</div>", unsafe_allow_html=True)
    questions = [
        "Quel est l'état de la dernière mesure ?",
        "Quel adsorbant présente le temps de percée moyen le plus élevé dans les données filtrées ?",
        "Quelle est la quantité de CO₂ récupérable estimée ?",
        "Quelles vérifications effectuer avant une régénération ?",
    ]
    question = st.selectbox("Choisir une question", questions)
    if st.button("Analyser", type="primary"):
        last = data.sort_values("timestamp").iloc[-1]
        summary = cycle_summary(data)
        if question == questions[0]:
            ratio = float(last["breakthrough_ratio"])
            state = "seuil de percée atteint" if ratio >= 0.10 else "avant le seuil de percée"
            response = f"La dernière mesure enregistrée concerne {last['experiment_id']} ({last['adsorbent']}). Le rapport CO₂ sortie/entrée est de {ratio * 100:.1f} %. Selon le seuil illustratif de 10 %, l'état est : {state}. Cette donnée appartient au dataset simulé."
        elif question == questions[1]:
            means = summary.groupby("adsorbent")["breakthrough_time_min"].mean().sort_values(ascending=False)
            response = "Temps moyen avant percée dans les données filtrées : " + "; ".join([f"{idx}: {val:.1f} min" for idx, val in means.items()]) + ". Ces résultats reflètent les hypothèses du générateur synthétique et ne constituent pas une conclusion expérimentale."
        elif question == questions[2]:
            response = f"La quantité de CO₂ récupérable estimée à partir des rendements de récupération simulés est de {summary['co2_recovered_g'].sum():.2f} g. Une mesure réelle nécessiterait de quantifier le CO₂ désorbé et sa pureté."
        else:
            response = "Avant toute régénération : vérifier la concentration de sortie, la température et la pression du lit, la ventilation et la détection indépendante du CO, le circuit fermé de récupération, les limites de sécurité et la procédure opératoire approuvée. L'assistant ne commande aucun équipement."
        st.markdown("<div class='ef-card'><div class='ef-card-label'>ANALYSE ECOFLUX</div><div style='color:#12261F;font-size:15px;line-height:1.7;margin-top:12px'>" + response + "</div></div>", unsafe_allow_html=True)


def page_cloud() -> None:
    page_header("Infrastructure & intégration", "Huawei Cloud readiness", "Architecture cible, statut de configuration et éléments nécessaires à la connexion réelle des services cloud.")
    obs_ok = st.session_state.get("obs_ok", False)
    message = "OBS est connecté. Les autres services ne sont pas encore configurés." if obs_ok else "MODE LOCAL : aucune connexion active à Huawei Cloud."
    st.markdown(f"<div class='ef-banner'>{message}</div>", unsafe_allow_html=True)

    services = [
        ("Huawei IoTDA", "Réception MQTT/HTTPS des mesures ESP32", "À connecter"),
        ("Huawei RDS for MySQL", "Historique structuré des expériences", "À connecter"),
        ("Huawei DCS for Redis", "Cache des dernières mesures", "À connecter"),
        ("Huawei OBS", "Archivage CSV et artefacts", "Connecté (lecture)" if obs_ok else "À connecter"),
        ("Huawei ModelArts", "Entraînement ou inférence du modèle", "À connecter"),
        ("Huawei Cloud AI Agent Skills", "Assistance au provisionnement et aux opérations cloud", "À installer / tester"),
    ]
    status_df = pd.DataFrame(services, columns=["Service", "Rôle dans Ecoflux", "Statut actuel"])
    st.dataframe(status_df, width="stretch", hide_index=True)

    section("Configuration attendue")
    st.code(
        "# Exemple de variables à placer dans .streamlit/secrets.toml\n"
        "[huawei]\n"
        'region = "af-south-1"\n'
        'ak = "<access-key>"\n'
        'sk = "<secret-key>"\n'
        'obs_server = "https://obs.af-south-1.myhuaweicloud.com"\n'
        'iotda_endpoint = "<endpoint-fourni-par-huawei>"\n'
        'rds_host = "<endpoint-rds>"\n'
        'rds_database = "<nom-base>"\n'
        'redis_host = "<endpoint-redis>"\n'
        'obs_bucket = "<nom-bucket>"\n'
        '\n# Ne jamais publier de mot de passe, token ou clé AK/SK dans GitHub.',
        language="toml",
    )
    st.info("Avant de connecter les services : vérifier leur disponibilité dans la région, les quotas, les droits IAM, le coût des instances et les crédits éventuels. Ne crée pas de ressources payantes sans validation de l'équipe.")

    section("Flux cible")
    st.markdown("""
    1. ESP32 transmet les mesures à IoTDA via MQTT avec authentification.
    2. Une règle ou une application backend transfère les mesures vers RDS et/ou OBS.
    3. Redis conserve le dernier état et les valeurs fréquemment consultées.
    4. Le backend appelle le modèle hébergé ou servi par ModelArts.
    5. L'AI Agent utilise des outils contrôlés pour interroger les données et le modèle.
    6. Streamlit affiche les mesures, prédictions et recommandations.
    """)


# -----------------------------------------------------------------------------
# Sidebar, global filters, and navigation
# -----------------------------------------------------------------------------
data_path, obs_ok, obs_message = get_data_path(DATA_PATH)
st.session_state["data_path"] = data_path
st.session_state["obs_ok"] = obs_ok
data_all = load_dataset(data_path)

with st.sidebar:
    st.markdown(
        "<div class='ef-brand'><div class='ef-brand-mark'>E</div><div><div class='ef-brand-name'>ECOFLUX AI</div><div class='ef-brand-sub'>Carbon Capture Intelligence</div></div></div>",
        unsafe_allow_html=True,
    )
    st.markdown("<span class='ef-tag'>PROTOTYPE DE DÉMONSTRATION</span>", unsafe_allow_html=True)
    st.write("")
    st.markdown("**Filtres globaux**")
    materials = sorted(data_all["adsorbent"].dropna().unique().tolist())
    st.multiselect("Adsorbant", materials, default=materials, key="filter_materials")
    min_date = data_all["timestamp"].min().date()
    max_date = data_all["timestamp"].max().date()
    st.date_input("Période des essais", value=(min_date, max_date), min_value=min_date, max_value=max_date, key="filter_dates")
    all_experiments = ["Toutes les expériences"] + sorted(data_all["experiment_id"].unique().tolist())
    st.selectbox("Expérience", all_experiments, key="filter_experiment")
    st.divider()
    st.markdown("**Provenance des données**")
    st.caption("dataset.csv · données synthétiques · 20 essais illustratifs")
    st.caption(obs_message + " Aucun capteur connecté.")
    if st.button("Actualiser les données", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    if st.button("Réinitialiser les filtres", use_container_width=True):
        st.session_state["filter_materials"] = materials
        st.session_state["filter_dates"] = (min_date, max_date)
        st.session_state["filter_experiment"] = "Toutes les expériences"
        st.rerun()

filtered_data = apply_global_filters(data_all)
st.session_state["filtered_data"] = filtered_data

pages = {
    "PILOTAGE": [
        st.Page(page_overview, title="Vue générale", icon=":material/dashboard:", default=True),
        st.Page(page_monitoring, title="Monitoring capteurs", icon=":material/monitoring:"),
        st.Page(page_comparison, title="Comparaison adsorbants", icon=":material/science:"),
    ],
    "INTELLIGENCE": [
        st.Page(page_prediction, title="Prédiction IA", icon=":material/psychology:"),
        st.Page(page_assistant, title="Ecoflux Assistant", icon=":material/smart_toy:"),
    ],
    "DONNÉES & CLOUD": [
        st.Page(page_experiments, title="Données & expériences", icon=":material/database:"),
        st.Page(page_cloud, title="Huawei Cloud", icon=":material/cloud:"),
    ],
}

current_page = st.navigation(pages, position="sidebar")
current_page.run()

st.markdown(
    "<div style='margin-top:34px;border-top:1px solid rgba(18,38,31,.15);padding-top:12px;color:#52665E;font-size:10px;letter-spacing:.04em'>ECOFLUX AI · PROTOTYPE LOGICIEL · DONNÉES SIMULÉES · À VALIDER SUR BANC EXPÉRIMENTAL</div>",
    unsafe_allow_html=True,
)
