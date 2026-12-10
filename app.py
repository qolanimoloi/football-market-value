"""
=============================================================
  Project Oracle  —  Football Market Intelligence
  Run with:  streamlit run app.py
=============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import warnings
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Project Oracle",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Design system ────────────────────────────────────────────────────────────
ACCENT      = "#C8922A"
ACCENT_DIM  = "#8A6218"
BG_BASE     = "#111210"
BG_SURFACE  = "#1A1916"
BG_RAISED   = "#222018"
BORDER      = "#2E2C27"
TEXT_PRI    = "#E8E4DC"
TEXT_SEC    = "#8A877F"
TEXT_DIM    = "#4A4840"
PLOT_BG     = "#1A1916"
GRID_COLOR  = "#242220"

st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=DM+Mono:wght@300;400;500&family=Geist:wght@300;400;500;600&display=swap');

  :root {{
    --accent:      {ACCENT};
    --accent-dim:  {ACCENT_DIM};
    --bg-base:     {BG_BASE};
    --bg-surface:  {BG_SURFACE};
    --bg-raised:   {BG_RAISED};
    --border:      {BORDER};
    --text-pri:    {TEXT_PRI};
    --text-sec:    {TEXT_SEC};
    --text-dim:    {TEXT_DIM};
  }}

  html, body, [class*="css"] {{
    font-family: 'Geist', sans-serif;
    background-color: var(--bg-base);
    color: var(--text-pri);
  }}
  .main .block-container {{
    padding: 2rem 2.5rem 3rem 2.5rem;
    max-width: 1400px;
  }}
  [data-testid="stSidebar"] {{
    background: var(--bg-surface);
    border-right: 1px solid var(--border);
  }}
  [data-testid="stSidebar"] .block-container {{ padding: 1.5rem 1.2rem; }}
  [data-testid="stSidebarNav"] {{ display: none; }}

  [data-testid="stSidebar"] .stRadio label {{
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-sec);
    padding: 8px 12px;
    border-radius: 4px;
    transition: color 0.15s;
  }}
  [data-testid="stSidebar"] .stRadio label:hover {{ color: var(--text-pri); }}
  div[data-testid="stRadio"] > div {{ gap: 2px; }}

  [data-testid="metric-container"] {{
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-top: 2px solid var(--accent);
    border-radius: 2px;
    padding: 1.1rem 1.4rem;
  }}
  [data-testid="stMetricValue"] {{
    font-family: 'Instrument Serif', serif;
    font-size: 2rem;
    color: var(--text-pri);
    letter-spacing: -0.02em;
  }}
  [data-testid="stMetricLabel"] {{
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-sec);
  }}
  [data-testid="stMetricDelta"] {{ display: none; }}

  .label {{
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    font-weight: 500;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--text-sec);
    margin-bottom: 0.75rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
  }}
  .page-title {{
    font-family: 'Instrument Serif', serif;
    font-size: 2.4rem;
    font-weight: 400;
    color: var(--text-pri);
    letter-spacing: -0.02em;
    line-height: 1;
    margin-bottom: 0.25rem;
  }}
  .page-sub {{
    font-size: 0.82rem;
    color: var(--text-sec);
    margin-bottom: 2rem;
    font-weight: 300;
  }}
  hr {{ border-color: var(--border); margin: 1.5rem 0; }}

  .prediction-block {{
    background: var(--bg-raised);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 2px;
    padding: 1.6rem 2rem;
  }}
  .pred-tier {{
    font-family: 'Instrument Serif', serif;
    font-size: 3rem;
    color: var(--accent);
    letter-spacing: -0.02em;
    line-height: 1;
  }}
  .pred-meta {{
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: var(--text-sec);
    letter-spacing: 0.08em;
    margin-top: 0.5rem;
  }}
  .pred-range {{
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    color: var(--text-pri);
    margin-top: 0.75rem;
  }}

  .stSelectbox label, .stSlider label,
  .stNumberInput label, .stTextInput label {{
    font-family: 'DM Mono', monospace !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: var(--text-sec) !important;
  }}
  .stSelectbox > div > div,
  .stTextInput > div > div > input,
  .stNumberInput > div > div > input {{
    background: var(--bg-raised) !important;
    border: 1px solid var(--border) !important;
    border-radius: 2px !important;
    color: var(--text-pri) !important;
    font-family: 'Geist', sans-serif !important;
    font-size: 0.85rem !important;
  }}
  .stButton > button {{
    background: var(--accent) !important;
    color: #0d0c0a !important;
    border: none !important;
    border-radius: 2px !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.72rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    padding: 0.6rem 1.8rem !important;
    transition: opacity 0.15s !important;
  }}
  .stButton > button:hover {{ opacity: 0.85 !important; }}
  [data-testid="stDataFrame"] {{
    border: 1px solid var(--border);
    border-radius: 2px;
  }}
  .stMultiSelect span[data-baseweb="tag"] {{
    background: var(--bg-raised) !important;
    border: 1px solid var(--border) !important;
    border-radius: 2px !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.65rem !important;
  }}
  #MainMenu, footer, header {{ visibility: hidden; }}
  [data-testid="stDecoration"] {{ display: none; }}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def plot_cfg(fig, height=320):
    fig.update_layout(
        plot_bgcolor=PLOT_BG,
        paper_bgcolor=PLOT_BG,
        font_color=TEXT_SEC,
        font_family="DM Mono, monospace",
        height=height,
        margin=dict(l=4, r=4, t=28, b=4),
        legend=dict(
            bgcolor=BG_RAISED,
            bordercolor=BORDER,
            borderwidth=1,
            font=dict(size=10, color=TEXT_SEC),
        ),
        title_font=dict(family="DM Mono, monospace", size=10, color=TEXT_SEC),
    )
    fig.update_xaxes(
        showgrid=True, gridcolor=GRID_COLOR, zeroline=False,
        color=TEXT_DIM, tickfont=dict(size=9, family="DM Mono, monospace"),
        linecolor=BORDER,
    )
    fig.update_yaxes(
        showgrid=True, gridcolor=GRID_COLOR, zeroline=False,
        color=TEXT_DIM, tickfont=dict(size=9, family="DM Mono, monospace"),
        linecolor=BORDER,
    )
    return fig

def label(text):
    st.markdown(f"<p class='label'>{text}</p>", unsafe_allow_html=True)

def map_position_group(pos):
    pos = str(pos).lower()
    if "goalkeeper" in pos:
        return "Goalkeeper"
    if any(x in pos for x in ["back", "defender", "wing-back", "libero"]):
        return "Defender"
    if any(x in pos for x in ["midfield", "pivot", "playmaker", "winger"]):
        return "Midfielder"
    return "Forward"

SEASON_YEAR = 2025

# ── Auto-Train Function ───────────────────────────────────────────────────────
def train_models_if_missing():
    models_dir = "models"
    required_files = [
        "random_forest.joblib", 
        "random_forest_regressor.joblib", 
        "label_encoders.joblib", 
        "target_encoder.joblib"
    ]
    
    if all(os.path.exists(os.path.join(models_dir, f)) for f in required_files):
        return True 

    try:
        os.makedirs(models_dir, exist_ok=True)
        df = pd.read_csv("data/processed/cleaned_players.csv")
        
        safe_min = df["minutes_played"].replace(0, np.nan)
        df["goals_per_90"]   = (df["goals"]   / safe_min * 90).fillna(0)
        df["assists_per_90"] = (df["assists"]  / safe_min * 90).fillna(0)
        df["years_at_club"]  = SEASON_YEAR - df["joined_year"]
        df["position_group"] = df["position"].apply(map_position_group)

        features = ['age', 'appearances', 'goals', 'assists', 'minutes_played', 
                    'goals_per_90', 'assists_per_90', 'years_at_club', 
                    'position_group', 'league']
        
        X = df[features].copy()
        y_class = df['value_tier']
        y_reg = np.log1p(df['market_value_eur'])

        encoders = {}
        for col in ['position_group', 'league']:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
            
        le_target = LabelEncoder()
        y_class_enc = le_target.fit_transform(y_class.astype(str))

        rf_clf = RandomForestClassifier(n_estimators=200, random_state=42)
        rf_clf.fit(X, y_class_enc)

        rf_reg = RandomForestRegressor(n_estimators=200, random_state=42)
        rf_reg.fit(X, y_reg)

        joblib.dump(rf_clf, f"{models_dir}/random_forest.joblib")
        joblib.dump(rf_reg, f"{models_dir}/random_forest_regressor.joblib")
        joblib.dump(encoders, f"{models_dir}/label_encoders.joblib")
        joblib.dump(le_target, f"{models_dir}/target_encoder.joblib")
        
        return True
    except Exception as e:
        st.error(f"Failed to train models: {e}")
        return False

# ── Load data & models ────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/cleaned_players.csv")
    safe_min = df["minutes_played"].replace(0, np.nan)
    df["goals_per_90"]   = (df["goals"]   / safe_min * 90).fillna(0)
    df["assists_per_90"] = (df["assists"]  / safe_min * 90).fillna(0)
    df["years_at_club"]  = SEASON_YEAR - df["joined_year"]
    df["position_group"] = df["position"].apply(map_position_group)
    return df

@st.cache_resource
def load_models():
    success = train_models_if_missing()
    if not success:
        return None, None, None, None, False
        
    try:
        rf        = joblib.load("models/random_forest.joblib")
        rfr       = joblib.load("models/random_forest_regressor.joblib")
        encoders  = joblib.load("models/label_encoders.joblib")
        le_target = joblib.load("models/target_encoder.joblib")
        return rf, rfr, encoders, le_target, True
    except Exception:
        return None, None, None, None, False

df                                        = load_data()
rf, rfr, encoders, le_target, model_ready = load_models()
LEAGUES   = sorted(df["league"].unique())
POSITIONS = sorted(df["position"].unique())


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style='margin-bottom:2rem;'>
      <p style='font-family:Instrument Serif,serif; font-size:1.4rem;
                color:{TEXT_PRI}; margin:0; line-height:1.1;'>Project Oracle</p>
      <p style='font-family:DM Mono,monospace; font-size:0.62rem;
                letter-spacing:0.14em; text-transform:uppercase;
                color:{TEXT_DIM}; margin:4px 0 0 0;'>Football Market Intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["Market Overview", "Player Prediction", "Hidden Gems"],
        label_visibility="collapsed",
    )

    st.markdown(f"<hr style='border-color:{BORDER};margin:1.2rem 0;'>", unsafe_allow_html=True)
    st.markdown("<p class='label'>Filters</p>", unsafe_allow_html=True)

    sel_leagues = st.multiselect("Leagues", LEAGUES, default=LEAGUES)
    sel_age     = st.slider("Age range", 16, 42, (16, 42))

    dff = df[
        df["league"].isin(sel_leagues) &
        df["age"].between(sel_age[0], sel_age[1])
    ].copy()

    st.markdown(f"""
    <p style='font-family:DM Mono,monospace;font-size:0.65rem;
              color:{TEXT_DIM};margin-top:0.8rem;'>
      {len(dff):,} of {len(df):,} players
    </p>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1  —  Market Overview
# ══════════════════════════════════════════════════════════════════════════════
if page == "Market Overview":

    st.markdown("<p class='page-title'>Market Overview</p>", unsafe_allow_html=True)
    st.markdown(
        "<p class='page-sub'>Aggregate transfer market statistics across the filtered dataset.</p>",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Players",      f"{len(dff):,}")
    k2.metric("Median Value", f"€{dff['market_value_eur'].median()/1e6:.1f}M")
    k3.metric("Mean Value",   f"€{dff['market_value_eur'].mean()/1e6:.1f}M")
    k4.metric("Total Market", f"€{dff['market_value_eur'].sum()/1e9:.2f}B")

    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")

    with c1:
        label("Value Distribution")
        fig = px.histogram(
            dff, x="market_value_eur", nbins=60, log_y=True,
            color_discrete_sequence=[ACCENT],
            labels={"market_value_eur": "Market Value (€)"},
        )
        fig.update_traces(marker_line_width=0, opacity=0.85)
        st.plotly_chart(plot_cfg(fig), use_container_width=True)

    with c2:
        label("Median Value by League")
        lmed = (
            dff.groupby("league")["market_value_eur"]
            .median().sort_values().reset_index()
        )
        lmed["vm"] = lmed["market_value_eur"] / 1e6
        fig2 = px.bar(
            lmed, x="vm", y="league", orientation="h",
            color="vm",
            color_continuous_scale=[[0, BG_RAISED], [1, ACCENT]],
            labels={"vm": "Median (€M)", "league": ""},
        )
        fig2.update_layout(coloraxis_showscale=False)
        fig2.update_traces(marker_line_width=0)
        st.plotly_chart(plot_cfg(fig2), use_container_width=True)

    c3, c4 = st.columns(2, gap="large")

    with c3:
        label("Median Value by Age")
        amed = dff.groupby("age")["market_value_eur"].median().reset_index()
        fig3 = px.area(
            amed, x="age", y="market_value_eur",
            color_discrete_sequence=[ACCENT],
            labels={"market_value_eur": "Median Value (€)", "age": "Age"},
        )
        fig3.update_traces(
            fill="tozeroy",
            fillcolor="rgba(200,146,42,0.1)",
            line_width=1.5,
        )
        st.plotly_chart(plot_cfg(fig3), use_container_width=True)

    with c4:
        label("Median Value by Position")
        pmed = (
            dff.groupby("position_group")["market_value_eur"]
            .median().sort_values(ascending=False).reset_index()
        )
        pmed["vm"] = pmed["market_value_eur"] / 1e6
        fig4 = px.bar(
            pmed, x="position_group", y="vm",
            color="vm",
            color_continuous_scale=[[0, BG_RAISED], [1, ACCENT]],
            labels={"vm": "Median (€M)", "position_group": ""},
        )
        fig4.update_layout(coloraxis_showscale=False)
        fig4.update_traces(marker_line_width=0)
        st.plotly_chart(plot_cfg(fig4), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    label("Performance vs Market Value  —  Outfield players, min. 450 minutes")

    outfield = dff[
        (dff["minutes_played"] >= 450) &
        (dff["position_group"] != "Goalkeeper")
    ].copy()
    outfield["vm"] = outfield["market_value_eur"] / 1e6

    fig5 = px.scatter(
        outfield,
        x="goals_per_90", y="vm",
        color="position_group",
        color_discrete_sequence=[ACCENT, ACCENT_DIM, "#6B5B2E", "#3A3320"],
        hover_name="name",
        hover_data={"league": True, "age": True, "vm": ":.1f"},
        size="minutes_played", size_max=12,
        opacity=0.65,
        labels={"goals_per_90": "Goals per 90 min", "vm": "Market Value (€M)"},
    )
    st.plotly_chart(plot_cfg(fig5, height=380), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2  —  Player Prediction
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Player Prediction":

    st.markdown("<p class='page-title'>Player Prediction</p>", unsafe_allow_html=True)
    st.markdown(
        "<p class='page-sub'>Feed player statistics directly into the Random Forest model and receive a market value tier prediction.</p>",
        unsafe_allow_html=True,
    )

    if not model_ready:
        st.error("Model files could not be loaded or trained. Check your data folder.")
        st.stop()

    col_a, col_b, col_c = st.columns(3, gap="large")

    with col_a:
        label("Identity")
        p_name   = st.text_input("Player name", placeholder="Optional")
        p_age    = st.number_input("Age", min_value=15, max_value=42, value=24, step=1)
        p_pos    = st.selectbox("Position", POSITIONS)
        p_league = st.selectbox("League", LEAGUES)
        p_joined = st.number_input("Year joined club", min_value=2000, max_value=2025, value=2022, step=1)

    with col_b:
        label("Season Statistics")
        p_apps  = st.number_input("Appearances",    min_value=0, max_value=60,   value=30, step=1)
        p_goals = st.number_input("Goals",          min_value=0, max_value=60,   value=10, step=1)
        p_assts = st.number_input("Assists",        min_value=0, max_value=40,   value=8,  step=1)
        p_mins  = st.number_input("Minutes played", min_value=0, max_value=5400, value=2500, step=90)

    with col_c:
        label("Derived Metrics")
        safe_min = p_mins if p_mins > 0 else np.nan
        g90  = round((p_goals / safe_min * 90) if safe_min else 0.0, 3)
        a90  = round((p_assts / safe_min * 90) if safe_min else 0.0, 3)
        yac  = SEASON_YEAR - int(p_joined)
        pgrp = map_position_group(p_pos)

        st.markdown(f"""
        <div style='background:{BG_RAISED};border:1px solid {BORDER};
                    border-radius:2px;padding:1.1rem 1.2rem;margin-top:1.6rem;'>
          <table style='width:100%;border-collapse:collapse;
                        font-family:DM Mono,monospace;font-size:0.75rem;'>
            <tr>
              <td style='color:{TEXT_SEC};padding:6px 0;'>Goals / 90</td>
              <td style='color:{TEXT_PRI};text-align:right;'>{g90}</td>
            </tr>
            <tr>
              <td style='color:{TEXT_SEC};padding:6px 0;'>Assists / 90</td>
              <td style='color:{TEXT_PRI};text-align:right;'>{a90}</td>
            </tr>
            <tr>
              <td style='color:{TEXT_SEC};padding:6px 0;'>Position group</td>
              <td style='color:{TEXT_PRI};text-align:right;'>{pgrp}</td>
            </tr>
            <tr>
              <td style='color:{TEXT_SEC};padding:6px 0;'>Years at club</td>
              <td style='color:{TEXT_PRI};text-align:right;'>{yac}</td>
            </tr>
          </table>
        </div>
        <p style='font-family:DM Mono,monospace;font-size:0.62rem;
                  color:{TEXT_DIM};margin-top:0.5rem;'>
          Automatically computed from inputs above.
        </p>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    run = st.button("Run Prediction")

    if run:
        try:
            pos_enc    = encoders["position_group"].transform([pgrp])[0]
            league_enc = encoders["league"].transform([p_league])[0]
        except ValueError as e:
            st.error(f"Encoding error: {e}")
            st.stop()

        row = np.array([[
            p_age, p_apps, p_goals, p_assts,
            p_mins, g90, a90, yac,
            pos_enc, league_enc,
        ]])

        pred_idx    = rf.predict(row)[0]
        pred_proba  = rf.predict_proba(row)[0]
        tier        = le_target.inverse_transform([pred_idx])[0]
        confidence  = pred_proba.max()
        class_proba = dict(zip(le_target.classes_, pred_proba))

        # Regressor — log-space prediction exponentiated back to euros
        log_pred        = rfr.predict(row)[0]
        estimated_value = np.expm1(log_pred) 

        # Comparable players
        comparables = df[
            (df["league"]          == p_league) &
            (df["position_group"]  == pgrp) &
            (df["age"]             .between(p_age - 3, p_age + 3)) &
            (df["minutes_played"]  .between(max(0, p_mins - 900), p_mins + 900))
        ]["market_value_eur"]

        if len(comparables) >= 5:
            comp_lo  = comparables.quantile(0.25)
            comp_hi  = comparables.quantile(0.75)
            comp_n   = len(comparables)
            comp_str = f"€{comp_lo/1e6:.1f}M — €{comp_hi/1e6:.1f}M"
            comp_sub = f"Based on {comp_n} comparable players"
        else:
            comp_lo  = df[df["position_group"] == pgrp]["market_value_eur"].quantile(0.25)
            comp_hi  = df[df["position_group"] == pgrp]["market_value_eur"].quantile(0.75)
            comp_str = f"€{comp_lo/1e6:.1f}M — €{comp_hi/1e6:.1f}M"
            comp_sub = f"Based on all {pgrp.lower()}s (insufficient local comparables)"

        st.markdown("<hr>", unsafe_allow_html=True)
        res_col, bar_col = st.columns([1, 1], gap="large")

        with res_col:
            player_label = p_name.strip() if p_name.strip() else "This Player"
            st.markdown(f"""
            <div class='prediction-block'>
              <p style='font-family:DM Mono,monospace;font-size:0.65rem;
                        letter-spacing:0.12em;text-transform:uppercase;
                        color:{TEXT_SEC};margin:0 0 0.6rem 0;'>{player_label}</p>
              <p class='pred-tier'>{tier}</p>
              <p class='pred-meta'>
                Confidence &nbsp;{confidence:.1%}
                &nbsp;&nbsp;
                Trees voted &nbsp;{round(confidence * 200)} / 200
              </p>
              <div style='margin-top:1.2rem;padding-top:1rem;border-top:1px solid {BORDER};'>
                <p style='font-family:DM Mono,monospace;font-size:0.62rem;
                          letter-spacing:0.1em;text-transform:uppercase;
                          color:{TEXT_SEC};margin:0 0 0.3rem 0;'>Estimated Value</p>
                <p style='font-family:Instrument Serif,serif;font-size:2rem;
                          color:{ACCENT};margin:0;letter-spacing:-0.02em;'>
                  €{estimated_value/1e6:.1f}M
                </p>
              </div>
              <div style='margin-top:1rem;padding-top:1rem;border-top:1px solid {BORDER};'>
                <p style='font-family:DM Mono,monospace;font-size:0.62rem;
                          letter-spacing:0.1em;text-transform:uppercase;
                          color:{TEXT_SEC};margin:0 0 0.3rem 0;'>Comparable Players Range</p>
                <p style='font-family:DM Mono,monospace;font-size:0.9rem;
                          color:{TEXT_PRI};margin:0;'>{comp_str}</p>
                <p style='font-family:DM Mono,monospace;font-size:0.62rem;
                          color:{TEXT_DIM};margin:4px 0 0 0;'>{comp_sub}</p>
              </div>
            </div>
            """, unsafe_allow_html=True)

        with bar_col:
            label("Probability breakdown")
            fig_p = go.Figure()
            for cls, prob in sorted(class_proba.items(), key=lambda x: x[1]):
                fig_p.add_trace(go.Bar(
                    x=[prob], y=[cls],
                    orientation="h",
                    marker_color=ACCENT if cls == tier else BG_RAISED,
                    marker_line_color=ACCENT_DIM if cls == tier else BORDER,
                    marker_line_width=1,
                    text=f"{prob:.1%}",
                    textposition="outside",
                    textfont=dict(
                        color=TEXT_PRI if cls == tier else TEXT_SEC,
                        family="DM Mono, monospace",
                        size=11,
                    ),
                    showlegend=False,
                    name=cls,
                ))
            fig_p.update_layout(
                barmode="overlay",
                xaxis=dict(range=[0, 1.15], visible=False),
                yaxis=dict(
                    tickfont=dict(family="DM Mono, monospace", size=10, color=TEXT_SEC),
                    showgrid=False,
                ),
            )
            st.plotly_chart(plot_cfg(fig_p, height=200), use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)
        label("What drove this prediction  —  Model feature importances")

        FEAT_LABELS = [
            "Age", "Appearances", "Goals", "Assists",
            "Minutes Played", "Goals / 90", "Assists / 90",
            "Years at Club", "Position Group", "League",
        ]
        imp_df = pd.DataFrame({
            "Feature":    FEAT_LABELS,
            "Importance": rf.feature_importances_,
        }).sort_values("Importance")

        fig_imp = px.bar(
            imp_df, x="Importance", y="Feature", orientation="h",
            color="Importance",
            color_continuous_scale=[[0, BG_RAISED], [0.5, ACCENT_DIM], [1, ACCENT]],
        )
        fig_imp.update_layout(coloraxis_showscale=False)
        fig_imp.update_traces(marker_line_width=0)
        st.plotly_chart(plot_cfg(fig_imp, height=340), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3  —  Hidden Gems
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Hidden Gems":

    st.markdown("<p class='page-title'>Hidden Gems</p>", unsafe_allow_html=True)
    st.markdown(
        "<p class='page-sub'>Players in the bottom quartile of market value who perform in the top quartile — statistically underpriced talent.</p>",
        unsafe_allow_html=True,
    )

    ctrl1, ctrl2, ctrl3 = st.columns(3, gap="large")
    with ctrl1:
        metric_choice = st.selectbox(
            "Performance metric",
            ["goals_per_90", "assists_per_90", "goals", "assists", "appearances"],
            format_func=lambda x: x.replace("_", " ").title(),
        )
    with ctrl2:
        min_mins = st.number_input("Minimum minutes played", min_value=0, max_value=3000, value=450, step=90)
    with ctrl3:
        top_n = st.number_input("Players to display", min_value=5, max_value=100, value=30, step=5)

    candidates = dff[dff["minutes_played"] >= min_mins].copy()

    if len(candidates) < 20:
        st.warning("Not enough players with the current filters. Try lowering the minimum minutes.")
        st.stop()

    val_q25  = candidates["market_value_eur"].quantile(0.25)
    perf_q75 = candidates[metric_choice].quantile(0.75)

    gems = candidates[
        (candidates["market_value_eur"] <= val_q25) &
        (candidates[metric_choice] >= perf_q75)
    ].sort_values(metric_choice, ascending=False).head(int(top_n))

    k1, k2, k3 = st.columns(3)
    k1.metric("Gems Identified",     f"{len(gems)}")
    k2.metric("Max Value Threshold", f"€{val_q25/1e6:.2f}M")
    k3.metric("Performance Floor",   f"{perf_q75:.2f}")

    st.markdown("<br>", unsafe_allow_html=True)
    label("Talent vs Valuation — Players above the vertical line and below the horizontal line are underpriced")

    plot_df       = candidates.copy()
    plot_df["vm"] = plot_df["market_value_eur"] / 1e6
    plot_df["gem"] = np.where(plot_df.index.isin(gems.index), "Gem", "Player")

    fig_s = px.scatter(
        plot_df,
        x=metric_choice, y="vm",
        color="gem",
        color_discrete_map={"Gem": ACCENT, "Player": TEXT_DIM},
        hover_name="name",
        hover_data={"league": True, "club": True, "age": True, "vm": ":.2f"},
        opacity=0.8,
        labels={
            metric_choice: metric_choice.replace("_", " ").title(),
            "vm": "Market Value (€M)",
        },
    )
    fig_s.add_hline(
        y=val_q25 / 1e6, line_dash="dot", line_color=BORDER,
        annotation_text="Value Q25",
        annotation_font_color=TEXT_DIM,
        annotation_font_size=9,
    )
    fig_s.add_vline(
        x=perf_q75, line_dash="dot", line_color=BORDER,
        annotation_text="Performance Q75",
        annotation_font_color=TEXT_DIM,
        annotation_font_size=9,
    )
    st.plotly_chart(plot_cfg(fig_s, height=420), use_container_width=True)

    t_col, b_col = st.columns([3, 2], gap="large")

    with t_col:
        label("Gem List")
        dcols = ["name", "age", "position_group", "club", "league",
         "market_value_eur", metric_choice, "appearances"]
        dcols = [c for c in dcols if c in gems.columns]
        dcols = list(dict.fromkeys(dcols))  # remove duplicates while preserving order
        gd    = gems[dcols].copy()
        gd["market_value_eur"] = gd["market_value_eur"].apply(lambda x: f"€{x/1e6:.2f}M")
        gd[metric_choice]      = gd[metric_choice].round(3)
        gd.columns             = [c.replace("_", " ").title() for c in gd.columns]
        st.dataframe(gd, use_container_width=True, hide_index=True)

    with b_col:
        label("Gems by League")
        gl = gems["league"].value_counts().reset_index()
        gl.columns = ["league", "count"]
        fig_l = px.bar(
            gl, x="count", y="league", orientation="h",
            color="count",
            color_continuous_scale=[[0, BG_RAISED], [1, ACCENT]],
            labels={"count": "", "league": ""},
        )
        fig_l.update_layout(coloraxis_showscale=False)
        fig_l.update_traces(marker_line_width=0)
        st.plotly_chart(plot_cfg(fig_l, height=340), use_container_width=True)