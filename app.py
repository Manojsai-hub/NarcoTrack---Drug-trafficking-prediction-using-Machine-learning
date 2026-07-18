import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import base64
import joblib
import os

# ---------------- 1. PAGE CONFIG ----------------
st.set_page_config(page_title="NarcoTrack", layout="wide", initial_sidebar_state="expanded")

def load_bg(image_path):
    try:
        with open(image_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        ext = image_path.split(".")[-1].lower()
        mime = "image/png" if ext == "png" else "image/jpeg"
        st.markdown(f"""
            <style>
            @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;700&family=Inter:wght@300;400;600&display=swap');

            * {{ box-sizing: border-box; }}

            .stApp {{
                background-image: url("data:{mime};base64,{encoded}");
                background-size: cover;
                background-position: center;
                background-attachment: fixed;
            }}

            /* Dark overlay so background doesn't bleed through */
            .stApp::before {{
                content: "";
                position: fixed;
                inset: 0;
                background: rgba(5, 8, 20, 0.82);
                z-index: 0;
            }}

            /* Make sure content sits above overlay */
            .stApp > * {{ position: relative; z-index: 1; }}
            .block-container {{ padding-top: 1.5rem !important; }}

            /* ── Glass Cards ── */
            .glass-card {{
                background: rgba(10, 15, 35, 0.78) !important;
                backdrop-filter: blur(18px);
                -webkit-backdrop-filter: blur(18px);
                border-radius: 16px;
                padding: 22px 26px;
                border: 1px solid rgba(0, 212, 255, 0.18);
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.6),
                            inset 0 1px 0 rgba(255,255,255,0.06);
                margin-bottom: 20px;
                transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
                overflow: hidden;
            }}
            .glass-card:hover {{
                transform: translateY(-4px);
                border-color: rgba(0, 212, 255, 0.5);
                box-shadow: 0 12px 40px rgba(0, 0, 0, 0.7),
                            0 0 20px rgba(0, 212, 255, 0.12);
            }}

            /* FIX: Ensure Plotly containers sit above the background and fit the card */
            .stPlotlyChart {{
                background: transparent !important;
                z-index: 5 !important;
                border-radius: 16px;
            }}

            /* ── Typography ── */
            h1 {{
                font-family: 'Orbitron', monospace !important;
                color: #00d4ff !important;
                text-shadow: 0 0 15px rgba(0,212,255,0.7), 0 0 35px rgba(0,212,255,0.35);
                letter-spacing: 3px;
            }}
            h4 {{
                font-family: 'Inter', sans-serif !important;
                color: #8ecfdf !important;
                font-size: 13px !important;
                font-weight: 600 !important;
                letter-spacing: 2px !important;
                text-transform: uppercase;
                margin-bottom: 8px !important;
            }}
            p, span, label, div {{
                font-family: 'Inter', sans-serif !important;
                color: #d0dce8 !important;
            }}

            /* ── Metric Value ── */
            .metric-val {{
                font-family: 'Orbitron', monospace !important;
                font-size: 34px !important;
                font-weight: 700 !important;
                line-height: 1.15 !important;
                margin: 6px 0 4px 0 !important;
                display: block;
            }}
            .metric-sub {{
                font-size: 11px !important;
                opacity: 0.45 !important;
                letter-spacing: 1px;
                text-transform: uppercase;
            }}

            /* ── Sidebar ── */
            section[data-testid="stSidebar"] {{
                background: rgba(5, 8, 20, 0.92) !important;
                border-right: 1px solid rgba(0, 212, 255, 0.15) !important;
            }}
            section[data-testid="stSidebar"] * {{
                color: #c8dce8 !important;
            }}
            section[data-testid="stSidebar"] .stSelectbox label {{
                color: #8ecfdf !important;
                font-size: 12px !important;
                letter-spacing: 1px;
            }}

            /* ── Selectbox ── */
            .stSelectbox div[data-baseweb="select"] > div {{
                background: rgba(0, 212, 255, 0.07) !important;
                border: 1px solid rgba(0, 212, 255, 0.3) !important;
                border-radius: 8px !important;
                color: white !important;
            }}

            /* ── Scrollbar ── */
            ::-webkit-scrollbar {{ width: 5px; }}
            ::-webkit-scrollbar-track {{ background: rgba(0,0,0,0.3); }}
            ::-webkit-scrollbar-thumb {{ background: rgba(0,212,255,0.4); border-radius: 4px; }}
            </style>
        """, unsafe_allow_html=True)
    except Exception as e:
        st.warning(f"Background not found: {e}")


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_bg(os.path.join(BASE_DIR, "bg122.jpg"))

# ---------------- 2. DATA LOADING ----------------
@st.cache_resource
def load_model():
    model   = joblib.load(os.path.join(BASE_DIR, "drug_model.pkl"))
    meta    = joblib.load(os.path.join(BASE_DIR, "model_meta.pkl"))
    columns = joblib.load(os.path.join(BASE_DIR, "feature_columns.pkl"))
    return model, meta, columns

@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(BASE_DIR, "drugs_dataset.csv"))

try:
    model, meta, feature_columns = load_model()
    df_raw = load_data()
except Exception as e:
    st.error(f"❌ Model or Data files missing! Run 'train_model.py' first.\n\n{e}")
    st.stop()

exclude = ['Total (All India)', 'Total State (S)', 'Total UT(S)']
df = df_raw[~df_raw['State/UT'].isin(exclude)].copy()
drug_cols = [c for c in feature_columns if c in df.columns]
df[drug_cols] = df[drug_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
df["Total_Seizure"] = df[drug_cols].sum(axis=1)

# ---------------- 3. HEADER ----------------
st.markdown("""
    <div style='text-align:center; padding: 10px 0 4px 0;'>
        <h1>⬡ NARCO-TRACK : AI</h1>
        <p style='opacity:0.45; letter-spacing:4px; font-size:11px; margin-top:-8px;'>
            ADVANCED DRUG SEIZURE ANALYTICS ENGINE
        </p>
    </div>
    <br>
""", unsafe_allow_html=True)

# ---------------- 4. SIDEBAR ----------------
st.sidebar.markdown("""
    <p style='font-family:Orbitron,monospace; color:#00d4ff !important;
              font-size:14px; letter-spacing:2px; font-weight:700;'>
        🎯 CONTROL PANEL
    </p>
""", unsafe_allow_html=True)

selected_state = st.sidebar.selectbox("SELECT JURISDICTION", sorted(df["State/UT"].unique()))

st.sidebar.markdown("---")
st.sidebar.markdown(f"""
    <p style='font-size:11px; opacity:0.5; letter-spacing:1px;'>MODEL INFO</p>
    <p>🎯 Accuracy &nbsp;<b style='color:#00d4ff'>{meta['acc']*100:.2f}%</b></p>
    <p>🤖 Algorithm &nbsp;<b style='color:#00d4ff'>Random Forest</b></p>
    <p>📦 Classes &nbsp;<b style='color:#00d4ff'>Low / Med / High</b></p>
""", unsafe_allow_html=True)

# Prediction
state_data     = df[df["State/UT"] == selected_state]
input_features = state_data[drug_cols].iloc[[0]]
risk_idx       = int(model.predict(input_features)[0])

risk_labels = ["SECURE (LOW)", "CAUTION (MED)", "CRITICAL (HIGH)"]
risk_colors = ["#00ff88",      "#ffcc00",        "#ff4444"]
risk_icons  = ["🟢",           "🟡",              "🔴"]

# ---------------- 5. KPI CARDS ----------------
k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(f"""
        <div class='glass-card'>
            <h4>⚡ System Accuracy</h4>
            <span class='metric-val' style='color:#00d4ff;'>{meta['acc']*100:.2f}%</span>
            <p class='metric-sub'>Model Confidence</p>
        </div>""", unsafe_allow_html=True)

with k2:
    total_seizure = int(state_data['Total_Seizure'].sum())
    st.markdown(f"""
        <div class='glass-card'>
            <h4>📦 Seizure Volume</h4>
            <span class='metric-val' style='color:#ffffff;'>{total_seizure:,}</span>
            <p class='metric-sub'>Units Intercepted</p>
        </div>""", unsafe_allow_html=True)

with k3:
    st.markdown(f"""
        <div class='glass-card'>
            <h4>{risk_icons[risk_idx]} Threat Level</h4>
            <span class='metric-val' style='color:{risk_colors[risk_idx]};'>{risk_labels[risk_idx]}</span>
            <p class='metric-sub'>AI Risk Assessment</p>
        </div>""", unsafe_allow_html=True)

with k4:
    active_drugs = int((state_data[drug_cols].iloc[0] > 0).sum())
    st.markdown(f"""
        <div class='glass-card'>
            <h4>💊 Active Types</h4>
            <span class='metric-val' style='color:#ff9900;'>{active_drugs}</span>
            <p class='metric-sub'>Drug Categories Found</p>
        </div>""", unsafe_allow_html=True)

# ---------------- 6. CHARTS ROW (FIXED) ----------------
c1, c2 = st.columns([1.6, 1])

CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="white", family="Inter"),
    margin=dict(l=0, r=0, t=30, b=0), # Adjusted margin for better fit
)

with c1:
    st.markdown("<div class='glass-card'><h4>📊 Category Breakdown</h4>", unsafe_allow_html=True)
    bar_df = state_data[drug_cols].iloc[[0]].T.reset_index()
    bar_df.columns = ["Category", "Volume"]
    bar_df = bar_df[bar_df["Volume"] > 0].sort_values("Volume", ascending=False)

    if bar_df.empty:
        st.info("No seizure data for this state.")
    else:
        fig_bar = px.bar(
            bar_df, x="Category", y="Volume",
            color="Volume",
            color_continuous_scale=["#00d4ff", "#00ff88", "#ffcc00", "#ff4444"]
        )
        fig_bar.update_layout(
            **CHART_LAYOUT,
            coloraxis_showscale=False,
            xaxis=dict(tickangle=-38, tickfont=dict(size=10)),
            yaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
            height=380 # Fixed height to fill the card
        )
        fig_bar.update_traces(
            marker_line_color="rgba(0,212,255,0.25)",
            marker_line_width=1
        )
        # CRITICAL FIX: Changed width=True to use_container_width=True
        st.plotly_chart(fig_bar, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with c2:
    st.markdown("<div class='glass-card'><h4>🥧 Drug Type Share</h4>", unsafe_allow_html=True)
    pie_df = state_data[drug_cols].iloc[[0]].T.reset_index()
    pie_df.columns = ["Drug Type", "Volume"]
    pie_df = pie_df[pie_df["Volume"] > 0].sort_values("Volume", ascending=False)

    if pie_df.empty:
        st.info("No data to display.")
    else:
        fig_pie = px.pie(
            pie_df,
            names="Drug Type",
            values="Volume",
            hole=0.48,
            color_discrete_sequence=[
                "#00d4ff", "#00ff88", "#ffcc00", "#ff4444",
                "#aa88ff", "#ff88cc", "#44ffcc", "#ff9900",
                "#66aaff", "#ccff66"
            ]
        )
        fig_pie.update_traces(
            textposition="inside",
            textinfo="percent",
            hovertemplate="<b>%{label}</b><br>Volume: %{value:,}<br>Share: %{percent}<extra></extra>",
            marker=dict(line=dict(color="rgba(5,8,20,0.6)", width=2))
        )
        fig_pie.update_layout(
            **CHART_LAYOUT,
            height=380, # Fixed height to fill the card
            legend=dict(
                font=dict(size=9, color="white"),
                bgcolor="rgba(0,0,0,0)",
                orientation="v",
                x=1.02
            ),
            annotations=[dict(
                text=f"<b>{selected_state.split()[0]}</b>",
                x=0.5, y=0.5,
                font=dict(size=12, color="white"),
                showarrow=False
            )]
        )
        # CRITICAL FIX: Changed width=True to use_container_width=True
        st.plotly_chart(fig_pie, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- 7. NATIONAL TREND (FIXED) ----------------
st.markdown("<div class='glass-card'><h4>📈 National Seizure Distribution</h4>", unsafe_allow_html=True)
trend_df = (
    df.groupby("State/UT")["Total_Seizure"]
    .sum().reset_index()
    .sort_values("Total_Seizure", ascending=False)
)
fig_trend = px.area(trend_df, x="State/UT", y="Total_Seizure",
                    color_discrete_sequence=["#00d4ff"])
fig_trend.update_layout(
    **CHART_LAYOUT,
    height=300,
    xaxis=dict(tickangle=-45, tickfont=dict(size=9)),
    yaxis=dict(gridcolor="rgba(255,255,255,0.06)")
)
fig_trend.update_traces(
    fill='tozeroy',
    line_color="#00d4ff",
    fillcolor="rgba(0,212,255,0.12)"
)
# CRITICAL FIX: Changed width=True to use_container_width=True
st.plotly_chart(fig_trend, use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)

# ---------------- 8. TOP HOTSPOTS ----------------
st.markdown("<div class='glass-card'><h4>🔥 Top 5 Regional Hotspots</h4>", unsafe_allow_html=True)
hotspots = (
    df.groupby("State/UT")["Total_Seizure"]
    .sum().sort_values(ascending=False).head(5)
)
cols = st.columns(5)
for i, (name, val) in enumerate(hotspots.items()):
    is_selected = name == selected_state
    color = "#ff4444" if is_selected else "#00d4ff"
    badge = " ◀" if is_selected else ""
    with cols[i]:
        st.markdown(f"""
            <div style='border-left: 3px solid {color}; padding-left:10px;'>
                <p style='margin:0; font-size:11px; font-weight:700;
                          color:{color} !important; letter-spacing:1px;'>
                    #{i+1} {name}{badge}
                </p>
                <p style='font-size:24px; font-weight:700; margin:4px 0 0 0;
                          font-family:Orbitron,monospace !important;'>
                    {int(val):,}
                </p>
            </div>
        """, unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

# ---------------- 9. FOOTER ----------------
st.markdown("""
    <br>
    <p style='text-align:center; opacity:0.25; font-size:10px; letter-spacing:3px;'>
        NARCOTRACK AI &nbsp;•&nbsp; RANDOM FOREST ENGINE &nbsp;•&nbsp; FOR LAW ENFORCEMENT USE ONLY
    </p>
""", unsafe_allow_html=True)