import re
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==========================================================
# 1. CONFIGURACIÓN Y HELPER HTML SEGURO
# ==========================================================
st.set_page_config(
    page_title="Solar Analytics · Eficiencia y Ahorro",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

def render_html(html: str, contenedor=None):
    """Elimina sangrías y líneas vacías para que Markdown nunca muestre código HTML crudo."""
    html_limpio = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    if contenedor is not None:
        contenedor.markdown(html_limpio, unsafe_allow_html=True)
    else:
        st.markdown(html_limpio, unsafe_allow_html=True)

# ==========================================================
# 2. SISTEMA DE COLORES · LUZ SOLAR & PANEL FOTOVOLTAICO
# ==========================================================
render_html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700;800&family=Outfit:wght@600;700;800;900&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --solar-bg: #faf7f0;
    --panel-navy: #0b2240;
    --panel-blue: #16427a;
    --sun-gold: #f59e0b;
    --sun-orange: #ea580c;
    --sky-blue: #0284c7;
    --eco-green: #16a34a;
    --alert-red: #dc2626;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

@keyframes pulseDot {
    0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.85); }
    70% { transform: scale(1.12); box-shadow: 0 0 0 9px rgba(34, 197, 94, 0); }
    100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(34, 197, 94, 0); }
}

@keyframes shimmerRibbon {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* Contenedor principal */
.block-container {
    padding-top: 2.2rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1420px;
}

/* Barra superior luminosa */
header[data-testid="stHeader"] {
    background: rgba(250, 247, 240, 0.86) !important;
    backdrop-filter: blur(12px);
    border-bottom: 1px solid rgba(245, 158, 11, 0.25);
}

/* Scrollbar solar */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: #f1ede2; }
::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #f59e0b, #ea580c, #0284c7);
    border-radius: 999px;
}

/* Fondo principal: Luz solar cálida con cielo claro y trama sutil */
.stApp {
    background-color: #faf7f0;
    background-image:
        radial-gradient(ellipse 68% 36% at 8% 0%, rgba(251, 191, 36, 0.28) 0%, rgba(249, 115, 22, 0.08) 42%, transparent 68%),
        radial-gradient(ellipse 52% 35% at 94% 2%, rgba(14, 165, 233, 0.16) 0%, transparent 62%),
        radial-gradient(ellipse 50% 35% at 85% 98%, rgba(22, 163, 74, 0.11) 0%, transparent 60%),
        linear-gradient(rgba(11, 34, 64, 0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(11, 34, 64, 0.04) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 100% 100%, 36px 36px, 36px 36px;
    color: #0f172a;
}

/* Textos nativos en el área principal siempre legibles en oscuro */
section.main [data-testid="stMarkdownContainer"] p,
section.main [data-testid="stCaptionContainer"] p,
section.main label[data-testid="stWidgetLabel"] p {
    color: #1e293b;
}

/* Divisores horizontales solares */
hr {
    border: none !important;
    height: 1.5px !important;
    background: linear-gradient(90deg, transparent, rgba(245, 158, 11, 0.55), rgba(2, 132, 199, 0.45), rgba(22, 163, 74, 0.45), transparent) !important;
    margin: 26px 0 !important;
}

/* ================= BARRA LATERAL: PANEL FOTOVOLTAICO AZUL PROFUNDO ================= */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b2240 0%, #102e56 55%, #091b33 100%);
    border-right: 3px solid #f59e0b;
    box-shadow: 8px 0 32px rgba(11, 34, 64, 0.28);
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
section[data-testid="stSidebar"] label[data-testid="stWidgetLabel"] p,
section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #f1f5f9 !important;
}

.sidebar-brand {
    background: linear-gradient(145deg, rgba(251, 191, 36, 0.22), rgba(234, 88, 12, 0.14) 55%, rgba(14, 165, 233, 0.18));
    border: 1.5px solid #fbbf24;
    border-radius: 18px;
    padding: 16px 14px;
    text-align: center;
    margin-bottom: 18px;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.25);
}
.sidebar-brand-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.28rem;
    font-weight: 900;
    letter-spacing: 0.4px;
    background: linear-gradient(90deg, #ffffff, #fef08a, #fbbf24);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 6px 0 2px 0;
}
.sidebar-brand-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: #bae6fd;
    letter-spacing: 1px;
    text-transform: uppercase;
    font-weight: 700;
}

.sb-section-tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 800;
    color: #fde047;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin: 6px 0 4px 0;
}

section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 8px; }
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(186, 230, 253, 0.24);
    border-radius: 12px;
    padding: 9px 12px !important;
    transition: all 0.22s ease;
    width: 100%;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    border-color: #fbbf24;
    background: rgba(255, 255, 255, 0.14);
    transform: translateX(2px);
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(135deg, rgba(245, 158, 11, 0.34), rgba(234, 88, 12, 0.26));
    border: 1.5px solid #fde047;
    box-shadow: 0 0 16px rgba(251, 191, 36, 0.30);
}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: rgba(7, 22, 42, 0.85) !important;
    border: 1px solid rgba(186, 230, 253, 0.35) !important;
    border-radius: 12px !important;
    color: #ffffff !important;
}

span[data-baseweb="tag"] {
    background: linear-gradient(90deg, #f59e0b, #ea580c) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 999px !important;
    font-weight: 700 !important;
}

/* Inputs en área principal claros y nítidos */
section.main div[data-testid="stTextInput"] input {
    background-color: #ffffff !important;
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 12px !important;
    color: #0f172a !important;
    box-shadow: 0 2px 6px rgba(11, 34, 64, 0.05);
}
section.main div[data-testid="stTextInput"] input:focus {
    border-color: #f59e0b !important;
    box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.20) !important;
}

/* Caja del Simulador en barra lateral */
.sim-box {
    border-radius: 18px;
    padding: 18px;
    margin-top: 10px;
    margin-bottom: 14px;
    box-shadow: 0 12px 26px rgba(0, 0, 0, 0.32);
}
.sim-bar-bg {
    width: 100%; height: 10px;
    background: rgba(255, 255, 255, 0.16);
    border-radius: 999px;
    overflow: hidden;
    margin: 10px 0 6px 0;
}
.sim-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #f43f5e 0%, #f59e0b 48%, #22c55e 100%);
    border-radius: 999px;
}

/* ================= HERO 2.0: PANEL SOLAR CON BRILLO DORADO ================= */
.hero-container {
    position: relative;
    background: linear-gradient(130deg, #0b2240 0%, #153e75 56%, #0c4a6e 100%);
    border: 1.5px solid rgba(251, 191, 36, 0.55);
    border-radius: 24px;
    padding: 28px 34px 26px 34px;
    margin-bottom: 20px;
    overflow: hidden;
    box-shadow: 0 20px 44px rgba(11, 34, 64, 0.22);
}
.hero-ribbon {
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 6px;
    background: linear-gradient(90deg, #ea580c, #f59e0b, #fde047, #22c55e, #38bdf8, #ea580c);
    background-size: 220% 220%;
    animation: shimmerRibbon 8s ease infinite;
}
.hero-grid {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 24px;
}
.hero-left { flex: 1 1 560px; }
.hero-right {
    flex: 0 1 285px;
    background: linear-gradient(155deg, #fffbeb 0%, #fef3c7 100%);
    border: 2px solid #f59e0b;
    border-radius: 18px;
    padding: 18px 20px;
    box-shadow: 0 12px 26px rgba(0, 0, 0, 0.22);
}
.hero-metric-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    font-weight: 800;
    letter-spacing: 0.8px;
    color: #b45309;
    text-transform: uppercase;
}
.hero-metric-big {
    font-family: 'Outfit', sans-serif;
    font-size: 2.1rem;
    font-weight: 900;
    color: #0b2240;
    line-height: 1.1;
    margin: 6px 0 4px 0;
}
.hero-metric-sub {
    font-size: 0.81rem;
    color: #15803d;
    font-weight: 800;
}
.hero-mini-row {
    display: flex;
    justify-content: space-between;
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid rgba(180, 83, 9, 0.22);
    font-size: 0.77rem;
    color: #451a03;
}
.hero-top-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 14px;
}
.pill {
    background: rgba(251, 191, 36, 0.22);
    color: #fef08a;
    border: 1px solid rgba(251, 191, 36, 0.65);
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 800;
    font-family: 'JetBrains Mono', monospace;
}
.pill-blue {
    background: rgba(56, 189, 248, 0.20);
    color: #e0f2fe;
    border-color: rgba(125, 211, 252, 0.55);
}
.pill-slate {
    background: rgba(255, 255, 255, 0.14);
    color: #ffffff;
    border-color: rgba(255, 255, 255, 0.35);
}
.pill-live {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(34, 197, 94, 0.22);
    color: #dcfce7;
    border: 1px solid rgba(74, 222, 128, 0.60);
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 800;
    font-family: 'JetBrains Mono', monospace;
}
.live-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background-color: #4ade80;
    display: inline-block;
    animation: pulseDot 2s infinite;
}
.hero-title {
    font-family: 'Outfit', sans-serif;
    background: linear-gradient(90deg, #ffffff 0%, #fef08a 52%, #fbbf24 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.55rem;
    font-weight: 900;
    margin: 0 0 10px 0;
    line-height: 1.12;
    letter-spacing: -0.6px;
}
.hero-desc {
    color: #e0f2fe;
    font-size: 0.98rem;
    margin: 0 0 18px 0;
    line-height: 1.58;
}
.hero-desc b, .hero-desc i { color: #ffffff; }
.author-bar {
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    background: rgba(7, 20, 38, 0.65);
    border: 1px solid rgba(251, 191, 36, 0.45);
    padding: 8px 16px;
    border-radius: 12px;
    font-size: 0.86rem;
    color: #ffffff;
}
.author-id {
    font-family: 'JetBrains Mono', monospace;
    color: #0b2240;
    font-weight: 800;
    background: linear-gradient(90deg, #fde047, #f59e0b);
    padding: 2px 10px;
    border-radius: 7px;
}

/* ================= TARJETAS KPI LUMINOSAS ================= */
.kpi-card {
    position: relative;
    background: #ffffff;
    border: 1px solid rgba(11, 34, 64, 0.11);
    border-radius: 18px;
    padding: 18px 20px;
    transition: transform 0.24s ease, box-shadow 0.24s ease;
    margin-bottom: 12px;
    box-shadow: 0 10px 26px rgba(11, 34, 64, 0.08);
    overflow: hidden;
}
.kpi-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 16px 32px rgba(11, 34, 64, 0.13);
}
.kpi-sky { border-top: 4px solid #0284c7; }
.kpi-amber { border-top: 4px solid #f59e0b; }
.kpi-emerald { border-top: 4px solid #16a34a; }
.kpi-coral { border-top: 4px solid #dc2626; }
.kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
}
.kpi-label {
    font-size: 0.72rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.85px;
    color: #475569;
}
.kpi-icon {
    width: 38px; height: 38px;
    border-radius: 11px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.15rem;
}
.kpi-sky .kpi-icon { background: #e0f2fe; border: 1px solid #bae6fd; }
.kpi-amber .kpi-icon { background: #fef3c7; border: 1px solid #fde68a; }
.kpi-emerald .kpi-icon { background: #dcfce7; border: 1px solid #bbf7d0; }
.kpi-coral .kpi-icon { background: #fee2e2; border: 1px solid #fecaca; }
.kpi-value {
    font-family: 'Outfit', sans-serif;
    font-size: 2.0rem;
    font-weight: 900;
    color: #0b2240;
    line-height: 1.12;
    letter-spacing: -0.3px;
}
.kpi-sub {
    font-size: 0.79rem;
    margin-top: 7px;
    font-weight: 600;
    color: #475569;
}

/* ================= PESTAÑAS DE NAVEGACIÓN SOLAR ================= */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    flex-wrap: wrap;
    background: #edf2f8;
    padding: 9px;
    border-radius: 18px;
    border: 1.5px solid rgba(11, 34, 64, 0.12);
    box-shadow: 0 8px 20px rgba(11, 34, 64, 0.07);
    margin-bottom: 24px;
}
.stTabs [data-baseweb="tab"] {
    background-color: #ffffff;
    color: #1e3a5f !important;
    border-radius: 12px;
    padding: 11px 16px;
    font-weight: 700;
    font-size: 0.85rem;
    border: 1px solid rgba(11, 34, 64, 0.10);
    transition: all 0.22s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    background-color: #fffbeb;
    color: #b45309 !important;
    border-color: #f59e0b;
    transform: translateY(-1px);
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #f59e0b 0%, #ea580c 100%) !important;
    color: #ffffff !important;
    font-weight: 900 !important;
    border: none !important;
    box-shadow: 0 8px 20px rgba(234, 88, 12, 0.34);
}
.stTabs [aria-selected="true"] p {
    color: #ffffff !important;
}

/* ================= ENCABEZADOS DE UNIDAD Y SUBTEMAS ================= */
.unit-intro {
    position: relative;
    background: linear-gradient(135deg, #ffffff 0%, #fffdf7 100%);
    border: 1px solid rgba(11, 34, 64, 0.12);
    border-radius: 20px;
    padding: 22px 28px;
    margin-bottom: 22px;
    box-shadow: 0 10px 28px rgba(11, 34, 64, 0.08);
}
.unit-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.9px;
    margin-bottom: 6px;
}
.unit-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.66rem;
    font-weight: 900;
    color: #0b2240;
    margin: 0 0 8px 0;
    letter-spacing: -0.3px;
}
.unit-desc {
    color: #334155;
    font-size: 0.95rem;
    line-height: 1.62;
    margin: 0;
}

.sub-wrap {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 24px 0 6px 0;
}
.sub-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 900;
    color: #ffffff;
    background: linear-gradient(135deg, #f59e0b, #ea580c);
    padding: 4px 11px;
    border-radius: 8px;
    box-shadow: 0 4px 12px rgba(234, 88, 12, 0.28);
    flex-shrink: 0;
}
.sub-title-text {
    font-family: 'Outfit', sans-serif;
    font-size: 1.26rem;
    font-weight: 800;
    color: #0b2240;
    letter-spacing: -0.2px;
}
.sub-caption {
    color: #475569;
    font-size: 0.89rem;
    margin: 2px 0 16px 0;
    line-height: 1.52;
}

/* ================= TARJETAS GUÍA CLARAS ================= */
.guide-card {
    background: #ffffff;
    border: 1px solid rgba(11, 34, 64, 0.12);
    border-radius: 18px;
    padding: 20px 22px;
    height: 100%;
    margin-bottom: 14px;
    box-shadow: 0 10px 26px rgba(11, 34, 64, 0.07);
    transition: transform 0.22s ease, box-shadow 0.22s ease;
}
.guide-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 14px 32px rgba(11, 34, 64, 0.12);
}
.guide-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 11px;
}
.guide-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    font-weight: 800;
    letter-spacing: 0.6px;
    padding: 3px 10px;
    border-radius: 999px;
    text-transform: uppercase;
}
.guide-status {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    font-weight: 800;
    padding: 3px 10px;
    border-radius: 999px;
}
.guide-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.15rem;
    font-weight: 800;
    color: #0b2240;
    margin: 0 0 12px 0;
}
.guide-row {
    margin-bottom: 9px;
    font-size: 0.89rem;
    line-height: 1.58;
    color: #334155;
}
.guide-row b { color: #0b2240; }
.guide-row code {
    background: #f1f5f9;
    color: #0369a1;
    padding: 1px 6px;
    border-radius: 5px;
    font-weight: 700;
}
.guide-result {
    margin-top: 12px;
    padding: 11px 14px;
    border-radius: 12px;
    background: #f0f9ff;
    border: 1px solid #bae6fd;
    font-size: 0.85rem;
    line-height: 1.54;
    color: #0c2d57;
}
.guide-result code {
    background: #e0f2fe;
    color: #0369a1;
    padding: 1px 6px;
    border-radius: 5px;
    font-weight: 700;
}
.guide-formula {
    margin-top: 10px;
    padding: 8px 12px;
    border-radius: 10px;
    background: #fffbeb;
    border: 1px solid #fcd34d;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.79rem;
    font-weight: 700;
    color: #92400e;
    display: block;
}

/* ================= NOTAS, TABLAS Y EXPANDERS ================= */
.chart-note {
    background: #ffffff;
    border: 1px solid rgba(11, 34, 64, 0.12);
    border-left: 4px solid #f59e0b;
    border-radius: 12px;
    padding: 12px 16px;
    margin-top: 10px;
    margin-bottom: 14px;
    font-size: 0.87rem;
    line-height: 1.56;
    color: #334155;
    box-shadow: 0 4px 12px rgba(11, 34, 64, 0.05);
}
.chart-note b { color: #0b2240; }

div[data-testid="stExpander"] {
    background: #ffffff !important;
    border: 1.5px solid rgba(11, 34, 64, 0.15) !important;
    border-radius: 16px !important;
    box-shadow: 0 10px 24px rgba(11, 34, 64, 0.08) !important;
    overflow: hidden;
    margin-bottom: 18px;
}
div[data-testid="stExpander"] summary {
    background: linear-gradient(90deg, #eff6ff, #fffbeb);
    padding: 13px 18px !important;
    font-weight: 800 !important;
    color: #0b2240 !important;
    border-bottom: 1px solid rgba(11, 34, 64, 0.10);
}
div[data-testid="stExpander"] summary:hover {
    background: #fef3c7;
    color: #92400e !important;
}

.table-header-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    background: linear-gradient(90deg, #0b2240, #16427a);
    border: 1px solid #0b2240;
    border-bottom: none;
    border-radius: 14px 14px 0 0;
    padding: 11px 16px;
    margin-bottom: -4px;
    margin-top: 10px;
}
.table-header-title {
    font-family: 'Outfit', sans-serif;
    font-size: 0.96rem;
    font-weight: 800;
    color: #ffffff;
}
.table-header-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    font-weight: 800;
    color: #0b2240;
    background: #fde047;
    padding: 3px 10px;
    border-radius: 999px;
}

div[data-testid="stDataFrame"] {
    border: 1.5px solid rgba(11, 34, 64, 0.18) !important;
    border-radius: 0 0 14px 14px !important;
    overflow: hidden !important;
    background: #ffffff !important;
    box-shadow: 0 12px 26px rgba(11, 34, 64, 0.09) !important;
    padding: 4px;
    margin-bottom: 16px;
}

div[data-testid="stPyplot"] {
    border: 1.5px solid rgba(11, 34, 64, 0.14);
    border-radius: 18px;
    overflow: hidden;
    box-shadow: 0 12px 28px rgba(11, 34, 64, 0.09);
    background: #ffffff;
    padding: 10px;
}

/* Bloques de código SQL legibles */
div[data-testid="stCodeBlock"] pre {
    background: #0b1c34 !important;
    border: 1.5px solid #16427a !important;
    border-radius: 14px !important;
}

/* Salida en vivo U1 */
.sec-output-box {
    background: linear-gradient(155deg, #f0fdf4 0%, #ffffff 78%);
    border: 2px solid #16a34a;
    border-radius: 18px;
    padding: 20px 22px;
    box-shadow: 0 12px 26px rgba(22, 163, 74, 0.12);
}
.sec-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    padding: 9px 13px;
    border-radius: 10px;
    background: #ffffff;
    border: 1px solid #bbf7d0;
    margin-bottom: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.84rem;
}

/* Flujo de 3 pasos (U1) */
.pipe-card {
    background: #ffffff;
    border: 1px solid rgba(11, 34, 64, 0.12);
    border-radius: 16px;
    padding: 16px 18px;
    height: 100%;
    margin-bottom: 12px;
    box-shadow: 0 8px 20px rgba(11, 34, 64, 0.07);
}
.pipe-card code {
    background: #f1f5f9;
    color: #0369a1;
    padding: 1px 5px;
    border-radius: 4px;
    font-weight: 700;
}

/* Tarjetas de segmento y recomendaciones */
.seg-card {
    border-radius: 18px;
    padding: 18px 20px;
    height: 100%;
    margin-bottom: 14px;
    background: #ffffff;
    border: 1px solid rgba(11, 34, 64, 0.12);
    transition: transform 0.22s ease;
    box-shadow: 0 10px 24px rgba(11, 34, 64, 0.08);
}
.seg-card:hover { transform: translateY(-3px); }

.rec-card {
    border-radius: 18px;
    padding: 22px;
    height: 100%;
    background: #ffffff;
    border: 1px solid rgba(11, 34, 64, 0.12);
    transition: transform 0.22s ease, box-shadow 0.22s ease;
    box-shadow: 0 10px 26px rgba(11, 34, 64, 0.08);
}
.rec-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 16px 32px rgba(11, 34, 64, 0.13);
}
.rec-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    font-weight: 800;
    padding: 3px 10px;
    border-radius: 999px;
    margin-bottom: 10px;
    letter-spacing: 0.5px;
}
.rec-card h4 {
    font-family: 'Outfit', sans-serif;
    margin: 0 0 8px 0;
    font-size: 1.12rem;
    font-weight: 800;
}
.rec-card p {
    color: #334155;
    font-size: 0.90rem;
    line-height: 1.58;
    margin: 0;
}

.legend-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
    font-size: 0.76rem;
    font-weight: 700;
}
.legend-chip {
    padding: 5px 12px;
    border-radius: 999px;
    border: 1px solid;
}

section.main div[data-testid="stAlert"] {
    border-radius: 14px !important;
    border: 1px solid #fde68a !important;
    background: #fffbeb !important;
    color: #78350f !important;
    box-shadow: 0 6px 16px rgba(11, 34, 64, 0.06) !important;
}
section[data-testid="stSidebar"] div[data-testid="stAlert"] {
    border-radius: 14px !important;
    border: 1px solid rgba(251, 191, 36, 0.45) !important;
    background: rgba(255, 255, 255, 0.08) !important;
    color: #f8fafc !important;
}

div.stDownloadButton > button {
    background: linear-gradient(90deg, #f59e0b 0%, #ea580c 100%) !important;
    color: #ffffff !important;
    font-weight: 900 !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 13px 28px !important;
    font-size: 0.96rem !important;
    box-shadow: 0 10px 24px rgba(234, 88, 12, 0.30) !important;
    transition: all 0.22s ease !important;
}
div.stDownloadButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 14px 30px rgba(234, 88, 12, 0.45) !important;
}

/* Pie de página fotovoltaico */
.footer-bar {
    margin-top: 34px;
    padding: 18px 24px;
    background: linear-gradient(90deg, #0b2240, #16427a, #0c4a6e);
    border: 1.5px solid #f59e0b;
    border-radius: 16px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    color: #e0f2fe;
    font-size: 0.85rem;
    box-shadow: 0 12px 26px rgba(11, 34, 64, 0.20);
}
</style>
""")

# ==========================================================
# 3. COMPONENTES VISUALES REUTILIZABLES
# ==========================================================
def render_kpi(titulo, valor, subtitulo, icono, estilo="kpi-amber"):
    render_html(f"""
    <div class="kpi-card {estilo}">
        <div class="kpi-top">
            <span class="kpi-label">{titulo}</span>
            <span class="kpi-icon">{icono}</span>
        </div>
        <div class="kpi-value">{valor}</div>
        <div class="kpi-sub">{subtitulo}</div>
    </div>
    """)

def render_unit_intro(etiqueta, titulo, descripcion, color_acento="#f59e0b"):
    render_html(f"""
    <div class="unit-intro" style="border-left: 6px solid {color_acento};">
        <div class="unit-tag" style="color: {color_acento};">{etiqueta}</div>
        <div class="unit-title">{titulo}</div>
        <p class="unit-desc">{descripcion}</p>
    </div>
    """)

def render_sub_section(codigo, titulo, subtitulo=""):
    render_html(f"""
    <div class="sub-wrap">
        <span class="sub-num">{codigo}</span>
        <span class="sub-title-text">{titulo}</span>
    </div>
    """)
    if subtitulo:
        render_html(f'<div class="sub-caption">{subtitulo}</div>')

def render_guide_card(etiqueta, titulo, que_es, para_que, lectura_datos, color="#0284c7", estado=None, estado_ok=True, formula=None):
    estado_html = ""
    if estado:
        bg_e = "#dcfce7" if estado_ok else "#fee2e2"
        col_e = "#15803d" if estado_ok else "#b91c1c"
        bor_e = "#86efac" if estado_ok else "#fca5a5"
        estado_html = f'<span class="guide-status" style="background:{bg_e}; color:{col_e}; border:1px solid {bor_e};">{estado}</span>'
    formula_html = f'<span class="guide-formula">{formula}</span>' if formula else ""
    render_html(f"""
    <div class="guide-card" style="border-top: 4px solid {color};">
        <div class="guide-top">
            <span class="guide-badge" style="background:#f8fafc; color:{color}; border:1.5px solid {color};">{etiqueta}</span>
            {estado_html}
        </div>
        <div class="guide-title">{titulo}</div>
        <div class="guide-row"><b>🔹 ¿Qué es?:</b> {que_es}</div>
        <div class="guide-row"><b>🎯 ¿Para qué sirve?:</b> {para_que}</div>
        <div class="guide-result"><b>📊 En tus datos:</b> {lectura_datos}</div>
        {formula_html}
    </div>
    """)

def render_table_header(titulo, badge):
    render_html(f"""
    <div class="table-header-bar">
        <span class="table-header-title">{titulo}</span>
        <span class="table-header-badge">{badge}</span>
    </div>
    """)

def estilizar_grafica(fig, ax, titulo, xlabel="", ylabel="", color_titulo="#0b2240"):
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#fafcff')
    ax.set_title(titulo, color=color_titulo, fontsize=11.8, fontweight='bold', pad=13)
    ax.set_xlabel(xlabel, color='#334155', fontsize=9.6, fontweight='semibold', labelpad=7)
    ax.set_ylabel(ylabel, color='#334155', fontsize=9.6, fontweight='semibold', labelpad=7)
    ax.tick_params(colors='#475569', labelsize=9)
    ax.grid(color='#dbe6f2', linestyle='--', linewidth=0.8, alpha=0.90)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['bottom', 'left']:
        ax.spines[spine].set_color('#94a3b8')

def cero_limpio(val):
    return 0.0 if abs(val) < 1e-10 else round(float(val), 2)

def formatear_p(p: float) -> str:
    return f"{p:.2e}".replace("e-0", "e-") if p < 0.001 else f"{p:.4f}"

# ==========================================================
# 4. MOTOR DE ENMASCARAMIENTO PII COMPATIBLE CON RE2 (UNIDAD 1)
# ==========================================================
def enmascarar_email_re2(email: str) -> str:
    return re.sub(r'^(.{2}).*(@.*)$', r'\1*****\2', str(email).strip())

def enmascarar_telefono_re2(telefono: str) -> str:
    return re.sub(r'.*(.{4})$', r'***-***-\1', str(telefono).strip())

def enmascarar_medidor_re2(medidor: str) -> str:
    return re.sub(r'.*(.{3})$', r'CFE-******-\1', str(medidor).strip())

@st.cache_data
def generar_demo_privacidad_u1(semilla: int):
    rng = np.random.default_rng(int(semilla) + 999)
    nombres = ['Carlos', 'Mariana', 'Jorge', 'Sofía', 'Luis', 'Valeria', 'Andrés', 'Fernanda', 'Diego', 'Camila', 'Héctor', 'Paola']
    apellidos = ['Hernández', 'Martínez', 'López', 'González', 'Pérez', 'Sánchez', 'Ramírez', 'Torres', 'Flores', 'Vargas']
    dominios = ['gmail.com', 'outlook.com', 'solarhome.mx', 'empresa.mx', 'icloud.com']
    ciudades = ['Cuautla', 'Cuernavaca', 'Yautepec', 'Jiutepec', 'Temixco', 'Ayala']

    n = 150
    ids = [f"SOL-{i:03d}" for i in range(1, n + 1)]
    titulares = [f"{rng.choice(nombres)} {rng.choice(apellidos)}" for _ in range(n)]
    emails = [
        f"{t.split()[0].lower()}.{t.split()[1].lower()}{rng.integers(10, 99)}@{rng.choice(dominios)}"
        for t in titulares
    ]
    telefonos = [f"735-{rng.integers(100, 999)}-{rng.integers(1000, 9999)}" for _ in range(n)]
    medidores = [f"CFE-{rng.integers(100000, 999999)}-{rng.integers(100, 999)}" for _ in range(n)]
    zonas = [rng.choice(ciudades) for _ in range(n)]

    df_pii_crudo = pd.DataFrame({
        'id_vivienda': ids,
        'titular_crm': titulares,
        'email_real': emails,
        'telefono_real': telefonos,
        'medidor_cfe': medidores,
        'ciudad': zonas
    })

    df_pii_protegido = pd.DataFrame({
        'id_vivienda': ids,
        'titular_protegido': [f"{t.split()[0][0]}*** {t.split()[1][0]}***" for t in titulares],
        'email_protegido': [enmascarar_email_re2(e) for e in emails],
        'telefono_protegido': [enmascarar_telefono_re2(p) for p in telefonos],
        'medidor_protegido': [enmascarar_medidor_re2(m) for m in medidores],
        'ciudad': zonas
    })

    return df_pii_crudo, df_pii_protegido

# ==========================================================
# 5. ESTILOS DE TABLAS (MODO LUZ SOLAR · ALTO CONTRASTE)
# ==========================================================
def estilizar_tabla_semillas(df, semilla_actual):
    nombre_activo = SEMILLAS_OPCIONES[semilla_actual]
    def estilos_fila(row):
        es_activa = row['Escenario'] == nombre_activo
        estilos = []
        for col in row.index:
            if es_activa:
                if col == 'Escenario':
                    estilos.append('background-color: #fde68a; color: #78350f; font-weight: 900;')
                elif col in ['p-valor (Prueba t)', 'Ahorro Prom. (MXN)']:
                    estilos.append('background-color: #dcfce7; color: #14532d; font-weight: 800;')
                else:
                    estilos.append('background-color: #fffbeb; color: #0b2240; font-weight: 800;')
            else:
                if col == 'Escenario':
                    estilos.append('background-color: #f1f5f9; color: #0b2240; font-weight: 700;')
                elif col in ['p-valor (Prueba t)', 'Ahorro Prom. (MXN)']:
                    estilos.append('background-color: #f0fdf4; color: #166534; font-weight: 700;')
                elif col in ['Pearson (r)', 'Silueta Máx.', 'Estadístico t']:
                    estilos.append('background-color: #e0f2fe; color: #075985; font-weight: 700;')
                else:
                    estilos.append('background-color: #ffffff; color: #1e293b;')
        return estilos
    return df.style.apply(estilos_fila, axis=1)

def estilizar_tabla_anomalias(df):
    def estilos_fila(row):
        diag = str(row['Diagnostico'])
        estilos = []
        for col in row.index:
            if col == 'id_vivienda':
                estilos.append('background-color: #e0f2fe; color: #075985; font-weight: 800;')
            elif col == 'Diagnostico':
                if 'Outlier' in diag:
                    estilos.append('background-color: #fee2e2; color: #991b1b; font-weight: 800;')
                else:
                    estilos.append('background-color: #fef3c7; color: #92400e; font-weight: 800;')
            else:
                estilos.append('background-color: #ffffff; color: #0f172a; font-weight: 600;')
        return estilos
    return df.style.format({'horas_sol_dia': '{:.2f}', 'kwh_generados_dia': '{:.2f}'}, na_rep='NULL (Vacío)').apply(estilos_fila, axis=1)

def estilizar_tabla_segmento(df, col_seg='segmento'):
    def estilos_fila(row):
        seg = str(row[col_seg])
        if 'Alto' in seg:
            bg_main, txt_main = '#dcfce7', '#14532d'
        elif 'Moderado' in seg:
            bg_main, txt_main = '#fef3c7', '#92400e'
        else:
            bg_main, txt_main = '#fee2e2', '#991b1b'
        estilos = []
        for col in row.index:
            if col in ['cluster', 'Cluster_ID', col_seg]:
                estilos.append(f'background-color: {bg_main}; color: {txt_main}; font-weight: 800;')
            elif 'Ahorro' in col:
                estilos.append('background-color: #f0fdf4; color: #15803d; font-weight: 800;')
            elif 'Z' in col:
                estilos.append('background-color: #e0f2fe; color: #075985; font-weight: 700;')
            else:
                estilos.append('background-color: #ffffff; color: #0b2240; font-weight: 700;')
        return estilos
    return df.style.apply(estilos_fila, axis=1)

def estilizar_base_completa(df):
    def estilos_fila(row):
        if row['id_vivienda'] == '⭐ SIMULACIÓN':
            return ['background-color: #fef08a; color: #78350f; font-weight: 900;'] * len(row)
        estilos = []
        for col in row.index:
            val = row[col]
            if col == 'id_vivienda':
                estilos.append('background-color: #eff6ff; color: #0b2240; font-weight: 800;')
            elif col == 'temporada':
                if val == 'Seca':
                    estilos.append('background-color: #fef3c7; color: #b45309; font-weight: 700;')
                else:
                    estilos.append('background-color: #e0f2fe; color: #0369a1; font-weight: 700;')
            elif col == 'mantenimiento_reciente':
                if val == 'Si':
                    estilos.append('background-color: #dcfce7; color: #15803d; font-weight: 800;')
                else:
                    estilos.append('background-color: #fee2e2; color: #b91c1c; font-weight: 800;')
            elif col == 'ahorro_mensual_mxn':
                estilos.append('background-color: #f0fdf4; color: #15803d; font-weight: 800;')
            elif col == 'segmento':
                s = str(val)
                if 'Alto' in s:
                    estilos.append('background-color: #dcfce7; color: #15803d; font-weight: 800;')
                elif 'Moderado' in s:
                    estilos.append('background-color: #fef3c7; color: #92400e; font-weight: 800;')
                else:
                    estilos.append('background-color: #fee2e2; color: #b91c1c; font-weight: 800;')
            else:
                estilos.append('background-color: #ffffff; color: #0f172a; font-weight: 600;')
        return estilos
    return df.style.apply(estilos_fila, axis=1)

# ==========================================================
# 6. CARGA Y PROCESAMIENTO DE DATOS POR SEMILLA
# ==========================================================
SEMILLAS_OPCIONES = {
    42: "42 · Original (Exposición)",
    108: "108 · Escenario Alternativo 1",
    777: "777 · Escenario Alternativo 2"
}

@st.cache_data
def cargar_y_procesar_datos(semilla: int):
    np.random.seed(int(semilla))
    n = 150
    id_vivienda = [f"SOL-{i:03d}" for i in range(1, n + 1)]
    temporada = np.random.choice(['Seca', 'Lluvias'], size=n, p=[0.55, 0.45])
    mantenimiento = np.random.choice(['Si', 'No'], size=n, p=[0.50, 0.50])

    horas_sol = np.where(
        temporada == 'Seca',
        np.random.normal(6.5, 1.0, n),
        np.random.normal(4.8, 1.0, n)
    )
    horas_sol = np.round(np.clip(horas_sol, 2.0, 10.0), 2)
    bonus_mant = np.where(mantenimiento == 'Si', 3.5, 0.0)
    kwh = np.round(2.0 + (2.6 * horas_sol) + bonus_mant + np.random.normal(0, 1.5, n), 2)
    ahorro = np.round(kwh * 30 * 3.5 + np.random.normal(0, 100, n), 2)

    df_crudo = pd.DataFrame({
        'id_vivienda': id_vivienda,
        'temporada': temporada,
        'mantenimiento_reciente': mantenimiento,
        'horas_sol_dia': horas_sol,
        'kwh_generados_dia': kwh,
        'ahorro_mensual_mxn': ahorro
    })

    # Inyección intencional de calidad (U2-U3)
    df_crudo.loc[[5, 18, 42, 77, 110], 'kwh_generados_dia'] = np.nan
    df_crudo.loc[[12, 65, 99], 'horas_sol_dia'] = np.nan
    df_crudo.loc[10, 'kwh_generados_dia'] = 85.0
    df_crudo.loc[50, 'kwh_generados_dia'] = -12.0
    df_crudo.loc[120, 'kwh_generados_dia'] = 92.5

    # Limpieza (U3): Imputación por mediana + Capping + Z-score
    df_limpio = df_crudo.copy()
    mediana_sol = float(df_limpio['horas_sol_dia'].median())
    mediana_kwh = float(df_limpio['kwh_generados_dia'].median())
    df_limpio['horas_sol_dia'] = df_limpio['horas_sol_dia'].fillna(mediana_sol)
    df_limpio['kwh_generados_dia'] = df_limpio['kwh_generados_dia'].fillna(mediana_kwh)

    Q1 = float(df_limpio['kwh_generados_dia'].quantile(0.25))
    Q3 = float(df_limpio['kwh_generados_dia'].quantile(0.75))
    IQR = Q3 - Q1
    lim_inf = Q1 - 1.5 * IQR
    lim_sup = Q3 + 1.5 * IQR
    df_limpio['kwh_generados_dia'] = df_limpio['kwh_generados_dia'].clip(lim_inf, lim_sup)

    outliers_serie = df_crudo.loc[
        (df_crudo['kwh_generados_dia'] < lim_inf) | (df_crudo['kwh_generados_dia'] > lim_sup),
        'kwh_generados_dia'
    ].sort_values()
    valores_outliers_txt = ", ".join(f"{v:.1f}" for v in outliers_serie.tolist())

    tukey_info = {
        'Q1': round(Q1, 2),
        'Q3': round(Q3, 2),
        'IQR': round(IQR, 2),
        'lim_inf': round(lim_inf, 2),
        'lim_sup': round(lim_sup, 2),
        'mediana_sol': round(mediana_sol, 2),
        'mediana_kwh': round(mediana_kwh, 2),
        'nulos_kwh': int(df_crudo['kwh_generados_dia'].isna().sum()),
        'nulos_sol': int(df_crudo['horas_sol_dia'].isna().sum()),
        'n_outliers': int(len(outliers_serie)),
        'valores_outliers_txt': valores_outliers_txt
    }

    scaler = StandardScaler()
    df_limpio[['horas_sol_z', 'kwh_z', 'ahorro_z']] = scaler.fit_transform(
        df_limpio[['horas_sol_dia', 'kwh_generados_dia', 'ahorro_mensual_mxn']]
    )

    # K-Means y Silueta (U5)
    X_cluster = df_limpio[['horas_sol_z', 'kwh_z']]
    rango_k = list(range(2, 7))
    siluetas = []
    for k in rango_k:
        km = KMeans(n_clusters=k, random_state=int(semilla), n_init=10)
        siluetas.append(silhouette_score(X_cluster, km.fit_predict(X_cluster)))

    mejor_k = rango_k[np.argmax(siluetas)]
    km_final = KMeans(n_clusters=mejor_k, random_state=int(semilla), n_init=10)
    df_limpio['cluster'] = km_final.fit_predict(X_cluster)

    orden = df_limpio.groupby('cluster')['kwh_generados_dia'].mean().sort_values().index
    if mejor_k == 2:
        nombres = ['Bajo Rendimiento (Prioridad Mantenimiento)', 'Alto Rendimiento (Óptimo)']
    elif mejor_k == 3:
        nombres = ['Bajo Rendimiento (Sombra/Suciedad)', 'Rendimiento Moderado (Estándar)', 'Alto Rendimiento (Óptimo)']
    else:
        nombres = [f'Segmento {i+1} (Nivel {i+1})' for i in range(mejor_k)]

    mapa_nombres = dict(zip(orden, nombres))
    df_limpio['segmento'] = df_limpio['cluster'].map(mapa_nombres)

    centroides_reales = km_final.cluster_centers_ * scaler.scale_[:2] + scaler.mean_[:2]
    df_centroides = pd.DataFrame({
        'Cluster_ID': list(range(mejor_k)),
        'Segmento': [mapa_nombres[c] for c in range(mejor_k)],
        'Centroide_Horas_Sol': np.round(centroides_reales[:, 0], 2),
        'Centroide_kWh_Dia': np.round(centroides_reales[:, 1], 2),
        'Centroide_Horas_Z': np.round(km_final.cluster_centers_[:, 0], 2),
        'Centroide_kWh_Z': np.round(km_final.cluster_centers_[:, 1], 2)
    }).sort_values('Centroide_kWh_Dia').reset_index(drop=True)

    return df_crudo, df_limpio, rango_k, siluetas, mejor_k, scaler, km_final, mapa_nombres, nombres, df_centroides, tukey_info

@st.cache_data
def resumir_las_tres_semillas():
    filas = []
    for sem, nombre_esc in SEMILLAS_OPCIONES.items():
        _, df_l, _, sils, mk, _, _, _, _, _, _ = cargar_y_procesar_datos(sem)
        g_si = df_l[df_l['mantenimiento_reciente'] == 'Si']['kwh_generados_dia']
        g_no = df_l[df_l['mantenimiento_reciente'] == 'No']['kwh_generados_dia']
        _, p_lev = stats.levene(g_si, g_no)
        t_val, p_t = stats.ttest_ind(g_si, g_no, equal_var=(p_lev > 0.05))
        reg = stats.linregress(df_l['horas_sol_dia'], df_l['kwh_generados_dia'])
        filas.append({
            'Escenario': nombre_esc,
            'Media (kWh/día)': round(df_l['kwh_generados_dia'].mean(), 2),
            'Mediana (kWh/día)': round(df_l['kwh_generados_dia'].median(), 2),
            'Ahorro Prom. (MXN)': round(df_l['ahorro_mensual_mxn'].mean(), 2),
            'Ganancia Mant. (kWh)': round(g_si.mean() - g_no.mean(), 2),
            'Estadístico t': round(t_val, 2),
            'p-valor (Prueba t)': formatear_p(p_t),
            'Pearson (r)': round(reg.rvalue, 3),
            'k Óptimo': mk,
            'Silueta Máx.': round(max(sils), 3)
        })
    return pd.DataFrame(filas)

# ==========================================================
# 7. BARRA LATERAL: CENTRO DE CONTROL
# ==========================================================
render_html("""
<div class="sidebar-brand">
    <svg width="38" height="38" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
        <circle cx="24" cy="24" r="9" fill="#fbbf24"/>
        <circle cx="24" cy="24" r="14" stroke="#7dd3fc" stroke-width="1.6" stroke-dasharray="4 3"/>
        <path d="M24 3V8M24 40V45M3 24H8M40 24H45M9.2 9.2L12.7 12.7M35.3 35.3L38.8 38.8M38.8 9.2L35.3 12.7M12.7 35.3L9.2 38.8" stroke="#fde047" stroke-width="2.2" stroke-linecap="round"/>
    </svg>
    <div class="sidebar-brand-title">SOLAR ANALYTICS</div>
    <div class="sidebar-brand-sub">Control Deck · INC-2505</div>
</div>
""", contenedor=st.sidebar)

render_html('<div class="sb-section-tag">🎲 01 · Escenario de Semillas</div>', contenedor=st.sidebar)
st.sidebar.caption("Alterna entre la semilla original (42) y las 2 alternativas (108 y 777).")

semilla_activa = st.sidebar.radio(
    "Selecciona la semilla:",
    options=[42, 108, 777],
    format_func=lambda s: SEMILLAS_OPCIONES[s],
    index=0,
    label_visibility="collapsed"
)

(
    df_crudo, df_limpio, rango_k, siluetas, mejor_k,
    scaler, km_final, mapa_nombres, nombres_seg, df_centroides, tukey_info
) = cargar_y_procesar_datos(semilla_activa)

df_pii_crudo, df_pii_protegido = generar_demo_privacidad_u1(semilla_activa)

st.sidebar.divider()
render_html('<div class="sb-section-tag">🎛️ 02 · Filtros de Base</div>', contenedor=st.sidebar)
st.sidebar.caption("Modifican KPIs, gráficas y los 150 registros en vivo.")

filtro_temp = st.sidebar.multiselect("🌦️ Temporada:", options=['Seca', 'Lluvias'], default=['Seca', 'Lluvias'])
filtro_mant = st.sidebar.multiselect("🛠️ ¿Mantenimiento Reciente?:", options=['Si', 'No'], default=['Si', 'No'])

min_sol = float(df_limpio['horas_sol_dia'].min())
max_sol = float(df_limpio['horas_sol_dia'].max())
rango_sol = st.sidebar.slider(
    "☀️ Filtrar por Horas de Sol:",
    min_value=min_sol,
    max_value=max_sol,
    value=(min_sol, max_sol),
    step=0.1,
    key=f"rango_sol_{semilla_activa}"
)

df_filtrado = df_limpio[
    (df_limpio['temporada'].isin(filtro_temp)) &
    (df_limpio['mantenimiento_reciente'].isin(filtro_mant)) &
    (df_limpio['horas_sol_dia'] >= rango_sol[0]) &
    (df_limpio['horas_sol_dia'] <= rango_sol[1])
]

st.sidebar.divider()
render_html('<div class="sb-section-tag">⚡ 03 · Simulador Predictivo</div>', contenedor=st.sidebar)
st.sidebar.caption("Proyecta una vivienda nueva en U4, U5 y al inicio de la tabla (U6).")

reg_global = stats.linregress(df_limpio['horas_sol_dia'], df_limpio['kwh_generados_dia'])
horas_sim = st.sidebar.slider("Horas de radiación solar (Simulación):", min_value=2.0, max_value=10.0, value=7.5, step=0.25)

kwh_est = round(reg_global.intercept + reg_global.slope * horas_sim, 2)
ahorro_est = round(kwh_est * 30 * 3.5, 2)
potencial_pct = int(min(max((kwh_est / max(float(df_limpio['kwh_generados_dia'].max()), 1.0)) * 100, 5), 100))

sim_scaled = scaler.transform(pd.DataFrame(
    [[horas_sim, kwh_est, ahorro_est]],
    columns=['horas_sol_dia', 'kwh_generados_dia', 'ahorro_mensual_mxn']
))
sim_cluster = km_final.predict(pd.DataFrame(sim_scaled[:, :2], columns=['horas_sol_z', 'kwh_z']))[0]
sim_segmento = mapa_nombres[sim_cluster]

if "Alto" in sim_segmento:
    sim_bg = "linear-gradient(155deg, rgba(22, 163, 74, 0.30) 0%, rgba(9, 25, 48, 0.96) 78%)"
    sim_border = "#4ade80"
    sim_tag_color = "#86efac"
elif "Moderado" in sim_segmento:
    sim_bg = "linear-gradient(155deg, rgba(245, 158, 11, 0.32) 0%, rgba(9, 25, 48, 0.96) 78%)"
    sim_border = "#fbbf24"
    sim_tag_color = "#fde047"
else:
    sim_bg = "linear-gradient(155deg, rgba(220, 38, 38, 0.30) 0%, rgba(9, 25, 48, 0.96) 78%)"
    sim_border = "#f87171"
    sim_tag_color = "#fca5a5"

render_html(f"""
<div class="sim-box" style="background:{sim_bg}; border:1.5px solid {sim_border};">
    <div style="font-family:'JetBrains Mono',monospace; font-size:0.70rem; color:#fde047; font-weight:800; text-transform:uppercase; letter-spacing:0.7px;">⭐ Vivienda Simulada en Vivo</div>
    <div style="font-family:'Outfit',sans-serif; font-size:1.85rem; font-weight:900; color:#ffffff; margin:4px 0;">{kwh_est:.2f} kWh/día</div>
    <div style="font-size:1.02rem; color:#86efac; font-weight:800;">💰 ${ahorro_est:,.2f} MXN / mes</div>
    <div class="sim-bar-bg"><div class="sim-bar-fill" style="width:{potencial_pct}%;"></div></div>
    <div style="font-size:0.72rem; color:#e2e8f0; margin-bottom:8px;">Potencial solar: <b>{potencial_pct}%</b> del máximo histórico</div>
    <hr style="margin:8px 0;">
    <div style="font-size:0.72rem; color:#bae6fd;">Perfil K-Means asignado (Clúster C{sim_cluster}):</div>
    <div style="font-size:0.86rem; color:{sim_tag_color}; font-weight:800; margin-top:2px;">● {sim_segmento}</div>
</div>
""", contenedor=st.sidebar)

st.sidebar.info("🔒 **Privacidad por Diseño (U1):** Explora la Pestaña U1 para probar el enmascaramiento RE2 en tiempo real.")

# ==========================================================
# 8. ENCABEZADO HERO 2.0 Y COMPARADOR DE SEMILLAS
# ==========================================================
valor_anual_millones = (df_limpio['ahorro_mensual_mxn'].sum() * 12) / 1_000_000
ahorro_mensual_flota_global = df_limpio['ahorro_mensual_mxn'].sum()

render_html(f"""
<div class="hero-container">
    <div class="hero-ribbon"></div>
    <div class="hero-grid">
        <div class="hero-left">
            <div class="hero-top-row">
                <span class="pill">⚡ INC-2505 · Análisis y Exploración de Datos</span>
                <span class="pill pill-blue">🏠 150 Viviendas Monitoreadas</span>
                <span class="pill pill-slate">🎲 Semilla {SEMILLAS_OPCIONES[semilla_activa]}</span>
                <span class="pill-live"><span class="live-dot"></span>6 Unidades Activas</span>
            </div>
            <h1 class="hero-title">☀️ Eficiencia de Paneles Solares y Ahorro Eléctrico</h1>
            <p class="hero-desc">
                <b>Pregunta de decisión:</b> <i>¿Qué factores determinan la generación eléctrica diaria y cómo debemos
                segmentar a las viviendas para priorizar las rutas de mantenimiento preventivo?</i>
            </p>
            <div class="author-bar">
                <span>👨‍💻 <b>Yair Gustavo Tapia Vazquez</b></span>
                <span class="author-id">No. Control: 23680100</span>
                <span style="color:#bae6fd;">TecNM · Instituto Tecnológico de Cuautla</span>
            </div>
        </div>
        <div class="hero-right">
            <div class="hero-metric-kicker">💎 Valor Energético Protegido</div>
            <div class="hero-metric-big">${valor_anual_millones:.2f}M MXN</div>
            <div class="hero-metric-sub">▲ ${ahorro_mensual_flota_global:,.0f} MXN / mes en 150 casas</div>
            <div class="hero-mini-row">
                <span>Tarifa base: <b>$3.50/kWh</b></span>
                <span>K-Means: <b>k = {mejor_k}</b></span>
            </div>
        </div>
    </div>
</div>
""")

with st.expander("🔍 Comparativa exacta de los 3 escenarios de semilla (42, 108 y 777)", expanded=False):
    df_3_sem = resumir_las_tres_semillas()
    render_table_header("🎲 Resumen Multiescenario (Fila resaltada = Semilla Activa)", f"Activa: {semilla_activa}")
    st.dataframe(
        estilizar_tabla_semillas(df_3_sem, semilla_activa),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Media (kWh/día)": st.column_config.NumberColumn("Media", format="%.2f kWh"),
            "Mediana (kWh/día)": st.column_config.NumberColumn("Mediana", format="%.2f kWh"),
            "Ahorro Prom. (MXN)": st.column_config.NumberColumn("Ahorro Prom.", format="$%,.2f MXN"),
            "Ganancia Mant. (kWh)": st.column_config.NumberColumn("Bono Mant.", format="+%.2f kWh"),
            "Estadístico t": st.column_config.NumberColumn("Estadístico t", format="%.2f"),
            "p-valor (Prueba t)": st.column_config.TextColumn("p-valor (t)"),
            "Pearson (r)": st.column_config.NumberColumn("Pearson r", format="%.3f"),
            "Silueta Máx.": st.column_config.NumberColumn("Silueta Máx.", format="%.3f")
        }
    )

# ==========================================================
# 9. KPIs GLOBALES
# ==========================================================
if df_filtrado.empty:
    st.warning("⚠️ Ninguna vivienda cumple con los filtros seleccionados. Ajusta los controles de la barra lateral.")
    st.stop()

ahorro_total_flota = df_filtrado['ahorro_mensual_mxn'].sum()

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi("Viviendas Filtradas", f"{len(df_filtrado)} / 150", f"📌 {len(df_filtrado)/150*100:.1f}% de la muestra total", "🏠", "kpi-sky")
with k2:
    render_kpi("Generación Promedio", f"{df_filtrado['kwh_generados_dia'].mean():.2f} kWh", f"⚡ Dispersión: ±{df_filtrado['kwh_generados_dia'].std():.2f} kWh", "☀️", "kpi-amber")
with k3:
    render_kpi("Mediana Generación", f"{df_filtrado['kwh_generados_dia'].median():.2f} kWh", f"🌤️ Sol promedio: {df_filtrado['horas_sol_dia'].mean():.2f} hrs/día", "📊", "kpi-sky")
with k4:
    render_kpi("Ahorro Mensual Prom.", f"${df_filtrado['ahorro_mensual_mxn'].mean():,.0f} MXN", f"💵 Flota filtrada: ${ahorro_total_flota:,.0f} MXN/mes", "💰", "kpi-emerald")

st.write("")

# ==========================================================
# 10. PESTAÑAS DE LAS 6 UNIDADES
# ==========================================================
tab_u1, tab_u2, tab_u3, tab_u4, tab_u5, tab_u6 = st.tabs([
    "🔒 U1 · Fundamentos y Privacidad",
    "📊 U2 · Descriptiva y Tukey",
    "🧹 U3 · Limpieza y Z-Score",
    "📈 U4 · Inferencia y Regresión",
    "🎯 U5 · Segmentación K-Means",
    "🚀 U6 · Decisiones y Datos"
])

# ==========================================================
# UNIDAD 1: FUNDAMENTOS, DISEÑO DEL DATASET Y PRIVACIDAD
# ==========================================================
with tab_u1:
    render_unit_intro(
        "UNIDAD 1 · FUNDAMENTOS, DISEÑO DE DATOS Y ÉTICA",
        "Reproducibilidad Científica, Privacidad por Diseño y Enmascaramiento RE2",
        "Antes de analizar números, todo proyecto de Ciencia de Datos debe definir qué problema resuelve, garantizar que sus resultados sean reproducibles y asegurar que ningún dato personal identificable (PII) quede expuesto.",
        color_acento="#16a34a"
    )

    render_sub_section(
        "1.1",
        "Arquitectura de Privacidad en 3 Capas y Principios Éticos",
        "Cómo se separa la identidad del cliente (CRM) de la capa analítica pública."
    )
    p1, p2, p3 = st.columns(3)
    with p1:
        render_html("""
        <div class="pipe-card" style="border-top: 4px solid #dc2626;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.70rem; color:#b91c1c; font-weight:800;">CAPA 1 · CRM PRIVADO</div>
            <div style="font-family:'Outfit',sans-serif; font-size:1.06rem; font-weight:800; color:#0b2240; margin:6px 0;">📥 Ingesta con PII</div>
            <div style="font-size:0.86rem; color:#334155; line-height:1.52;">Almacena nombre, correo, teléfono y medidor CFE bajo acceso restringido; nunca se expone en el dashboard.</div>
        </div>
        """)
    with p2:
        render_html("""
        <div class="pipe-card" style="border-top: 4px solid #f59e0b;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.70rem; color:#b45309; font-weight:800;">CAPA 2 · FILTRO RE2</div>
            <div style="font-family:'Outfit',sans-serif; font-size:1.06rem; font-weight:800; color:#0b2240; margin:6px 0;">⚙️ Vista Enmascarada</div>
            <div style="font-size:0.86rem; color:#334155; line-height:1.52;">Aplica <code>regexp_replace</code> en <code>v_datos_anonimizados</code> ocultando usuario de email, prefijo telefónico y medidor.</div>
        </div>
        """)
    with p3:
        render_html("""
        <div class="pipe-card" style="border-top: 4px solid #16a34a;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.70rem; color:#15803d; font-weight:800;">CAPA 3 · ANALÍTICA U2–U6</div>
            <div style="font-family:'Outfit',sans-serif; font-size:1.06rem; font-weight:800; color:#0b2240; margin:6px 0;">✅ Minimización Total</div>
            <div style="font-size:0.86rem; color:#334155; line-height:1.52;">Solo viajan claves seudonimizadas (<code>SOL-001</code> a <code>SOL-150</code>) y variables energéticas hacia los modelos.</div>
        </div>
        """)

    u1_a, u1_b = st.columns(2)
    with u1_a:
        render_guide_card(
            "PRINCIPIO 1 · ÉTICA",
            "Privacidad por Diseño y Minimización de PII",
            "<b>PII</b> (Información de Identificación Personal) es cualquier dato que identifica a una persona (nombre, correo, teléfono, medidor). La minimización consiste en <b>excluir esos campos</b> desde el diseño.",
            "Evita filtraciones legales o de seguridad cuando el dashboard se publica en la nube; para calcular regresión o K-Means no se necesita saber quién vive en la casa.",
            "Solo pasan a U2–U6 las claves seudonimizadas <b>SOL-001 a SOL-150</b> y las 5 variables energéticas. El cruce con direcciones queda restringido al CRM privado.",
            color="#16a34a",
            estado="✅ 0% PII Expuesta",
            estado_ok=True
        )
    with u1_b:
        render_guide_card(
            "PRINCIPIO 2 · REPRODUCIBILIDAD",
            "Semilla Pseudoaleatoria Fija (seed = 42)",
            "Una semilla es el punto de arranque matemático del generador de números aleatorios en Python (<code>np.random.seed</code>).",
            "Garantiza que cualquier auditor o docente que ejecute el código obtenga exactamente las mismas 150 viviendas y resultados, pudiendo también probar otros escenarios.",
            f"Actualmente estás viendo la <b>Semilla {semilla_activa}</b>. Puedes cambiar a <code>108</code> o <code>777</code> en la barra lateral para validar que todo el modelo se recalcula en vivo.",
            color="#0284c7",
            estado=f"🎲 Activa: {semilla_activa}",
            estado_ok=True,
            formula=f"np.random.seed({semilla_activa})  →  150 hogares reproducibles"
        )

    st.divider()

    render_sub_section(
        "1.2",
        "Diccionario de las 6 Variables del Modelo Solar",
        "Cada columna cumple un rol específico dentro del flujo estadístico y de negocio."
    )
    diccionario_df = pd.DataFrame([
        {"Variable": "id_vivienda", "Tipo": "Categórica (ID)", "Unidad donde actúa": "U1 · U6", "Para qué sirve": "Identifica de forma anónima a cada hogar (SOL-001 a SOL-150) sin exponer identidad real."},
        {"Variable": "temporada", "Tipo": "Categórica", "Unidad donde actúa": "U2 · Filtros", "Para qué sirve": "Modela el contraste estacional: Seca (55%, ~6.5 h sol) frente a Lluvias (45%, ~4.8 h sol)."},
        {"Variable": "mantenimiento_reciente", "Tipo": "Binaria (Sí/No)", "Unidad donde actúa": "U4 (Prueba t)", "Para qué sirve": "Permite comprobar estadísticamente si el lavado preventivo aumenta la generación diaria."},
        {"Variable": "horas_sol_dia", "Tipo": "Numérica Continua", "Unidad donde actúa": "U3 · U4 · U5", "Para qué sirve": "Variable predictora principal (X) de la Regresión Lineal y eje horizontal de K-Means."},
        {"Variable": "kwh_generados_dia", "Tipo": "Numérica Continua", "Unidad donde actúa": "U2 · U3 · U4 · U5", "Para qué sirve": "Variable objetivo (Y). Incluye nulos y outliers inducidos para demostrar limpieza."},
        {"Variable": "ahorro_mensual_mxn", "Tipo": "Numérica Continua", "Unidad donde actúa": "U5 · U6", "Para qué sirve": "Traduce la energía a impacto financiero real usando una tarifa de $3.50 MXN/kWh."}
    ])
    styled_dic = (
        diccionario_df.style
        .set_properties(subset=['Variable'], **{'background-color': '#fef3c7', 'color': '#92400e', 'font-weight': '800'})
        .set_properties(subset=['Tipo', 'Unidad donde actúa'], **{'background-color': '#e0f2fe', 'color': '#075985', 'font-weight': '700'})
        .set_properties(subset=['Para qué sirve'], **{'background-color': '#ffffff', 'color': '#1e293b'})
    )
    render_table_header("📚 Esquema de Variables Analíticas", "6 Columnas · 150 Registros")
    st.dataframe(styled_dic, use_container_width=True, hide_index=True)

    st.divider()

    render_sub_section(
        "1.3",
        "Enmascaramiento en la Ingesta con Motor RE2 (Simulador Interactivo)",
        "Cómo funcionan las expresiones regulares (RegEx) de DuckDB para ocultar datos sensibles al entrar al sistema."
    )
    re1, re2 = st.columns(2)
    with re1:
        render_guide_card(
            "PATRÓN RE2 · CORREO",
            "Enmascaramiento de Email",
            "Expresión regular con dos grupos de captura: <code>(.{2})</code> guarda los primeros 2 caracteres y <code>(@.*)</code> conserva el dominio.",
            "Oculta la identidad del usuario manteniendo visible el proveedor de correo para soporte o auditoría.",
            "Ejemplo: <code>yair.tapia@solarhome.mx</code> se transforma automáticamente en <code>ya*****@solarhome.mx</code>.",
            color="#0284c7",
            formula="regexp_replace(email, '^(.{2}).*(@.*)$', '$1*****$2')"
        )
    with re2:
        render_guide_card(
            "PATRÓN RE2 · TELÉFONO Y MEDIDOR",
            "Enmascaramiento de Dígitos Finales",
            "El patrón <code>.*(.{4})$</code> consume todo el texto inicial y captura únicamente los últimos 4 dígitos del número.",
            "Impide realizar llamadas o localizar una cuenta de CFE, pero permite confirmar la terminación con el titular.",
            "Ejemplo: <code>735-248-9104</code> pasa a <code>***-***-9104</code> y el medidor a <code>CFE-******-573</code>.",
            color="#ea580c",
            formula="regexp_replace(phone, '.*(.{4})$', '***-***-$1')"
        )

    in_col, out_col = st.columns([1.05, 1.15])
    with in_col:
        st.caption("✏️ Prueba en vivo: escribe cualquier dato ficticio para ver el filtrado RE2 al instante:")
        inp_nombre = st.text_input("👤 Nombre completo del titular (PII):", value="Yair Gustavo Tapia")
        inp_email = st.text_input("📧 Correo electrónico (PII):", value="yair.tapia@solarhome.mx")
        inp_tel = st.text_input("📱 Teléfono celular (PII):", value="735-248-9104")
        inp_med = st.text_input("⚡ Número de medidor CFE (PII):", value="CFE-849201-573")

    partes_nom = [p for p in inp_nombre.strip().split() if p]
    nom_mask = " ".join([f"{p[0]}***" for p in partes_nom]) if partes_nom else "***"
    email_mask = enmascarar_email_re2(inp_email)
    tel_mask = enmascarar_telefono_re2(inp_tel)
    med_mask = enmascarar_medidor_re2(inp_med)

    with out_col:
        render_html(f"""
        <div class="sec-output-box">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.74rem; color:#15803d; font-weight:800; letter-spacing:0.6px; text-transform:uppercase; margin-bottom:12px;">
                🛡️ Salida Protegida en Tiempo Real (v_datos_anonimizados → Capa Analítica)
            </div>
            <div class="sec-row"><span style="color:#475569;">clave_seudonima</span><span style="color:#b45309; font-weight:800;">SOL-151 (ID Interno)</span></div>
            <div class="sec-row"><span style="color:#475569;">titular_protegido</span><span style="color:#15803d; font-weight:800;">{nom_mask}</span></div>
            <div class="sec-row"><span style="color:#475569;">email_protegido (RE2)</span><span style="color:#0369a1; font-weight:800;">{email_mask}</span></div>
            <div class="sec-row"><span style="color:#475569;">telefono_protegido (RE2)</span><span style="color:#0b2240; font-weight:800;">{tel_mask}</span></div>
            <div class="sec-row"><span style="color:#475569;">medidor_protegido (RE2)</span><span style="color:#c2410c; font-weight:800;">{med_mask}</span></div>
            <div style="font-size:0.82rem; color:#166534; margin-top:10px;">
                ✅ <b>Resultado:</b> Los datos personales quedan filtrados en la capa de ingesta; nunca llegan a los modelos estadísticos.
            </div>
        </div>
        """)

    st.divider()

    render_sub_section(
        "1.4",
        "Auditoría Masiva: Capa Cruda (CRM Ficticio) vs. Vista Anonimizada",
        "Contraste de los primeros registros antes y después de aplicar el filtro de seguridad."
    )
    c_raw_u1, c_sec_u1 = st.columns(2)
    with c_raw_u1:
        render_table_header("🚨 ANTES: Capa Cruda CRM (PII Expuesta)", "Acceso restringido")
        styled_raw_u1 = (
            df_pii_crudo.head(12).style
            .set_properties(subset=['id_vivienda'], **{'background-color': '#eff6ff', 'color': '#0b2240', 'font-weight': '800'})
            .set_properties(subset=['titular_crm', 'email_real', 'telefono_real', 'medidor_cfe'], **{'background-color': '#fee2e2', 'color': '#991b1b', 'font-weight': '700'})
            .set_properties(subset=['ciudad'], **{'background-color': '#ffffff', 'color': '#334155'})
        )
        st.dataframe(styled_raw_u1, use_container_width=True, hide_index=True, height=320)

    with c_sec_u1:
        render_table_header("🛡️ DESPUÉS: Vista v_datos_anonimizados (RE2)", "150 registros protegidos")
        styled_sec_u1 = (
            df_pii_protegido.head(12).style
            .set_properties(subset=['id_vivienda'], **{'background-color': '#eff6ff', 'color': '#0b2240', 'font-weight': '800'})
            .set_properties(subset=['titular_protegido', 'email_protegido', 'telefono_protegido', 'medidor_protegido'], **{'background-color': '#dcfce7', 'color': '#14532d', 'font-weight': '800'})
            .set_properties(subset=['ciudad'], **{'background-color': '#ffffff', 'color': '#334155'})
        )
        st.dataframe(styled_sec_u1, use_container_width=True, hide_index=True, height=320)

    with st.expander("💻 Ver código SQL de Anonimización compatible con DuckDB (Motor RE2)", expanded=False):
        st.code("""-- Escenario B: Anonimización en la Ingesta (Privacy by Design - Motor RE2 DuckDB)
CREATE VIEW v_datos_anonimizados AS
SELECT
    id_vivienda,
    regexp_replace(email_real, '^(.{2}).*(@.*)$', '$1*****$2') AS email_protegido,
    regexp_replace(telefono_real, '.*(.{4})$', '***-***-$1') AS telefono_protegido,
    regexp_replace(medidor_cfe, '.*(.{3})$', 'CFE-******-$1') AS medidor_protegido,
    ciudad
FROM crm_viviendas_raw;

CREATE TABLE historico_viviendas_seguro AS
SELECT * FROM v_datos_anonimizados;""", language="sql")

# ==========================================================
# UNIDAD 2: ESTADÍSTICA DESCRIPTIVA Y DETECCIÓN DE ANOMALÍAS
# ==========================================================
with tab_u2:
    render_unit_intro(
        "UNIDAD 2 · ESTADÍSTICA DESCRIPTIVA Y ANÁLISIS EXPLORATORIO (EDA)",
        "Caracterización Base, Dispersión Robusta y Auditoría de Sensores (Tukey)",
        "Antes de limpiar o modelar, debemos radiografiar los datos crudos: descubrir dónde se concentra la generación normal, qué tan dispersos están los hogares y qué lecturas son errores físicos de sensores.",
        color_acento="#f59e0b"
    )

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        render_kpi("Lecturas Nulas (NaN)", f"{tukey_info['nulos_kwh'] + tukey_info['nulos_sol']}", f"{tukey_info['nulos_kwh']} en kWh · {tukey_info['nulos_sol']} en Horas Sol", "⚠️", "kpi-amber")
    with d2:
        render_kpi("Outliers (Tukey)", f"{tukey_info['n_outliers']}", "Lecturas fuera de fronteras IQR", "🚨", "kpi-coral")
    with d3:
        render_kpi("Desv. Estándar Cruda", f"±{df_crudo['kwh_generados_dia'].std():.2f} kWh", "Inflada artificialmente por picos", "📉", "kpi-coral")
    with d4:
        render_kpi("Rango Crudo Real", f"{df_crudo['kwh_generados_dia'].min():.1f} a {df_crudo['kwh_generados_dia'].max():.1f}", "kWh/día (Incluye valor negativo)", "🔎", "kpi-sky")

    render_sub_section(
        "2.1",
        "¿Qué Mide Cada Estadístico Descriptivo y Para Qué Sirve?",
        "Explicación paso a paso de las métricas que usamos para auditar los 150 sensores solares."
    )
    u2_g1, u2_g2 = st.columns(2)
    with u2_g1:
        render_guide_card(
            "TENDENCIA CENTRAL",
            "Media Aritmética vs. Mediana",
            "La <b>Media</b> suma todo y divide entre el total; la <b>Mediana</b> es el valor exacto del medio al ordenar los datos de menor a mayor.",
            "Comparar ambas revela si existen errores extremos. Si los datos tienen picos irreales, la media se desvía mientras la mediana resiste sin alterarse.",
            f"En crudo la media es <b>{df_crudo['kwh_generados_dia'].mean():.2f} kWh</b> (arrastrada por los picos de 85 y 92.5), mientras la mediana ya señala el centro real: <b>{df_crudo['kwh_generados_dia'].median():.2f} kWh</b>.",
            color="#f59e0b"
        )
    with u2_g2:
        render_guide_card(
            "DISPERSIÓN CLÁSICA",
            "Desviación Estándar (σ)",
            "Mide qué tanto se alejan en promedio las lecturas individuales respecto a la media.",
            "Cuantifica la estabilidad del sistema. Un valor exageradamente alto advierte de fallos severos de medición o alta inestabilidad entre viviendas.",
            f"Con los datos crudos la desviación se dispara a <b>±{df_crudo['kwh_generados_dia'].std():.2f} kWh</b>; tras limpiar en U3 bajará a <b>±{df_limpio['kwh_generados_dia'].std():.2f} kWh</b>.",
            color="#0284c7"
        )

    u2_g3, u2_g4 = st.columns(2)
    with u2_g3:
        render_guide_card(
            "DISPERSIÓN ROBUSTA",
            "Cuartiles (Q1, Q3) y Rango Intercuartílico (IQR)",
            "<b>Q1</b> (percentil 25) y <b>Q3</b> (percentil 75) encierran el <b>50 % central</b> y más estable de los hogares. El IQR es simplemente su resta.",
            "Permite medir la variabilidad normal de los paneles ignorando matemáticamente el 25 % inferior y el 25 % superior donde suelen esconderse los errores.",
            f"El 50 % central de tus viviendas opera entre <b>{tukey_info['Q1']}</b> y <b>{tukey_info['Q3']} kWh/día</b>, dando un <b>IQR = {tukey_info['IQR']} kWh</b>.",
            color="#16a34a",
            formula=f"IQR = Q3 ({tukey_info['Q3']}) - Q1 ({tukey_info['Q1']}) = {tukey_info['IQR']} kWh"
        )
    with u2_g4:
        render_guide_card(
            "DETECCIÓN DE ANOMALÍAS",
            "Regla de Tukey (Fronteras 1.5 × IQR)",
            "Fórmula estadística que calcula un 'piso' y un 'techo' de operación normal a partir de los cuartiles.",
            "Automatiza la detección objetiva de <b>outliers</b> (inversores rotos o picos imposibles) sin depender de opiniones subjetivas.",
            f"Toda lectura fuera de <b>[{tukey_info['lim_inf']}, {tukey_info['lim_sup']}] kWh</b> dispara alerta. Así se aislaron los <b>{tukey_info['n_outliers']} casos atípicos</b> ({tukey_info['valores_outliers_txt']} kWh).",
            color="#dc2626",
            estado=f"🚨 {tukey_info['n_outliers']} Outliers",
            estado_ok=False,
            formula=f"Límites = [Q1 - 1.5·IQR , Q3 + 1.5·IQR] = [{tukey_info['lim_inf']} , {tukey_info['lim_sup']}]"
        )

    st.divider()

    render_sub_section(
        "2.2",
        "Exploración Visual: Boxplots (Diagramas de Caja y Bigotes)",
        "Cómo leer visualmente las anomalías crudas y la diferencia energética entre temporadas."
    )
    col_u2a, col_u2b = st.columns(2)
    with col_u2a:
        fig1, ax1 = plt.subplots(figsize=(6, 4.1))
        sns.boxplot(
            y=df_crudo['kwh_generados_dia'],
            color='#f87171',
            width=0.38,
            boxprops=dict(edgecolor='#b91c1c', linewidth=1.7),
            medianprops=dict(color='#0b2240', linewidth=2.5),
            whiskerprops=dict(color='#b91c1c', linewidth=1.5),
            capprops=dict(color='#b91c1c', linewidth=1.5),
            flierprops=dict(marker='D', markerfacecolor='#f59e0b', markeredgecolor='#991b1b', markersize=8.5),
            ax=ax1
        )
        ax1.axhline(tukey_info['lim_sup'], color='#ea580c', linestyle='--', linewidth=1.6, label=f"Techo Tukey ({tukey_info['lim_sup']})")
        ax1.axhline(tukey_info['lim_inf'], color='#0284c7', linestyle='--', linewidth=1.6, label=f"Piso Tukey ({tukey_info['lim_inf']})")
        estilizar_grafica(fig1, ax1, "Auditoría Cruda: Outliers en Diamante (Tukey)", "", "kWh por día", "#991b1b")
        ax1.legend(facecolor='#ffffff', edgecolor='#cbd5e1', labelcolor='#0f172a', fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)
        render_html("""
        <div class="chart-note">
            <b>📖 Cómo leer esta gráfica:</b> La caja roja es el 50 % central de los hogares, la línea oscura es la mediana y los
            <b>diamantes dorados</b> fuera de las líneas punteadas son las lecturas atípicas que aplastan la escala vertical.
        </div>
        """)

    with col_u2b:
        fig2, ax2 = plt.subplots(figsize=(6, 4.1))
        orden_temp = ['Seca', 'Lluvias']
        temp_presentes = [t for t in orden_temp if t in df_filtrado['temporada'].unique()]
        sns.boxplot(
            data=df_filtrado,
            x='temporada',
            y='kwh_generados_dia',
            order=temp_presentes,
            hue='temporada',
            palette={'Seca': '#f59e0b', 'Lluvias': '#0284c7'},
            legend=False,
            width=0.44,
            medianprops=dict(color='#0b2240', linewidth=2.5),
            whiskerprops=dict(color='#334155', linewidth=1.5),
            capprops=dict(color='#334155', linewidth=1.5),
            ax=ax2
        )
        for idx_t, t_nom in enumerate(temp_presentes):
            med_t = df_filtrado[df_filtrado['temporada'] == t_nom]['kwh_generados_dia'].median()
            ax2.text(idx_t, med_t + 0.55, f"Med: {med_t:.1f}", ha='center', color='#0b2240', fontsize=8.6, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.22', facecolor='#ffffff', edgecolor='#94a3b8', alpha=0.95))
        estilizar_grafica(fig2, ax2, "Contraste Estacional: Temporada Seca vs. Lluvias", "Temporada", "kWh por día", "#0b2240")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)
        render_html("""
        <div class="chart-note">
            <b>📖 Cómo leer esta gráfica:</b> La caja dorada (<b>Seca</b>) está claramente más arriba que la azul (<b>Lluvias</b>),
            confirmando el impacto directo de contar con mayor radiación solar diaria en época de estiaje.
        </div>
        """)

    st.divider()

    render_sub_section(
        "2.3",
        "Bitácora Puntual de Registros Defectuosos Detectados",
        "Listado exacto de las viviendas con fallos que pasarán al tratamiento de la Unidad 3."
    )
    mask_anom = (
        df_crudo['kwh_generados_dia'].isna() |
        df_crudo['horas_sol_dia'].isna() |
        (df_crudo['kwh_generados_dia'] < tukey_info['lim_inf']) |
        (df_crudo['kwh_generados_dia'] > tukey_info['lim_sup'])
    )
    df_anomalias = df_crudo.loc[mask_anom, ['id_vivienda', 'temporada', 'horas_sol_dia', 'kwh_generados_dia']].copy()

    def clasificar_anomalia(r):
        if pd.isna(r['kwh_generados_dia']) or pd.isna(r['horas_sol_dia']):
            return "Faltante (NaN) → Imputar Mediana"
        elif r['kwh_generados_dia'] > tukey_info['lim_sup']:
            return "Outlier Tukey (Pico Alto) → Capping"
        else:
            return "Outlier Tukey (Bajo/Negativo) → Capping"

    df_anomalias['Diagnostico'] = df_anomalias.apply(clasificar_anomalia, axis=1)
    render_table_header("🚨 Registros Aislados por Auditoría (Nulos y Outliers)", f"{len(df_anomalias)} casos detectados")
    st.dataframe(estilizar_tabla_anomalias(df_anomalias), use_container_width=True, hide_index=True)

# ==========================================================
# UNIDAD 3: PREPROCESAMIENTO, LIMPIEZA Y ESTANDARIZACIÓN
# ==========================================================
with tab_u3:
    render_unit_intro(
        "UNIDAD 3 · PREPARACIÓN, LIMPIEZA Y NORMALIZACIÓN DE DATOS",
        "Data Wrangling Sin Perder Hogares: Imputación, Capping y Z-Score",
        "Bajo el principio 'Garbage In, Garbage Out', aquí saneamos las anomalías detectadas en U2 sin eliminar ninguna de las 150 viviendas y homologamos las escalas numéricas para que los algoritmos posteriores sean precisos.",
        color_acento="#0284c7"
    )

    render_sub_section(
        "3.1",
        "Explicación de las 3 Técnicas de Limpieza y Transformación",
        "Por qué elegimos cada método en lugar de simplemente borrar filas defectuosas."
    )
    u3_c1, u3_c2, u3_c3 = st.columns(3)
    with u3_c1:
        render_guide_card(
            "TÉCNICA 1 · NULOS",
            "Imputación por Mediana",
            "Sustituye las celdas vacías (<code>NaN</code>) por la mediana estadística de cada columna en lugar de borrar la fila completa.",
            "Evita perder tamaño de muestra y, al usar la mediana en vez de la media, el relleno no se contamina con los picos extremos.",
            f"Los {tukey_info['nulos_kwh'] + tukey_info['nulos_sol']} nulos se rellenaron con <b>{tukey_info['mediana_kwh']} kWh</b> y <b>{tukey_info['mediana_sol']} hrs</b>. Vacíos finales: <b>0</b>.",
            color="#16a34a",
            estado="✅ 0 Vacíos",
            estado_ok=True,
            formula=f"NaN → {tukey_info['mediana_kwh']} kWh | {tukey_info['mediana_sol']} hrs"
        )
    with u3_c2:
        render_guide_card(
            "TÉCNICA 2 · OUTLIERS",
            "Capping (Winsorización Tukey)",
            "Recorta los valores que rebasan las fronteras de Tukey y los ajusta exactamente al límite permitido (piso o techo).",
            "Neutraliza los errores de sensor sin eliminar la vivienda ni destruir sus demás columnas válidas (temporada, horas de sol).",
            f"Los {tukey_info['n_outliers']} valores extremos ({tukey_info['valores_outliers_txt']}) se contuvieron dentro de <b>[{tukey_info['lim_inf']}, {tukey_info['lim_sup']}] kWh</b>, conservando las <b>150 viviendas</b>.",
            color="#ea580c",
            estado="✅ 150/150 Casas",
            estado_ok=True,
            formula="clip(Q1 - 1.5·IQR , Q3 + 1.5·IQR)"
        )
    with u3_c3:
        render_guide_card(
            "TÉCNICA 3 · ESCALADO",
            "Estandarización Z-Score",
            "Transforma cada variable para centrarla en <b>media 0</b> y <b>desviación estándar 1</b>. Un Z = +1 significa 1 desviación sobre el promedio.",
            "Indispensable antes de K-Means (U5): impide que los kWh o los pesos dominen el cálculo de distancias sobre las horas de sol.",
            "Horas de sol, kWh y ahorro quedan en la misma escala adimensional (<b>μ = 0.00, σ = 1.00</b>) lista para clustering.",
            color="#0284c7",
            estado="✅ μ=0 · σ=1",
            estado_ok=True,
            formula="Z = (X - μ) / σ"
        )

    st.divider()

    render_sub_section(
        "3.2",
        "Validación Antes vs. Después y Distribución Limpia",
        "Comprobación numérica y visual de que el sesgo fue eliminado tras la limpieza."
    )
    comp_df = pd.DataFrame({
        'Métrica': [
            'Datos Faltantes (NaN)',
            'Media (kWh/día)',
            'Mediana (kWh/día)',
            'Desviación Estándar',
            'Mínimo (kWh)',
            'Máximo (kWh)'
        ],
        'Antes (Crudo)': [
            int(df_crudo['kwh_generados_dia'].isna().sum()),
            round(df_crudo['kwh_generados_dia'].mean(), 2),
            round(df_crudo['kwh_generados_dia'].median(), 2),
            round(df_crudo['kwh_generados_dia'].std(), 2),
            round(df_crudo['kwh_generados_dia'].min(), 2),
            round(df_crudo['kwh_generados_dia'].max(), 2)
        ],
        'Después (Limpio)': [
            int(df_limpio['kwh_generados_dia'].isna().sum()),
            round(df_limpio['kwh_generados_dia'].mean(), 2),
            round(df_limpio['kwh_generados_dia'].median(), 2),
            round(df_limpio['kwh_generados_dia'].std(), 2),
            round(df_limpio['kwh_generados_dia'].min(), 2),
            round(df_limpio['kwh_generados_dia'].max(), 2)
        ]
    })

    styled_comp = (
        comp_df.style
        .format({'Antes (Crudo)': '{:.2f}', 'Después (Limpio)': '{:.2f}'})
        .set_properties(subset=['Métrica'], **{'background-color': '#eff6ff', 'color': '#0b2240', 'font-weight': '800'})
        .set_properties(subset=['Antes (Crudo)'], **{'background-color': '#fee2e2', 'color': '#991b1b', 'font-weight': '800'})
        .set_properties(subset=['Después (Limpio)'], **{'background-color': '#dcfce7', 'color': '#14532d', 'font-weight': '800'})
    )

    c_tab, c_hist = st.columns([1.05, 1.4])
    with c_tab:
        render_table_header("📋 Impacto Cuantitativo de la Limpieza", "Crudo vs. Limpio")
        st.dataframe(styled_comp, use_container_width=True, hide_index=True, height=270)
        render_html("""
        <div class="chart-note">
            <b>📌 Qué destacar aquí:</b> La desviación estándar cae drásticamente, el mínimo negativo desaparece y la
            <b>Media</b> prácticamente empata con la <b>Mediana</b>, demostrando estabilidad estadística.
        </div>
        """)

    with c_hist:
        fig_h, ax_h = plt.subplots(figsize=(7, 3.9))
        sns.histplot(df_filtrado['kwh_generados_dia'], bins=16, kde=True, color='#f59e0b', edgecolor='#ffffff', alpha=0.92, ax=ax_h)
        cmap_solar = plt.cm.YlOrRd
        barras = [p for p in ax_h.patches]
        for idx, barra in enumerate(barras):
            frac = 0.25 + 0.50 * (idx / max(len(barras) - 1, 1))
            barra.set_facecolor(cmap_solar(frac))
        if ax_h.lines:
            ax_h.lines[0].set_color('#0b2240')
            ax_h.lines[0].set_linewidth(2.7)
        m_f = df_filtrado['kwh_generados_dia'].mean()
        med_f = df_filtrado['kwh_generados_dia'].median()
        ax_h.axvline(m_f, color='#dc2626', linestyle='--', linewidth=2.3, label=f'Media ({m_f:.1f})')
        ax_h.axvline(med_f, color='#16a34a', linestyle='-', linewidth=2.3, label=f'Mediana ({med_f:.1f})')
        estilizar_grafica(fig_h, ax_h, "Histograma y Curva KDE de Generación Limpia", "kWh por día", "Frecuencia", "#0b2240")
        ax_h.legend(facecolor='#ffffff', edgecolor='#cbd5e1', labelcolor='#0f172a')
        plt.tight_layout()
        st.pyplot(fig_h)
        plt.close(fig_h)
        render_html("""
        <div class="chart-note">
            <b>📖 Cómo leer esta gráfica:</b> Cada barra cuenta cuántas casas generan en ese rango; la línea azul marino (<b>KDE</b>)
            dibuja una campana simétrica y las líneas de Media y Mediana coinciden casi en el mismo punto.
        </div>
        """)

    st.divider()

    render_sub_section(
        "3.3",
        "Comprobación Matemática del Escalado Z-Score",
        "Contraste de unidades originales (horas, kWh, pesos) frente a su transformación estandarizada."
    )
    z_full_df = pd.DataFrame({
        'Variable': ['Horas de Sol / día', 'Generación (kWh/día)', 'Ahorro Mensual (MXN)'],
        'Media Original': [
            round(df_limpio['horas_sol_dia'].mean(), 2),
            round(df_limpio['kwh_generados_dia'].mean(), 2),
            round(df_limpio['ahorro_mensual_mxn'].mean(), 2)
        ],
        'Desv. Original': [
            round(df_limpio['horas_sol_dia'].std(ddof=0), 2),
            round(df_limpio['kwh_generados_dia'].std(ddof=0), 2),
            round(df_limpio['ahorro_mensual_mxn'].std(ddof=0), 2)
        ],
        'Media Z-Score': [
            cero_limpio(df_limpio['horas_sol_z'].mean()),
            cero_limpio(df_limpio['kwh_z'].mean()),
            cero_limpio(df_limpio['ahorro_z'].mean())
        ],
        'Desv. Z-Score': [
            round(df_limpio['horas_sol_z'].std(ddof=0), 2),
            round(df_limpio['kwh_z'].std(ddof=0), 2),
            round(df_limpio['ahorro_z'].std(ddof=0), 2)
        ]
    })
    styled_z_u3 = (
        z_full_df.style
        .format({'Media Original': '{:,.2f}', 'Desv. Original': '{:,.2f}', 'Media Z-Score': '{:.2f}', 'Desv. Z-Score': '{:.2f}'})
        .set_properties(subset=['Variable'], **{'background-color': '#fef3c7', 'color': '#92400e', 'font-weight': '800'})
        .set_properties(subset=['Media Original', 'Desv. Original'], **{'background-color': '#e0f2fe', 'color': '#075985', 'font-weight': '700'})
        .set_properties(subset=['Media Z-Score', 'Desv. Z-Score'], **{'background-color': '#dcfce7', 'color': '#14532d', 'font-weight': '800'})
    )
    render_table_header("⚖️ Escalas Originales vs. Variables Estandarizadas (StandardScaler)", "Homologación Métrica")
    st.dataframe(styled_z_u3, use_container_width=True, hide_index=True)

# ==========================================================
# UNIDAD 4: ESTADÍSTICA INFERENCIAL (PRUEBA T Y REGRESIÓN OLS)
# ==========================================================
with tab_u4:
    render_unit_intro(
        "UNIDAD 4 · ESTADÍSTICA INFERENCIAL Y MODELADO PREDICTIVO",
        "Pruebas de Supuestos, Prueba t de Student y Regresión Lineal Simple (OLS)",
        "Pasamos de describir el pasado a demostrar hipótesis científicas y predecir el futuro. Aquí se explica paso a paso para qué sirve cada prueba (Shapiro-Wilk, Levene, Prueba t, IC 95%, Pearson y R²) y cómo leer sus resultados.",
        color_acento="#0284c7"
    )

    g_si = df_limpio[df_limpio['mantenimiento_reciente'] == 'Si']['kwh_generados_dia']
    g_no = df_limpio[df_limpio['mantenimiento_reciente'] == 'No']['kwh_generados_dia']
    stat_sw_si, p_norm_si = stats.shapiro(g_si)
    stat_sw_no, p_norm_no = stats.shapiro(g_no)
    stat_lev, p_levene = stats.levene(g_si, g_no)

    usa_student_clasica = p_levene > 0.05
    t_stat, p_val = stats.ttest_ind(g_si, g_no, equal_var=usa_student_clasica)
    dif = g_si.mean() - g_no.mean()
    se = np.sqrt(g_si.var(ddof=1)/len(g_si) + g_no.var(ddof=1)/len(g_no))
    ic_inf, ic_sup = stats.t.interval(0.95, df=len(g_si)+len(g_no)-2, loc=dif, scale=se)

    y_pred_ols = reg_global.intercept + reg_global.slope * df_limpio['horas_sol_dia']
    residuos_ols = df_limpio['kwh_generados_dia'] - y_pred_ols
    stat_res_sw, p_res_shapiro = stats.shapiro(residuos_ols)

    i1, i2, i3, i4 = st.columns(4)
    with i1:
        render_kpi("Ganancia Mantenimiento", f"+{dif:.2f} kWh", f"IC 95%: [{ic_inf:.2f}, {ic_sup:.2f}]", "🛠️", "kpi-emerald")
    with i2:
        sig_txt = f"✅ t = {t_stat:.2f} · p < 0.05" if p_val < 0.05 else f"⚠️ t = {t_stat:.2f} · p ≥ 0.05"
        render_kpi("Valor p (Prueba t)", formatear_p(p_val), sig_txt, "🔬", "kpi-sky")
    with i3:
        render_kpi("Pearson (r)", f"{reg_global.rvalue:.3f}", "📈 Correlación positiva fuerte", "⚡", "kpi-amber")
    with i4:
        render_kpi("Explicación (R²)", f"{reg_global.rvalue**2 * 100:.1f}%", f"+{reg_global.slope:.2f} kWh por hora solar", "🎯", "kpi-sky")

    render_sub_section(
        "4.1",
        "Paso Previo Obligatorio: Validación de Supuestos (Shapiro-Wilk y Levene)",
        "Antes de confiar en una Prueba t, debemos verificar que los datos cumplan dos requisitos matemáticos. En estas dos pruebas buscamos p > 0.05."
    )
    sup1, sup2 = st.columns(2)
    norm_ok = (p_norm_si > 0.05) and (p_norm_no > 0.05)
    lev_ok = p_levene > 0.05

    with sup1:
        render_guide_card(
            "SUPUESTO 1 · NORMALIDAD",
            "Prueba de Shapiro-Wilk",
            "Evalúa si los datos de cada grupo ('Con mantenimiento' y 'Sin mantenimiento') siguen una <b>distribución normal</b> (forma de campana de Gauss).",
            "La Prueba t es una prueba paramétrica: necesita que los datos no estén severamente sesgados para que su valor p sea matemáticamente válido.",
            f"Obtuvimos <b>p = {p_norm_si:.3f}</b> (Sí) y <b>p = {p_norm_no:.3f}</b> (No). Como buscamos <b>p &gt; 0.05</b> para NO rechazar la normalidad, "
            + ("ambos grupos son normales y aprueban el supuesto." if norm_ok else "algún grupo muestra ligera desviación, pero por Teorema del Límite Central (n=150) la prueba sigue siendo robusta."),
            color="#16a34a" if norm_ok else "#ea580c",
            estado=f"{'✅ Cumple' if norm_ok else '⚠️ Revisar'} (p > 0.05)",
            estado_ok=norm_ok,
            formula=f"Shapiro-Wilk → Sí: p = {p_norm_si:.3f}  |  No: p = {p_norm_no:.3f}"
        )

    with sup2:
        render_guide_card(
            "SUPUESTO 2 · HOMOCEDASTICIDAD",
            "Prueba de Levene (Igualdad de Varianzas)",
            "Compara si la dispersión (varianza) del grupo con mantenimiento es estadísticamente igual a la del grupo sin mantenimiento.",
            "Define qué versión exacta de la fórmula usar: si <b>p &gt; 0.05</b> se aplica la <b>t de Student clásica</b>; si p ≤ 0.05 se activa automáticamente la corrección de <b>Welch</b>.",
            f"Obtuvimos <b>p = {p_levene:.3f}</b> (F = {stat_lev:.3f}). "
            + ("Al superar ampliamente 0.05, las varianzas son homogéneas y usamos la Prueba t clásica." if lev_ok else "Al ser menor o igual a 0.05, nuestro código aplica automáticamente la Prueba t de Welch."),
            color="#0284c7",
            estado=f"{'✅ Varianzas Iguales' if lev_ok else '⚙️ Corrección Welch'}",
            estado_ok=lev_ok,
            formula=f"Levene → p = {p_levene:.3f}  →  equal_var = {usa_student_clasica}"
        )

    st.divider()

    render_sub_section(
        "4.2",
        "Prueba de Hipótesis: Prueba t de Student e Intervalo de Confianza (IC 95%)",
        "Comprobación científica de si limpiar los paneles genera más energía o si la diferencia fue simple casualidad."
    )
    t_col_left, t_col_right = st.columns([1.05, 1.2])
    with t_col_left:
        p_ok = p_val < 0.05
        render_guide_card(
            "CONTRASTE DE HIPÓTESIS",
            "Estadístico t y Valor p ('Detector de Azar')",
            "<b>H₀ (Hipótesis Nula):</b> Limpiar no sirve (μ_Sí = μ_No). <b>H₁ (Alternativa):</b> Sí hay diferencia real. El <b>estadístico t</b> mide cuántas veces la diferencia supera al ruido muestral, y el <b>valor p</b> es la probabilidad de ver ese resultado por pura suerte.",
            "A diferencia de Shapiro/Levene, aquí <b>buscamos p &lt; 0.05</b> para descartar la casualidad y demostrar que invertir en mantenimiento es rentable.",
            f"Con <b>t = {t_stat:.2f}</b> y <b>p = {formatear_p(p_val)}</b> (prácticamente 0% de azar), rechazamos H₀ y comprobamos una mejora real de <b>+{dif:.2f} kWh/día</b>.",
            color="#16a34a",
            estado="✅ Significativo (p < 0.05)" if p_ok else "⚠️ No Significativo",
            estado_ok=p_ok,
            formula=f"t = {t_stat:.2f}  |  p = {formatear_p(p_val)}"
        )
        render_guide_card(
            "ESTIMACIÓN POR INTERVALO",
            "Intervalo de Confianza al 95 % (IC 95%)",
            "Rango numérico donde, con 95 % de confianza estadística, se encuentra la verdadera ganancia promedio si aplicáramos mantenimiento a toda la población de viviendas.",
            "Da certeza financiera al negocio: si el intervalo completo está por encima de cero, garantiza retorno positivo incluso en el escenario conservador.",
            f"Los paneles limpios generan entre <b>+{ic_inf:.2f} y +{ic_sup:.2f} kWh/día extra</b>. Como no incluye el 0, el beneficio económico está respaldado.",
            color="#f59e0b",
            formula=f"IC 95% = [+{ic_inf:.2f} , +{ic_sup:.2f}] kWh/día"
        )

    with t_col_right:
        fig3, ax3 = plt.subplots(figsize=(6.4, 5.2))
        orden_m = ['No', 'Si']
        sns.boxplot(
            data=df_limpio,
            x='mantenimiento_reciente',
            y='kwh_generados_dia',
            order=orden_m,
            hue='mantenimiento_reciente',
            palette={'Si': '#16a34a', 'No': '#dc2626'},
            legend=False,
            width=0.44,
            medianprops=dict(color='#fef08a', linewidth=2.6),
            whiskerprops=dict(color='#334155', linewidth=1.5),
            capprops=dict(color='#334155', linewidth=1.5),
            ax=ax3
        )
        for idx_m, m_val in enumerate(orden_m):
            med_m = df_limpio[df_limpio['mantenimiento_reciente'] == m_val]['kwh_generados_dia'].median()
            ax3.text(idx_m, med_m + 0.55, f"Med: {med_m:.1f}", ha='center', color='#0b2240', fontsize=8.8, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.22', facecolor='#ffffff', edgecolor='#94a3b8', alpha=0.96))
        estilizar_grafica(fig3, ax3, "Prueba t: Paneles Sin Mantenimiento vs. Con Mantenimiento", "¿Mantenimiento reciente?", "kWh por día", "#0b2240")
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)
        render_html(f"""
        <div class="chart-note">
            <b>📖 Cómo leer esta gráfica:</b> La caja verde (<b>Sí</b>) está visiblemente elevada respecto a la roja (<b>No</b>).
            La separación entre sus medianas confirma visualmente el resultado de la Prueba t (<b>+{dif:.2f} kWh/día</b>).
        </div>
        """)

    st.divider()

    render_sub_section(
        "4.3",
        "Correlación de Pearson (r), Determinación (R²) y Regresión Lineal (OLS)",
        "Cómo cuantificamos el aporte de cada hora de sol para alimentar el simulador comercial."
    )
    r_col_left, r_col_right = st.columns([1.05, 1.2])
    with r_col_left:
        render_guide_card(
            "RELACIÓN LINEAL",
            "Pearson (r) y Coeficiente R²",
            "<b>Pearson (r)</b> va de -1 a +1 y mide la fuerza y dirección de la relación lineal. <b>R²</b> (r al cuadrado en %) indica qué parte de la energía depende directamente del sol.",
            "Permite saber si las horas de sol son un buen predictor antes de construir cotizaciones comerciales.",
            f"Con <b>r = {reg_global.rvalue:.3f}</b> existe una correlación positiva fuerte. El <b>R² = {reg_global.rvalue**2 * 100:.1f}%</b> indica qué proporción de la variación diaria se explica solo por el sol (el resto por mantenimiento y ruido).",
            color="#f59e0b",
            formula=f"r = {reg_global.rvalue:.3f}  |  R² = {reg_global.rvalue**2 * 100:.1f}%"
        )
        res_ok = p_res_shapiro > 0.05
        render_guide_card(
            "MODELO PREDICTIVO Y RESIDUOS",
            "Ecuación OLS y Diagnóstico de Errores",
            "La recta de <b>Mínimos Cuadrados (OLS)</b> estima la generación con un punto base (intercepto) más una pendiente por cada hora solar. Los <b>residuos</b> son los errores (real menos predicho).",
            "Validar normalidad en los residuos con <b>Shapiro-Wilk (p &gt; 0.05)</b> asegura que el modelo solo tiene ruido aleatorio y no un sesgo sistemático.",
            f"Cada hora de sol aporta <b>+{reg_global.slope:.2f} kWh/día</b>. Para tu simulación (<b>{horas_sim:.2f} h</b>) predice <b>{kwh_est:.2f} kWh</b>. Shapiro en residuos: <b>p = {p_res_shapiro:.3f}</b>.",
            color="#0284c7",
            estado="✅ Residuos Normales" if res_ok else "⚠️ Revisar Residuos",
            estado_ok=res_ok,
            formula=f"kWh = {reg_global.intercept:.2f} + {reg_global.slope:.2f} × Horas_Sol"
        )

    with r_col_right:
        fig4, ax4 = plt.subplots(figsize=(6.4, 5.2))
        ax4.scatter(
            df_filtrado['horas_sol_dia'],
            df_filtrado['kwh_generados_dia'],
            color='#0284c7',
            s=58,
            alpha=0.78,
            edgecolor='#ffffff',
            linewidth=0.7,
            label='Viviendas monitoreadas'
        )
        x_line = np.linspace(df_limpio['horas_sol_dia'].min(), df_limpio['horas_sol_dia'].max(), 100)
        y_line = reg_global.intercept + reg_global.slope * x_line
        ax4.plot(x_line, y_line, color='#fbbf24', linewidth=7, alpha=0.35)
        ax4.plot(x_line, y_line, color='#ea580c', linewidth=2.6, label='Recta OLS (U4)')
        ax4.scatter([horas_sim], [kwh_est], color='#fde047', alpha=0.55, s=640, zorder=5)
        ax4.scatter([horas_sim], [kwh_est], color='#f59e0b', edgecolor='#0b2240', linewidth=1.6, s=280, marker='*', zorder=6,
                    label=f'⭐ Simulación ({horas_sim:.2f}h → {kwh_est:.1f} kWh)')
        estilizar_grafica(fig4, ax4, "Regresión Lineal Simple + Proyección en Vivo", "Horas de sol al día", "kWh por día", "#0b2240")
        ax4.legend(facecolor='#ffffff', edgecolor='#cbd5e1', labelcolor='#0f172a', loc='upper left')
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)
        render_html("""
        <div class="chart-note">
            <b>⚠️ Rigor estadístico (Correlación ≠ Causalidad):</b> La recta naranja proyecta la estrella <b>⭐</b> en vivo, pero
            recordamos que factores no medidos aquí (sombras de árboles, inclinación del techo o temperatura) también influyen en la vida real.
        </div>
        """)

# ==========================================================
# UNIDAD 5: SEGMENTACIÓN K-MEANS (RUTA COMPLETA PASOS 1 A 6)
# ==========================================================
with tab_u5:
    render_unit_intro(
        f"UNIDAD 5 · APRENDIZAJE NO SUPERVISADO (K-MEANS · k = {mejor_k})",
        "Segmentación Inteligente de Hogares en 6 Pasos Metodológicos",
        f"En aprendizaje no supervisado los datos llegan sin etiquetas. Aquí explicamos cómo K-Means descubre grupos naturales evaluando k = 2 a 6 mediante el Coeficiente de Silueta (máximo {max(siluetas):.3f} en k = {mejor_k}) y cómo traducimos los clústeres a decisiones comerciales.",
        color_acento="#f59e0b"
    )

    render_sub_section(
        "5.1",
        "Fase A (Pasos 1 y 2) · Nube de Puntos Sin Etiquetas y Escalamiento Z-Score",
        "Por qué empezamos observando los datos crudos sin colores y por qué es obligatorio escalar antes de medir distancias."
    )
    fa_col1, fa_col2 = st.columns([1.15, 1.05])
    with fa_col1:
        fig_pre, ax_pre = plt.subplots(figsize=(6.4, 4.1))
        ax_pre.scatter(
            df_filtrado['horas_sol_dia'],
            df_filtrado['kwh_generados_dia'],
            color='#64748b',
            edgecolor='#0b2240',
            linewidth=0.65,
            s=66,
            alpha=0.80,
            label='Viviendas sin clasificar'
        )
        estilizar_grafica(fig_pre, ax_pre, "Paso 1: Exploración Inicial (Sin Etiquetas ni Clústeres)", "Horas de sol al día", "kWh por día", "#0b2240")
        ax_pre.legend(facecolor='#ffffff', edgecolor='#cbd5e1', labelcolor='#0f172a', loc='upper left')
        plt.tight_layout()
        st.pyplot(fig_pre)
        plt.close(fig_pre)
        render_html("""
        <div class="chart-note">
            <b>📖 Paso 1:</b> Así recibe el algoritmo los datos: una nube gris sin saber qué hogar rinde bien ni cuál necesita lavado urgente.
        </div>
        """)

    with fa_col2:
        render_guide_card(
            "PASO 2 · DISTANCIA EUCLIDIANA",
            "Por qué K-Means exige Z-Score (Puente U3)",
            "K-Means agrupa hogares midiendo qué tan cerca están entre sí en un plano cartesiano mediante <b>distancia Euclidiana</b>.",
            "Si una variable va de 2 a 10 (horas) y otra de 8 a 30 (kWh), la variable más grande sesgaría los grupos. <code>StandardScaler</code> las iguala.",
            "Al transformar ambas a <b>Media = 0.00</b> y <b>Desviación = 1.00</b>, las horas de sol y los kWh pesan exactamente lo mismo al formar los clústeres.",
            color="#0284c7",
            estado="✅ Escalas Homologadas",
            estado_ok=True
        )
        z_u5_df = pd.DataFrame({
            'Variable': ['Horas de Sol / día', 'Generación (kWh/día)'],
            'Media Orig.': [round(df_limpio['horas_sol_dia'].mean(), 2), round(df_limpio['kwh_generados_dia'].mean(), 2)],
            'Desv. Orig.': [round(df_limpio['horas_sol_dia'].std(ddof=0), 2), round(df_limpio['kwh_generados_dia'].std(ddof=0), 2)],
            'Media Z': [cero_limpio(df_limpio['horas_sol_z'].mean()), cero_limpio(df_limpio['kwh_z'].mean())],
            'Desv. Z': [round(df_limpio['horas_sol_z'].std(ddof=0), 2), round(df_limpio['kwh_z'].std(ddof=0), 2)]
        })
        styled_z_u5 = (
            z_u5_df.style
            .format({'Media Orig.': '{:.2f}', 'Desv. Orig.': '{:.2f}', 'Media Z': '{:.2f}', 'Desv. Z': '{:.2f}'})
            .set_properties(subset=['Variable'], **{'background-color': '#fef3c7', 'color': '#92400e', 'font-weight': '800'})
            .set_properties(subset=['Media Orig.', 'Desv. Orig.'], **{'background-color': '#e0f2fe', 'color': '#075985', 'font-weight': '700'})
            .set_properties(subset=['Media Z', 'Desv. Z'], **{'background-color': '#dcfce7', 'color': '#14532d', 'font-weight': '800'})
        )
        render_table_header("⚖️ Verificación de Variables de Entrada (X_cluster)", "Media 0 · Desv 1")
        st.dataframe(styled_z_u5, use_container_width=True, hide_index=True)

    st.divider()

    render_sub_section(
        "5.2",
        "Fase B (Pasos 3 y 4) · Coeficiente de Silueta y Coordenadas de Centroides",
        "Cómo decidimos matemáticamente cuántos grupos existen (k) y qué representa cada centroide."
    )
    fb_col1, fb_col2 = st.columns([1.15, 1.05])
    with fb_col1:
        fig5, ax5 = plt.subplots(figsize=(6.4, 4.2))
        ax5.fill_between(rango_k, siluetas, color='#0284c7', alpha=0.14)
        ax5.plot(rango_k, siluetas, marker='o', color='#0284c7', linewidth=2.6, markersize=9, markerfacecolor='#ffffff', markeredgewidth=2.4)
        ax5.axvline(mejor_k, color='#ea580c', linestyle='--', linewidth=2.2, label=f'Óptimo: k = {mejor_k} ({max(siluetas):.3f})')
        ax5.scatter([mejor_k], [max(siluetas)], color='#f59e0b', edgecolor='#0b2240', s=175, zorder=6)
        for k_val, s_val in zip(rango_k, siluetas):
            ax5.annotate(f"{s_val:.3f}", (k_val, s_val), textcoords="offset points", xytext=(0, 10),
                         ha='center', color='#0b2240', fontsize=8.5, fontweight='bold')
        ax5.set_ylim(min(siluetas) - 0.06, max(siluetas) + 0.08)
        estilizar_grafica(fig5, ax5, "Paso 3: Evaluación de k (Coeficiente de Silueta)", "Número de clústeres (k)", "Coeficiente de Silueta", "#0b2240")
        ax5.legend(facecolor='#ffffff', edgecolor='#cbd5e1', labelcolor='#0f172a')
        plt.tight_layout()
        st.pyplot(fig5)
        plt.close(fig5)
        render_html(f"""
        <div class="chart-note">
            <b>📖 Escala de Silueta (-1 a +1):</b> Cercano a <b>+1</b> = hogar muy bien agrupado y lejos del vecino; cercano a <b>0</b> = en la frontera;
            negativo = mal asignado. El pico más alto está en <b>k = {mejor_k} ({max(siluetas):.3f})</b>.
        </div>
        """)

    with fb_col2:
        render_guide_card(
            "PASOS 3 Y 4 · SILUETA Y CENTROIDES",
            "Qué es un Centroide (✖) y Cómo se Entrena K-Means",
            "Un <b>centroide</b> es el punto central geométrico de cada clúster: representa al 'hogar promedio típico' de ese segmento.",
            "Permite clasificar cualquier vivienda nueva (como la de tu simulador lateral) asignándola al centroide más cercano.",
            f"Con <b>k = {mejor_k}</b> entrenamos el modelo definitivo y convertimos las coordenadas Z-Score de vuelta a <b>horas de sol y kWh reales</b> para interpretarlas.",
            color="#f59e0b",
            estado=f"🎯 Óptimo: k = {mejor_k}",
            estado_ok=True
        )
        render_table_header("📍 Coordenadas de Centroides (Z-Score → Reales)", f"k = {mejor_k}")
        df_cent_vista = df_centroides[['Cluster_ID', 'Segmento', 'Centroide_Horas_Z', 'Centroide_kWh_Z', 'Centroide_Horas_Sol', 'Centroide_kWh_Dia']]
        st.dataframe(
            estilizar_tabla_segmento(df_cent_vista, col_seg='Segmento'),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Cluster_ID": st.column_config.NumberColumn("ID", format="C%d"),
                "Segmento": st.column_config.TextColumn("Perfil"),
                "Centroide_Horas_Z": st.column_config.NumberColumn("Sol (Z)", format="%.2f"),
                "Centroide_kWh_Z": st.column_config.NumberColumn("kWh (Z)", format="%.2f"),
                "Centroide_Horas_Sol": st.column_config.NumberColumn("Sol Real", format="%.2f hrs"),
                "Centroide_kWh_Dia": st.column_config.NumberColumn("kWh Real", format="%.2f kWh")
            }
        )

    st.divider()

    render_sub_section(
        "5.3",
        "Fase C (Pasos 5 y 6) · Mapa Final con Centroides y Perfilamiento de Negocio",
        "Traducción de etiquetas numéricas (C0, C1) a perfiles comprensibles para tomar decisiones operativas."
    )

    paleta_dict = {}
    colores_extra = ['#0284c7', '#ea580c', '#eab308']
    idx_extra = 0
    for nombre in nombres_seg:
        if "Alto" in nombre:
            paleta_dict[nombre] = '#16a34a'
        elif "Bajo" in nombre:
            paleta_dict[nombre] = '#dc2626'
        elif "Moderado" in nombre:
            paleta_dict[nombre] = '#f59e0b'
        else:
            paleta_dict[nombre] = colores_extra[idx_extra % len(colores_extra)]
            idx_extra += 1

    resumen = df_limpio.groupby(['cluster', 'segmento']).agg(
        Viviendas=('id_vivienda', 'count'),
        Horas_Sol_Prom=('horas_sol_dia', 'mean'),
        kWh_Prom=('kwh_generados_dia', 'mean'),
        Ahorro_Mensual_MXN=('ahorro_mensual_mxn', 'mean')
    ).round(2).sort_values('kWh_Prom').reset_index()

    fc_col1, fc_col2 = st.columns([1.22, 1])
    with fc_col1:
        fig6, ax6 = plt.subplots(figsize=(6.6, 4.5))
        sns.scatterplot(
            data=df_filtrado,
            x='horas_sol_dia',
            y='kwh_generados_dia',
            hue='segmento',
            palette=paleta_dict,
            s=86,
            alpha=0.85,
            edgecolor='#ffffff',
            linewidth=0.8,
            ax=ax6
        )
        ax6.scatter(df_centroides['Centroide_Horas_Sol'], df_centroides['Centroide_kWh_Dia'], color='#bae6fd', alpha=0.65, s=620, zorder=5)
        ax6.scatter(df_centroides['Centroide_Horas_Sol'], df_centroides['Centroide_kWh_Dia'], color='#0b2240', edgecolor='#ffffff',
                    linewidth=1.8, s=220, marker='X', zorder=6, label='✖ Centroides K-Means')
        for _, c_row in df_centroides.iterrows():
            ax6.annotate(
                f"C{int(c_row['Cluster_ID'])}",
                (c_row['Centroide_Horas_Sol'], c_row['Centroide_kWh_Dia']),
                textcoords="offset points", xytext=(9, 8), color='#0b2240', fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.22', facecolor='#ffffff', edgecolor='#0284c7', alpha=0.96), zorder=8
            )
        ax6.scatter([horas_sim], [kwh_est], color='#fde047', alpha=0.55, s=620, zorder=6)
        ax6.scatter([horas_sim], [kwh_est], color='#f59e0b', edgecolor='#0b2240', linewidth=1.6, s=290, marker='*', zorder=7, label='⭐ Tu Simulación')

        estilizar_grafica(fig6, ax6, f"Paso 6: Mapa de Segmentos y Centroides (k={mejor_k})", "Horas de sol al día", "kWh por día", "#0b2240")
        ax6.legend(title="Perfil y Referencias", facecolor='#ffffff', edgecolor='#cbd5e1', labelcolor='#0f172a', title_fontsize=8.5, fontsize=7.8, loc='upper left')
        plt.tight_layout()
        st.pyplot(fig6)
        plt.close(fig6)
        render_html("""
        <div class="chart-note">
            <b>📖 Cómo leer esta gráfica:</b> Cada color agrupa viviendas de rendimiento parecido; las <b>cruces azul marino (✖)</b>
            marcan el centro exacto de cada grupo y la <b>estrella dorada (⭐)</b> clasifica tu vivienda simulada en tiempo real.
        </div>
        """)

    with fc_col2:
        for _, row in resumen.iterrows():
            if "Alto" in row['segmento']:
                bord, col_txt, accion = "#16a34a", "#15803d", "🌟 Decisión: Retención, programa de referidos y venta de baterías."
                desc_neg = "Hogares con excelente aprovechamiento solar y alto ahorro mensual; no requieren visita técnica urgente."
            elif "Moderado" in row['segmento']:
                bord, col_txt, accion = "#f59e0b", "#b45309", "🛠️ Decisión: Agendar póliza de limpieza semestral preventiva."
                desc_neg = "Hogares en rango intermedio con margen de mejora mediante limpieza programada."
            else:
                bord, col_txt, accion = "#dc2626", "#b91c1c", "🚨 Decisión: Prioridad urgente de cuadrilla (lavado, poda e inversor)."
                desc_neg = "Hogares con generación rezagada por suciedad, menor radiación o posible fallo técnico."
            render_html(f"""
            <div class="seg-card" style="border-left: 6px solid {bord};">
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.75rem; font-weight:800; color:{col_txt}; text-transform:uppercase;">
                    Clúster C{int(row['cluster'])} · {row['segmento']}
                </div>
                <div style="font-family:'Outfit',sans-serif; font-size:1.54rem; font-weight:900; color:#0b2240; margin:5px 0;">
                    {int(row['Viviendas'])} viviendas · {row['kWh_Prom']:.2f} kWh/día
                </div>
                <div style="font-size:0.85rem; color:#334155; margin-bottom:8px; line-height:1.5;">{desc_neg}</div>
                <div style="font-size:0.83rem; color:#0b2240; background:#f8fafc; padding:8px 10px; border-radius:10px; border:1px solid #e2e8f0;">
                    ✖ Centroide: <b>{row['Horas_Sol_Prom']:.2f} hrs</b> / <b>{row['kWh_Prom']:.2f} kWh</b> &nbsp;|&nbsp; 💰 <b>${row['Ahorro_Mensual_MXN']:,.2f} MXN/mes</b>
                </div>
                <div style="font-size:0.83rem; color:{col_txt}; font-weight:700; margin-top:8px;">{accion}</div>
            </div>
            """)

    render_table_header("📋 Paso 5: Tabla Consolidada de Perfilamiento (Promedios Reales sin Escalar)", f"{len(resumen)} Perfiles")
    st.dataframe(
        estilizar_tabla_segmento(resumen, col_seg='segmento'),
        use_container_width=True,
        hide_index=True,
        column_config={
            "cluster": st.column_config.NumberColumn("Clúster ID", format="C%d"),
            "segmento": st.column_config.TextColumn("Perfil de Negocio"),
            "Viviendas": st.column_config.NumberColumn("Viviendas", format="%d casas"),
            "Horas_Sol_Prom": st.column_config.NumberColumn("Centroide Sol", format="%.2f hrs"),
            "kWh_Prom": st.column_config.NumberColumn("Centroide Generación", format="%.2f kWh"),
            "Ahorro_Mensual_MXN": st.column_config.NumberColumn("Ahorro Mensual Prom.", format="$%,.2f MXN")
        }
    )

# ==========================================================
# UNIDAD 6: COMUNICACIÓN DE RESULTADOS, PLAN DE ACCIÓN Y DATOS
# ==========================================================
with tab_u6:
    render_unit_intro(
        "UNIDAD 6 · COMUNICACIÓN DE RESULTADOS Y DESPLIEGUE EN PRODUCCIÓN",
        "Storytelling Ejecutivo, Arquitectura Web y Base de Telemetría Descargable",
        "Un análisis solo genera valor cuando se traduce en decisiones concretas y queda accesible para el negocio. Esta unidad integra el despliegue gratuito en la nube, las 3 acciones prioritarias y la auditoría completa de los 150 registros.",
        color_acento="#16a34a"
    )

    render_sub_section(
        "6.1",
        "Arquitectura del Producto en Producción (Sin Costo de Licencia)",
        "Qué función cumple cada herramienta para llevar el análisis desde un cuaderno local hasta internet 24/7."
    )
    ar1, ar2, ar3 = st.columns(3)
    with ar1:
        render_guide_card(
            "01 · GOOGLE COLAB",
            "Laboratorio de Modelado",
            "Entorno interactivo en la nube para escribir y probar código en Python (Pandas, SciPy, Scikit-Learn).",
            "Permite diseñar el dataset, verificar supuestos estadísticos y validar K-Means de forma reproducible.",
            "Aquí se probaron las 6 unidades con semilla fija antes de pasar a la interfaz web.",
            color="#f59e0b"
        )
    with ar2:
        render_guide_card(
            "02 · GITHUB",
            "Control de Versiones (CI/CD)",
            "Repositorio público que almacena <code>app.py</code> y las librerías exactas en <code>requirements.txt</code>.",
            "Guarda el historial de cambios y dispara actualizaciones automáticas en la web con cada <i>commit</i>.",
            "Garantiza trazabilidad del código fuente y facilita auditoría técnica por parte del docente.",
            color="#0284c7"
        )
    with ar3:
        render_guide_card(
            "03 · STREAMLIT CLOUD",
            "Dashboard Interactivo 24/7",
            "Servidor web gratuito que ejecuta la aplicación en tiempo real y la hace accesible incluso por código QR.",
            "Con <code>@st.cache_data</code> memoriza los cálculos pesados para que filtros y simulador respondan en milisegundos.",
            "Permite explorar las 3 semillas, simular prospectos y descargar los datos limpios en CSV.",
            color="#16a34a"
        )

    st.divider()

    render_sub_section(
        "6.2",
        "Plan de Acción Estratégico (3 Decisiones Conectadas a la Evidencia)",
        "Cómo se transforma cada hallazgo matemático (U2–U5) en una acción inmediata para la empresa."
    )
    r1, r2, r3 = st.columns(3)
    with r1:
        render_html("""
        <div class="rec-card" style="border-top: 4px solid #dc2626;">
            <span class="rec-badge" style="background:#fee2e2; color:#b91c1c; border:1px solid #fca5a5;">01 · BASADO EN K-MEANS (U5)</span>
            <h4 style="color: #991b1b;">🚨 Enfocar Cuadrillas en Bajo Rendimiento</h4>
            <p>Enviar técnicos de <b>lavado, poda de sombras y revisión de inversores</b> únicamente al segmento de bajo rendimiento, reduciendo costos de traslado y horas hombre en casas que ya operan bien.</p>
        </div>
        """)
    with r2:
        render_html("""
        <div class="rec-card" style="border-top: 4px solid #f59e0b;">
            <span class="rec-badge" style="background:#fef3c7; color:#b45309; border:1px solid #fcd34d;">02 · BASADO EN PRUEBA t (U4)</span>
            <h4 style="color: #92400e;">🛠️ Campaña Pre-Temporada Seca</h4>
            <p>Usar la ganancia comprobada (<b>p &lt; 0.05</b> e IC 95 % positivo) como argumento comercial para vender pólizas de limpieza justo antes de la <b>temporada Seca</b> y proteger más de $3.5M MXN anuales.</p>
        </div>
        """)
    with r3:
        render_html("""
        <div class="rec-card" style="border-top: 4px solid #16a34a;">
            <span class="rec-badge" style="background:#dcfce7; color:#15803d; border:1px solid #86efac;">03 · BASADO EN TUKEY Y U5</span>
            <h4 style="color: #14532d;">🔋 Retención y Alertas Automáticas</h4>
            <p>Ofrecer <b>referidos y baterías de respaldo</b> al segmento de Alto Rendimiento, mientras la regla de <b>Tukey (IQR)</b> vigila los sensores 24/7 para detectar inversores averiados antes del reclamo.</p>
        </div>
        """)

    st.divider()

    render_sub_section(
        "6.3",
        f"Base de Datos Completa ({len(df_filtrado)} viviendas · Semilla {semilla_activa} + ⭐ 1 Simulación)",
        "Explora cada vivienda con código de color por temporada, mantenimiento y segmento, o descarga el archivo limpio en CSV."
    )

    render_html("""
    <div class="legend-strip">
        <span class="legend-chip" style="background:#fef08a; color:#78350f; border-color:#f59e0b;">⭐ Fila Dorada: Simulación en Vivo</span>
        <span class="legend-chip" style="background:#fef3c7; color:#b45309; border-color:#fbbf24;">☀️ Seca</span>
        <span class="legend-chip" style="background:#e0f2fe; color:#0369a1; border-color:#7dd3fc;">🌧️ Lluvias</span>
        <span class="legend-chip" style="background:#dcfce7; color:#15803d; border-color:#86efac;">✅ Mant. Sí / Alto Rendimiento</span>
        <span class="legend-chip" style="background:#fee2e2; color:#b91c1c; border-color:#fca5a5;">🚨 Mant. No / Prioridad</span>
    </div>
    """)

    fila_sim = pd.DataFrame([{
        'id_vivienda': '⭐ SIMULACIÓN',
        'temporada': 'Proyección',
        'mantenimiento_reciente': 'Modelo U4',
        'horas_sol_dia': horas_sim,
        'kwh_generados_dia': kwh_est,
        'ahorro_mensual_mxn': ahorro_est,
        'segmento': f"C{sim_cluster} · {sim_segmento}"
    }])

    df_vista = pd.concat([
        fila_sim,
        df_filtrado[[
            'id_vivienda', 'temporada', 'mantenimiento_reciente',
            'horas_sol_dia', 'kwh_generados_dia', 'ahorro_mensual_mxn', 'segmento'
        ]]
    ], ignore_index=True)

    render_table_header(
        "📊 Registro Detallado de Telemetría Solar (Con Código de Color por Estado)",
        f"{len(df_filtrado)} registros + 1 simulación"
    )
    st.dataframe(
        estilizar_base_completa(df_vista),
        use_container_width=True,
        height=540,
        hide_index=True,
        column_config={
            "id_vivienda": st.column_config.TextColumn("ID Vivienda"),
            "temporada": st.column_config.TextColumn("Temporada"),
            "mantenimiento_reciente": st.column_config.TextColumn("Mantenimiento"),
            "horas_sol_dia": st.column_config.NumberColumn("Horas de Sol", format="%.2f hrs"),
            "kwh_generados_dia": st.column_config.ProgressColumn(
                "Generación Diaria (kWh)",
                format="%.2f kWh",
                min_value=0,
                max_value=max(float(df_limpio['kwh_generados_dia'].max()), float(kwh_est))
            ),
            "ahorro_mensual_mxn": st.column_config.NumberColumn("Ahorro Mensual", format="$%,.2f MXN"),
            "segmento": st.column_config.TextColumn("Segmento K-Means")
        }
    )

    csv_data = df_limpio.to_csv(index=False).encode('utf-8')
    st.download_button(
        label=f"📥 Descargar Dataset Completo (150 viviendas · Semilla {semilla_activa})",
        data=csv_data,
        file_name=f"paneles_solares_limpio_semilla_{semilla_activa}.csv",
        mime="text/csv"
    )

# ==========================================================
# 11. PIE DE PÁGINA EJECUTIVO
# ==========================================================
render_html(f"""
<div class="footer-bar">
    <div>☀️ <b style="color:#fde047;">Solar Analytics</b> · Proyecto Integrador INC-2505 (Semilla {semilla_activa})</div>
    <div>Elaborado por <b style="color:#bae6fd;">Yair Gustavo Tapia Vazquez (23680100)</b> · TecNM Cuautla</div>
</div>
""")
