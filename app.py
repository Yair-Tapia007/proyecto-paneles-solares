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
# 1. CONFIGURACIÓN Y DISEÑO CSS INTEGRAL (SOLAR PRISM NEON)
# ==========================================================
st.set_page_config(
    page_title="Solar Prism · Eficiencia y Ahorro",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700;800&family=Outfit:wght@700;800;900&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    @keyframes gradientFlow {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes pulseDot {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.85); }
        70% { transform: scale(1.1); box-shadow: 0 0 0 10px rgba(16, 185, 129, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }

    /* Barra superior translúcida */
    header[data-testid="stHeader"] {
        background: rgba(6, 7, 20, 0.55) !important;
        backdrop-filter: blur(12px);
        border-bottom: 1px solid rgba(56, 189, 248, 0.18);
    }

    /* Scrollbar personalizada neón */
    ::-webkit-scrollbar {
        width: 9px;
        height: 9px;
    }
    ::-webkit-scrollbar-track {
        background: #060714;
    }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #f97316, #a855f7, #22d3ee);
        border-radius: 999px;
    }

    /* Fondo principal vibrante con auras prismáticas y malla */
    .stApp {
        background-color: #060714;
        background-image:
            radial-gradient(circle at 8% 10%, rgba(251, 146, 60, 0.30) 0%, transparent 36%),
            radial-gradient(circle at 92% 10%, rgba(34, 211, 238, 0.28) 0%, transparent 38%),
            radial-gradient(circle at 52% 42%, rgba(192, 132, 252, 0.16) 0%, transparent 45%),
            radial-gradient(circle at 85% 88%, rgba(16, 185, 129, 0.24) 0%, transparent 40%),
            radial-gradient(circle at 12% 88%, rgba(244, 63, 94, 0.24) 0%, transparent 40%),
            linear-gradient(rgba(148, 163, 184, 0.05) 1px, transparent 1px),
            linear-gradient(90deg, rgba(148, 163, 184, 0.05) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 100% 100%, 100% 100%, 100% 100%, 34px 34px, 34px 34px;
        color: #f8fafc;
    }

    /* Divisores luminosos */
    hr {
        border: none !important;
        height: 1.5px !important;
        background: linear-gradient(90deg, transparent, rgba(251, 191, 36, 0.65), rgba(236, 72, 153, 0.65), rgba(34, 211, 238, 0.65), transparent) !important;
        margin: 18px 0 !important;
    }

    /* Barra lateral */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #130f2e 0%, #0b132b 45%, #060919 100%);
        border-right: 2px solid rgba(192, 132, 252, 0.38);
        box-shadow: 8px 0 35px rgba(0, 0, 0, 0.65);
    }

    /* Radio buttons de semillas tipo tarjetas seleccionables */
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 8px;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.65), rgba(15, 23, 42, 0.90));
        border: 1px solid rgba(148, 163, 184, 0.26);
        border-radius: 12px;
        padding: 9px 12px !important;
        transition: all 0.2s ease;
        width: 100%;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        border-color: rgba(34, 211, 238, 0.75);
        background: linear-gradient(135deg, rgba(8, 51, 68, 0.65), rgba(30, 27, 75, 0.85));
        box-shadow: 0 0 14px rgba(34, 211, 238, 0.22);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.28), rgba(168, 85, 247, 0.26));
        border: 1.5px solid #fbbf24;
        box-shadow: 0 0 18px rgba(251, 191, 36, 0.28);
    }

    /* Etiquetas de multiselect con degradado vibrante */
    span[data-baseweb="tag"] {
        background: linear-gradient(90deg, #0284c7, #7c3aed) !important;
        color: #ffffff !important;
        border: 1px solid rgba(125, 211, 252, 0.6) !important;
        border-radius: 999px !important;
        font-weight: 700 !important;
    }

    /* Contenedores de inputs y selects */
    div[data-baseweb="select"] > div,
    div[data-testid="stTextInput"] input {
        background-color: rgba(15, 23, 42, 0.88) !important;
        border: 1px solid rgba(56, 189, 248, 0.38) !important;
        border-radius: 12px !important;
        color: #f8fafc !important;
    }

    /* Expanders con estilo glassmorphism neón */
    div[data-testid="stExpander"] {
        background: linear-gradient(145deg, rgba(19, 18, 48, 0.86), rgba(10, 16, 36, 0.94)) !important;
        border: 1.5px solid rgba(192, 132, 252, 0.42) !important;
        border-radius: 18px !important;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45), 0 0 22px rgba(168, 85, 247, 0.14) !important;
        overflow: hidden;
        margin-bottom: 18px;
    }
    div[data-testid="stExpander"] summary {
        background: linear-gradient(90deg, rgba(168, 85, 247, 0.16), rgba(34, 211, 238, 0.12));
        padding: 12px 18px !important;
        font-weight: 800 !important;
        color: #fef08a !important;
        border-bottom: 1px solid rgba(192, 132, 252, 0.22);
    }
    div[data-testid="stExpander"] summary:hover {
        color: #ffffff !important;
        background: linear-gradient(90deg, rgba(168, 85, 247, 0.26), rgba(34, 211, 238, 0.20));
    }

    /* TODAS LAS TABLAS (st.dataframe) con marco neón y glow */
    div[data-testid="stDataFrame"] {
        border: 1.5px solid rgba(56, 189, 248, 0.45) !important;
        border-radius: 16px !important;
        overflow: hidden !important;
        background: linear-gradient(180deg, #0b1229 0%, #070b19 100%) !important;
        box-shadow:
            0 0 26px rgba(56, 189, 248, 0.16),
            0 12px 30px rgba(0, 0, 0, 0.55) !important;
        padding: 4px;
        margin-bottom: 14px;
    }

    /* Cinta decorativa encima de cada tabla */
    .table-header-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        background: linear-gradient(90deg, rgba(30, 27, 75, 0.90), rgba(12, 34, 58, 0.88));
        border: 1px solid rgba(56, 189, 248, 0.40);
        border-bottom: none;
        border-radius: 14px 14px 0 0;
        padding: 10px 16px;
        margin-bottom: -4px;
        margin-top: 8px;
    }
    .table-header-title {
        font-family: 'Outfit', sans-serif;
        font-size: 0.98rem;
        font-weight: 800;
        color: #fef08a;
        letter-spacing: 0.2px;
    }
    .table-header-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        color: #67e8f9;
        background: rgba(34, 211, 238, 0.16);
        border: 1px solid rgba(34, 211, 238, 0.45);
        padding: 2px 10px;
        border-radius: 999px;
    }

    /* Tarjetas de flujo de seguridad (U1) */
    .sec-step-card {
        border-radius: 18px;
        padding: 18px 20px;
        height: 100%;
        box-shadow: 0 10px 26px rgba(0, 0, 0, 0.4);
    }
    .sec-output-box {
        background: linear-gradient(145deg, rgba(6, 78, 59, 0.48), rgba(10, 16, 36, 0.96));
        border: 1.5px solid rgba(52, 211, 153, 0.65);
        border-radius: 18px;
        padding: 18px 22px;
        box-shadow: 0 0 26px rgba(16, 185, 129, 0.22);
    }
    .sec-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        padding: 9px 12px;
        border-radius: 10px;
        background: rgba(6, 7, 20, 0.65);
        border: 1px solid rgba(52, 211, 153, 0.25);
        margin-bottom: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
    }

    /* Leyenda de colores */
    .legend-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 10px;
        font-size: 0.76rem;
        font-weight: 700;
    }
    .legend-chip {
        padding: 4px 11px;
        border-radius: 999px;
        border: 1px solid;
    }

    /* Alertas nativas de Streamlit */
    div[data-testid="stAlert"] {
        border-radius: 14px !important;
        border: 1px solid rgba(56, 189, 248, 0.35) !important;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.72)) !important;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.35) !important;
        backdrop-filter: blur(8px);
    }

    .sidebar-brand {
        background: linear-gradient(135deg, rgba(251, 191, 36, 0.25) 0%, rgba(236, 72, 153, 0.22) 50%, rgba(34, 211, 238, 0.25) 100%);
        border: 1.5px solid rgba(251, 191, 36, 0.6);
        border-radius: 18px;
        padding: 16px;
        text-align: center;
        margin-bottom: 18px;
        box-shadow: 0 0 28px rgba(236, 72, 153, 0.22), inset 0 0 18px rgba(251, 191, 36, 0.12);
    }
    .sidebar-brand-title {
        font-family: 'Outfit', sans-serif;
        font-size: 1.32rem;
        font-weight: 900;
        background: linear-gradient(90deg, #fef08a, #fb923c, #f472b6, #22d3ee);
        background-size: 200% auto;
        animation: gradientFlow 5s ease infinite;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .sidebar-brand-sub {
        font-size: 0.72rem;
        color: #e2e8f0;
        letter-spacing: 1px;
        text-transform: uppercase;
        font-weight: 700;
        margin-top: 3px;
    }

    .hero-container {
        position: relative;
        background: linear-gradient(135deg, rgba(24, 18, 56, 0.92) 0%, rgba(15, 23, 58, 0.88) 50%, rgba(17, 36, 56, 0.92) 100%);
        border: 1.5px solid rgba(251, 191, 36, 0.5);
        border-radius: 24px;
        padding: 30px 36px 26px 36px;
        margin-bottom: 20px;
        overflow: hidden;
        box-shadow:
            0 0 45px rgba(245, 158, 11, 0.20),
            0 0 30px rgba(168, 85, 247, 0.18),
            0 20px 42px rgba(0, 0, 0, 0.6);
    }
    .hero-ribbon {
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 6px;
        background: linear-gradient(90deg, #fde047, #f97316, #ec4899, #a855f7, #22d3ee, #10b981, #fde047);
        background-size: 250% 250%;
        animation: gradientFlow 6s linear infinite;
    }
    .hero-top-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 10px;
        margin-bottom: 14px;
    }
    .pill {
        background: linear-gradient(90deg, rgba(251, 191, 36, 0.22), rgba(249, 115, 22, 0.22));
        color: #fef08a;
        border: 1px solid rgba(251, 191, 36, 0.65);
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 800;
        font-family: 'JetBrains Mono', monospace;
    }
    .pill-blue {
        background: linear-gradient(90deg, rgba(34, 211, 238, 0.22), rgba(59, 130, 246, 0.22));
        color: #67e8f9;
        border-color: rgba(34, 211, 238, 0.65);
    }
    .pill-purple {
        background: linear-gradient(90deg, rgba(192, 132, 252, 0.22), rgba(236, 72, 153, 0.22));
        color: #f5d0fe;
        border-color: rgba(232, 121, 249, 0.65);
    }
    .pill-live {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(16, 185, 129, 0.20);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.65);
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 800;
        font-family: 'JetBrains Mono', monospace;
    }
    .live-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background-color: #34d399;
        display: inline-block;
        animation: pulseDot 1.8s infinite;
    }
    .hero-title {
        font-family: 'Outfit', sans-serif;
        background: linear-gradient(90deg, #fef08a 0%, #fb923c 30%, #f472b6 62%, #22d3ee 100%);
        background-size: 200% auto;
        animation: gradientFlow 7s ease infinite;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.7rem;
        font-weight: 900;
        margin: 0 0 10px 0;
        line-height: 1.12;
        letter-spacing: -0.6px;
    }
    .hero-desc {
        color: #e0f2fe;
        font-size: 1.03rem;
        margin: 0 0 18px 0;
        line-height: 1.55;
    }
    .author-bar {
        display: inline-flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 12px;
        background: linear-gradient(90deg, rgba(15, 23, 42, 0.85), rgba(49, 46, 129, 0.55));
        border: 1px solid rgba(168, 85, 247, 0.55);
        padding: 9px 20px;
        border-radius: 14px;
        font-size: 0.90rem;
        color: #f8fafc;
        box-shadow: 0 0 18px rgba(168, 85, 247, 0.22);
    }
    .author-id {
        font-family: 'JetBrains Mono', monospace;
        color: #060714;
        font-weight: 800;
        background: linear-gradient(90deg, #fde047, #fb923c);
        padding: 3px 11px;
        border-radius: 8px;
    }

    .kpi-card {
        border-radius: 20px;
        padding: 18px 20px;
        position: relative;
        overflow: hidden;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
        margin-bottom: 12px;
    }
    .kpi-card:hover {
        transform: translateY(-5px) scale(1.01);
    }
    .kpi-cyan {
        background: linear-gradient(145deg, rgba(8, 51, 68, 0.85) 0%, rgba(12, 19, 45, 0.96) 100%);
        border: 1px solid rgba(34, 211, 238, 0.45);
        border-top: 4px solid #22d3ee;
        box-shadow: 0 10px 28px rgba(34, 211, 238, 0.20);
    }
    .kpi-gold {
        background: linear-gradient(145deg, rgba(69, 26, 3, 0.85) 0%, rgba(15, 19, 42, 0.96) 100%);
        border: 1px solid rgba(251, 191, 36, 0.50);
        border-top: 4px solid #fbbf24;
        box-shadow: 0 10px 28px rgba(245, 158, 11, 0.22);
    }
    .kpi-magenta {
        background: linear-gradient(145deg, rgba(74, 4, 78, 0.80) 0%, rgba(15, 19, 45, 0.96) 100%);
        border: 1px solid rgba(232, 121, 249, 0.48);
        border-top: 4px solid #e879f9;
        box-shadow: 0 10px 28px rgba(217, 70, 239, 0.20);
    }
    .kpi-emerald {
        background: linear-gradient(145deg, rgba(6, 78, 59, 0.82) 0%, rgba(11, 20, 42, 0.96) 100%);
        border: 1px solid rgba(52, 211, 153, 0.50);
        border-top: 4px solid #34d399;
        box-shadow: 0 10px 28px rgba(16, 185, 129, 0.22);
    }
    .kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }
    .kpi-label {
        font-size: 0.74rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.9px;
        color: #cbd5e1;
    }
    .kpi-icon {
        width: 38px;
        height: 38px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.2rem;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.20);
    }
    .kpi-value {
        font-family: 'Outfit', sans-serif;
        font-size: 2.05rem;
        font-weight: 900;
        color: #ffffff;
        line-height: 1.12;
        text-shadow: 0 2px 12px rgba(0, 0, 0, 0.35);
    }
    .kpi-sub {
        font-size: 0.78rem;
        margin-top: 6px;
        font-weight: 700;
        color: #e2e8f0;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: linear-gradient(90deg, rgba(19, 15, 46, 0.92), rgba(11, 23, 48, 0.92));
        padding: 10px;
        border-radius: 18px;
        border: 1.5px solid rgba(168, 85, 247, 0.35);
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
        margin-bottom: 22px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(30, 41, 59, 0.55);
        color: #e2e8f0;
        border-radius: 12px;
        padding: 11px 16px;
        font-weight: 700;
        font-size: 0.90rem;
        border: 1px solid rgba(148, 163, 184, 0.18);
        transition: all 0.25s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: linear-gradient(90deg, rgba(56, 189, 248, 0.25), rgba(192, 132, 252, 0.25));
        color: #ffffff;
        border-color: rgba(56, 189, 248, 0.6);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #fde047 0%, #f97316 48%, #ec4899 100%) !important;
        color: #060714 !important;
        font-weight: 900 !important;
        border: none !important;
        box-shadow: 0 0 24px rgba(249, 115, 22, 0.55);
    }

    .tab-banner {
        border-radius: 16px;
        padding: 16px 22px;
        margin-bottom: 18px;
        color: #f8fafc;
        font-size: 0.95rem;
        line-height: 1.6;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }
    .banner-emerald {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.55), rgba(15, 23, 42, 0.92));
        border: 1px solid rgba(52, 211, 153, 0.50);
        border-left: 6px solid #10b981;
    }
    .banner-orange {
        background: linear-gradient(135deg, rgba(124, 45, 18, 0.45), rgba(15, 23, 42, 0.90));
        border: 1px solid rgba(251, 146, 60, 0.45);
        border-left: 6px solid #fb923c;
    }
    .banner-cyan {
        background: linear-gradient(135deg, rgba(8, 51, 68, 0.55), rgba(15, 23, 42, 0.90));
        border: 1px solid rgba(34, 211, 238, 0.45);
        border-left: 6px solid #22d3ee;
    }
    .banner-purple {
        background: linear-gradient(135deg, rgba(88, 28, 135, 0.48), rgba(15, 23, 42, 0.90));
        border: 1px solid rgba(192, 132, 252, 0.50);
        border-left: 6px solid #c084fc;
    }

    .diag-card {
        border-radius: 16px;
        padding: 14px 18px;
        margin-bottom: 14px;
        font-size: 0.92rem;
        line-height: 1.55;
        color: #f8fafc;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.35);
    }
    .diag-green {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.58), rgba(12, 19, 42, 0.94));
        border: 1px solid rgba(52, 211, 153, 0.55);
        border-left: 5px solid #10b981;
    }
    .diag-blue {
        background: linear-gradient(135deg, rgba(12, 74, 110, 0.58), rgba(12, 19, 42, 0.94));
        border: 1px solid rgba(56, 189, 248, 0.55);
        border-left: 5px solid #38bdf8;
    }

    .sim-box {
        border-radius: 18px;
        padding: 18px;
        margin-top: 10px;
        margin-bottom: 14px;
    }
    .sim-bar-bg {
        width: 100%;
        height: 11px;
        background: rgba(255, 255, 255, 0.12);
        border-radius: 999px;
        overflow: hidden;
        margin: 10px 0 5px 0;
    }
    .sim-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #f43f5e, #fb923c, #fde047, #34d399, #22d3ee);
        border-radius: 999px;
    }

    .seg-card {
        border-radius: 18px;
        padding: 18px 20px;
        height: 100%;
        margin-bottom: 12px;
        transition: transform 0.25s ease;
    }
    .seg-card:hover {
        transform: translateY(-4px);
    }
    .rec-card {
        border-radius: 20px;
        padding: 22px;
        height: 100%;
        transition: transform 0.25s ease;
    }
    .rec-card:hover {
        transform: translateY(-5px);
    }
    .rec-badge {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 800;
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 10px;
        letter-spacing: 0.5px;
    }
    .rec-card h4 {
        font-family: 'Outfit', sans-serif;
        margin: 0 0 10px 0;
        font-size: 1.15rem;
        font-weight: 900;
    }
    .rec-card p {
        color: #e2e8f0;
        font-size: 0.92rem;
        line-height: 1.58;
        margin: 0;
    }

    .section-header {
        font-family: 'Outfit', sans-serif;
        font-size: 1.5rem;
        font-weight: 900;
        background: linear-gradient(90deg, #fef08a, #fb923c, #38bdf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        border-bottom: 2px solid rgba(251, 191, 36, 0.35);
        padding-bottom: 8px;
        margin: 6px 0 18px 0;
    }

    div[data-testid="stPyplot"] {
        border: 1.5px solid rgba(192, 132, 252, 0.42);
        border-radius: 18px;
        overflow: hidden;
        box-shadow: 0 0 26px rgba(56, 189, 248, 0.16), 0 12px 30px rgba(0, 0, 0, 0.55);
        background: #090e21;
        padding: 8px;
    }

    div.stDownloadButton > button {
        background: linear-gradient(90deg, #fde047 0%, #f97316 45%, #ec4899 100%) !important;
        color: #060714 !important;
        font-weight: 900 !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 13px 28px !important;
        font-size: 0.98rem !important;
        box-shadow: 0 0 26px rgba(236, 72, 153, 0.45) !important;
        transition: all 0.25s ease !important;
    }
    div.stDownloadButton > button:hover {
        transform: translateY(-2px) scale(1.01) !important;
        box-shadow: 0 0 36px rgba(251, 191, 36, 0.65) !important;
    }

    .footer-bar {
        margin-top: 30px;
        padding: 16px 22px;
        background: linear-gradient(90deg, rgba(24, 18, 56, 0.88), rgba(11, 23, 48, 0.88), rgba(6, 48, 45, 0.88));
        border: 1.5px solid rgba(56, 189, 248, 0.38);
        border-radius: 16px;
        text-align: center;
        color: #cbd5e1;
        font-size: 0.86rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
    }
</style>
""", unsafe_allow_html=True)

def render_kpi(titulo, valor, subtitulo, icono, estilo="kpi-gold"):
    st.markdown(f"""
    <div class="kpi-card {estilo}">
        <div class="kpi-top">
            <span class="kpi-label">{titulo}</span>
            <span class="kpi-icon">{icono}</span>
        </div>
        <div class="kpi-value">{valor}</div>
        <div class="kpi-sub">{subtitulo}</div>
    </div>
    """, unsafe_allow_html=True)

def render_table_header(titulo, badge):
    st.markdown(f"""
    <div class="table-header-bar">
        <span class="table-header-title">{titulo}</span>
        <span class="table-header-badge">{badge}</span>
    </div>
    """, unsafe_allow_html=True)

def estilizar_grafica(fig, ax, titulo, xlabel="", ylabel="", color_titulo="#fef08a"):
    fig.patch.set_facecolor('#090e21')
    ax.set_facecolor('#050816')
    ax.set_title(titulo, color=color_titulo, fontsize=12.2, fontweight='bold', pad=14)
    ax.set_xlabel(xlabel, color='#e2e8f0', fontsize=9.8, fontweight='semibold')
    ax.set_ylabel(ylabel, color='#e2e8f0', fontsize=9.8, fontweight='semibold')
    ax.tick_params(colors='#94a3b8', labelsize=9)
    ax.grid(color='#1e293b', linestyle='--', linewidth=0.8, alpha=0.85)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['bottom', 'left']:
        ax.spines[spine].set_color('#475569')

def cero_limpio(val):
    return 0.0 if abs(val) < 1e-10 else round(float(val), 2)

# ==========================================================
# 2. MOTOR DE ENMASCARAMIENTO PII COMPATIBLE CON RE2 (UNIDAD 1)
# ==========================================================
def enmascarar_email_re2(email: str) -> str:
    """Equivalente exacto a DuckDB: regexp_replace(email, '^(.{2}).*(@.*)$', '$1*****$2')"""
    return re.sub(r'^(.{2}).*(@.*)$', r'\1*****\2', str(email).strip())

def enmascarar_telefono_re2(telefono: str) -> str:
    """Equivalente exacto a DuckDB: regexp_replace(phone, '.*(.{4})$', '***-***-$1')"""
    return re.sub(r'.*(.{4})$', r'***-***-\1', str(telefono).strip())

def enmascarar_medidor_re2(medidor: str) -> str:
    """Oculta el número de servicio CFE dejando solo los últimos 3 dígitos"""
    return re.sub(r'.*(.{3})$', r'CFE-******-\1', str(medidor).strip())

@st.cache_data
def generar_demo_privacidad_u1(semilla: int):
    """Genera registros ficticios de CRM (sin alterar la semilla estadística principal) para demostrar Escenario B."""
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
# 3. FUNCIONES DE ESTILO PARA TABLAS (PANDAS STYLER NEÓN)
# ==========================================================
def estilizar_tabla_semillas(df, semilla_actual):
    nombre_activo = SEMILLAS_OPCIONES[semilla_actual]
    def estilos_fila(row):
        es_activa = row['Escenario'] == nombre_activo
        estilos = []
        for col in row.index:
            if es_activa:
                if col == 'Escenario':
                    estilos.append('background-color: #451a03; color: #fef08a; font-weight: 900;')
                elif col == 'p-valor (Prueba t)':
                    estilos.append('background-color: #064e3b; color: #34d399; font-weight: 800;')
                else:
                    estilos.append('background-color: #312e81; color: #ffffff; font-weight: 800;')
            else:
                if col == 'Escenario':
                    estilos.append('background-color: #0f172a; color: #cbd5e1; font-weight: 700;')
                elif col == 'Ahorro Prom. (MXN)':
                    estilos.append('background-color: #072924; color: #6ee7b7; font-weight: 700;')
                elif col == 'p-valor (Prueba t)':
                    estilos.append('background-color: #06332c; color: #34d399; font-weight: 700;')
                elif col in ['Pearson (r)', 'Silueta Máx.']:
                    estilos.append('background-color: #172554; color: #7dd3fc; font-weight: 700;')
                else:
                    estilos.append('background-color: #0b1226; color: #e2e8f0;')
        return estilos
    return df.style.apply(estilos_fila, axis=1)

def estilizar_tabla_segmento(df, col_seg='segmento'):
    def estilos_fila(row):
        seg = str(row[col_seg])
        if 'Alto' in seg:
            bg_main, txt_main = '#063d34', '#6ee7b7'
        elif 'Moderado' in seg:
            bg_main, txt_main = '#3d2606', '#fef08a'
        else:
            bg_main, txt_main = '#450a26', '#fda4af'
        estilos = []
        for col in row.index:
            if col in ['cluster', 'Cluster_ID', col_seg]:
                estilos.append(f'background-color: {bg_main}; color: {txt_main}; font-weight: 800;')
            elif 'Ahorro' in col:
                estilos.append('background-color: #062e29; color: #34d399; font-weight: 800;')
            elif 'Z' in col:
                estilos.append('background-color: #1e1b4b; color: #c4b5fd; font-weight: 700;')
            else:
                estilos.append('background-color: #0b1226; color: #f8fafc; font-weight: 700;')
        return estilos
    return df.style.apply(estilos_fila, axis=1)

def estilizar_base_completa(df):
    def estilos_fila(row):
        if row['id_vivienda'] == '⭐ SIMULACIÓN':
            return ['background-color: #451a03; color: #fef08a; font-weight: 900;'] * len(row)

        estilos = []
        for col in row.index:
            val = row[col]
            if col == 'id_vivienda':
                estilos.append('background-color: #0f172a; color: #7dd3fc; font-weight: 800;')
            elif col == 'temporada':
                if val == 'Seca':
                    estilos.append('background-color: #431407; color: #fdba74; font-weight: 700;')
                else:
                    estilos.append('background-color: #083344; color: #67e8f9; font-weight: 700;')
            elif col == 'mantenimiento_reciente':
                if val == 'Si':
                    estilos.append('background-color: #064e3b; color: #6ee7b7; font-weight: 800;')
                else:
                    estilos.append('background-color: #4c0519; color: #fda4af; font-weight: 800;')
            elif col == 'ahorro_mensual_mxn':
                estilos.append('background-color: #072924; color: #34d399; font-weight: 800;')
            elif col == 'segmento':
                s = str(val)
                if 'Alto' in s:
                    estilos.append('background-color: #063d34; color: #34d399; font-weight: 800;')
                elif 'Moderado' in s:
                    estilos.append('background-color: #422006; color: #fde047; font-weight: 800;')
                else:
                    estilos.append('background-color: #450a26; color: #fb7185; font-weight: 800;')
            else:
                estilos.append('background-color: #0b1226; color: #f8fafc; font-weight: 600;')
        return estilos
    return df.style.apply(estilos_fila, axis=1)

# ==========================================================
# 4. CARGA Y PROCESAMIENTO DE DATOS POR SEMILLA (U1, U3, U5)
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

    # Inyección intencional de calidad (U3)
    df_crudo.loc[[5, 18, 42, 77, 110], 'kwh_generados_dia'] = np.nan
    df_crudo.loc[[12, 65, 99], 'horas_sol_dia'] = np.nan
    df_crudo.loc[10, 'kwh_generados_dia'] = 85.0
    df_crudo.loc[50, 'kwh_generados_dia'] = -12.0
    df_crudo.loc[120, 'kwh_generados_dia'] = 92.5

    # Limpieza (U3): Imputación por mediana + Capping + Z-score
    df_limpio = df_crudo.copy()
    df_limpio['horas_sol_dia'] = df_limpio['horas_sol_dia'].fillna(df_limpio['horas_sol_dia'].median())
    df_limpio['kwh_generados_dia'] = df_limpio['kwh_generados_dia'].fillna(df_limpio['kwh_generados_dia'].median())

    Q1 = df_limpio['kwh_generados_dia'].quantile(0.25)
    Q3 = df_limpio['kwh_generados_dia'].quantile(0.75)
    IQR = Q3 - Q1
    df_limpio['kwh_generados_dia'] = df_limpio['kwh_generados_dia'].clip(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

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

    return df_crudo, df_limpio, rango_k, siluetas, mejor_k, scaler, km_final, mapa_nombres, nombres, df_centroides

@st.cache_data
def resumir_las_tres_semillas():
    filas = []
    for sem, nombre_esc in SEMILLAS_OPCIONES.items():
        _, df_l, _, sils, mk, _, _, _, _, _ = cargar_y_procesar_datos(sem)
        g_si = df_l[df_l['mantenimiento_reciente'] == 'Si']['kwh_generados_dia']
        g_no = df_l[df_l['mantenimiento_reciente'] == 'No']['kwh_generados_dia']
        _, p_lev = stats.levene(g_si, g_no)
        _, p_t = stats.ttest_ind(g_si, g_no, equal_var=(p_lev > 0.05))
        reg = stats.linregress(df_l['horas_sol_dia'], df_l['kwh_generados_dia'])
        filas.append({
            'Escenario': nombre_esc,
            'Media (kWh/día)': round(df_l['kwh_generados_dia'].mean(), 2),
            'Mediana (kWh/día)': round(df_l['kwh_generados_dia'].median(), 2),
            'Ahorro Prom. (MXN)': round(df_l['ahorro_mensual_mxn'].mean(), 2),
            'Ganancia Mant. (kWh)': round(g_si.mean() - g_no.mean(), 2),
            'p-valor (Prueba t)': round(p_t, 5),
            'Pearson (r)': round(reg.rvalue, 3),
            'k Óptimo': mk,
            'Silueta Máx.': round(max(sils), 3)
        })
    return pd.DataFrame(filas)

# ==========================================================
# 5. BARRA LATERAL: SELECTOR DE 3 SEMILLAS, FILTROS Y SIMULADOR
# ==========================================================
st.sidebar.markdown("""
<div class="sidebar-brand">
    <div class="sidebar-brand-title">☀️ SOLAR PRISM</div>
    <div class="sidebar-brand-sub">Centro de Control Interactivo</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("### 🎲 Escenario de Datos (3 Semillas)")
st.sidebar.caption("Cambia entre la semilla original (42) y las 2 alternativas (108 y 777).")

semilla_activa = st.sidebar.radio(
    "Selecciona la semilla:",
    options=[42, 108, 777],
    format_func=lambda s: SEMILLAS_OPCIONES[s],
    index=0
)

(
    df_crudo, df_limpio, rango_k, siluetas, mejor_k,
    scaler, km_final, mapa_nombres, nombres_seg, df_centroides
) = cargar_y_procesar_datos(semilla_activa)

df_pii_crudo, df_pii_protegido = generar_demo_privacidad_u1(semilla_activa)

st.sidebar.divider()
st.sidebar.markdown("### 🎛️ Filtros de Base de Datos")
st.sidebar.caption("Modifican KPIs, gráficas y los 150 registros en tiempo real.")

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
st.sidebar.markdown("### ⚡ Simulador Predictivo")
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
    sim_bg = "linear-gradient(155deg, rgba(16, 185, 129, 0.28) 0%, rgba(11, 23, 48, 0.96) 78%)"
    sim_border = "rgba(52, 211, 153, 0.75)"
    sim_glow = "rgba(16, 185, 129, 0.28)"
    sim_tag_color = "#34d399"
elif "Moderado" in sim_segmento:
    sim_bg = "linear-gradient(155deg, rgba(251, 191, 36, 0.26) 0%, rgba(15, 23, 42, 0.96) 78%)"
    sim_border = "rgba(251, 191, 36, 0.75)"
    sim_glow = "rgba(245, 158, 11, 0.28)"
    sim_tag_color = "#fde047"
else:
    sim_bg = "linear-gradient(155deg, rgba(244, 63, 94, 0.28) 0%, rgba(24, 15, 45, 0.96) 78%)"
    sim_border = "rgba(251, 113, 133, 0.75)"
    sim_glow = "rgba(244, 63, 94, 0.28)"
    sim_tag_color = "#fb7185"

st.sidebar.markdown(f"""
<div class="sim-box" style="background:{sim_bg}; border:1.5px solid {sim_border}; box-shadow: 0 0 28px {sim_glow};">
    <div style="font-size:0.74rem; color:#fef08a; font-weight:800; text-transform:uppercase; letter-spacing:0.6px;">⭐ Vivienda Simulada en Vivo</div>
    <div style="font-family:'Outfit',sans-serif; font-size:1.85rem; font-weight:900; color:#ffffff; margin:4px 0;">{kwh_est:.2f} kWh/día</div>
    <div style="font-size:1.05rem; color:#fde047; font-weight:800;">💰 ${ahorro_est:,.2f} MXN / mes</div>
    <div class="sim-bar-bg"><div class="sim-bar-fill" style="width:{potencial_pct}%;"></div></div>
    <div style="font-size:0.73rem; color:#e2e8f0; margin-bottom:8px;">Potencial solar: <b>{potencial_pct}%</b> del máximo histórico</div>
    <hr style="border-color:rgba(255,255,255,0.16); margin:8px 0;">
    <div style="font-size:0.73rem; color:#cbd5e1;">Perfil K-Means asignado (Clúster C{sim_cluster}):</div>
    <div style="font-size:0.88rem; color:{sim_tag_color}; font-weight:900; margin-top:2px;">● {sim_segmento}</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.info("🔒 **Privacidad por Diseño (U1):** Revisa la Pestaña 1 para ver el filtrado RE2 y la anonimización en vivo.")

# ==========================================================
# 6. ENCABEZADO HERO Y COMPARADOR DE LAS 3 SEMILLAS
# ==========================================================
st.markdown(f"""
<div class="hero-container">
    <div class="hero-ribbon"></div>
    <div class="hero-top-row">
        <span class="pill">⚡ INC-2505 · Análisis y Exploración de Datos</span>
        <span class="pill pill-blue">🏠 150 Viviendas Monitoreadas</span>
        <span class="pill pill-purple">🎲 Semilla {SEMILLAS_OPCIONES[semilla_activa]}</span>
        <span class="pill-live"><span class="live-dot"></span>Telemetría Solar Activa</span>
    </div>
    <h1 class="hero-title">☀️ Eficiencia de Paneles Solares y Ahorro Eléctrico</h1>
    <p class="hero-desc">
        <b>Pregunta de decisión:</b> <i>¿Qué factores determinan la generación eléctrica diaria y cómo debemos
        segmentar a las viviendas para priorizar las rutas de mantenimiento preventivo?</i>
    </p>
    <div class="author-bar">
        <span>👨‍💻 <b>Yair Gustavo Tapia Vazquez</b></span>
        <span class="author-id">No. Control: 23680100</span>
    </div>
</div>
""", unsafe_allow_html=True)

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
            "p-valor (Prueba t)": st.column_config.NumberColumn("p-valor (t)", format="%.5f"),
            "Pearson (r)": st.column_config.NumberColumn("Pearson r", format="%.3f"),
            "Silueta Máx.": st.column_config.NumberColumn("Silueta Máx.", format="%.3f")
        }
    )

# ==========================================================
# 7. KPIs PRINCIPALES MULTICOLOR
# ==========================================================
if df_filtrado.empty:
    st.warning("⚠️ Ninguna vivienda cumple con los filtros seleccionados. Ajusta los controles de la barra lateral.")
    st.stop()

ahorro_total_flota = df_filtrado['ahorro_mensual_mxn'].sum()

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi(
        "Viviendas Filtradas",
        f"{len(df_filtrado)} / 150",
        f"📌 {len(df_filtrado)/150*100:.1f}% de la muestra total",
        "🏠",
        "kpi-cyan"
    )
with k2:
    render_kpi(
        "Generación Promedio",
        f"{df_filtrado['kwh_generados_dia'].mean():.2f} kWh",
        f"⚡ Dispersión: ±{df_filtrado['kwh_generados_dia'].std():.2f} kWh",
        "☀️",
        "kpi-gold"
    )
with k3:
    render_kpi(
        "Mediana Generación",
        f"{df_filtrado['kwh_generados_dia'].median():.2f} kWh",
        f"🌤️ Sol promedio: {df_filtrado['horas_sol_dia'].mean():.2f} hrs/día",
        "📊",
        "kpi-magenta"
    )
with k4:
    render_kpi(
        "Ahorro Mensual Prom.",
        f"${df_filtrado['ahorro_mensual_mxn'].mean():,.0f} MXN",
        f"💵 Flota: ${ahorro_total_flota:,.0f} MXN/mes",
        "💰",
        "kpi-emerald"
    )

st.write("")

# ==========================================================
# 8. PESTAÑAS DE STORYTELLING (UNIDADES 1 A 6 COMPLETAS)
# ==========================================================
tab_u1, tab1, tab2, tab3, tab4 = st.tabs([
    "🔒 1. Seguridad y Privacidad (U1)",
    "📊 2. Exploración y Limpieza (U2-U3)",
    "📈 3. Análisis Inferencial (U4)",
    "🎯 4. Segmentación K-Means (U5)",
    "📋 5. Conclusiones y 150 Registros (U6)"
])

# ----------------------------------------------------------
# PESTAÑA 1 (U1): PRIVACIDAD POR DISEÑO Y FILTRADO PII (RE2)
# ----------------------------------------------------------
with tab_u1:
    st.markdown('<div class="section-header">🔒 Unidad 1: Privacidad por Diseño y Enmascaramiento PII (Motor RE2)</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="tab-banner banner-emerald">
        <b>🛡️ Escenario B (Anonimización en la Ingesta / Pre-procesamiento):</b> Antes de pasar los datos a las pestañas analíticas (U2–U6),
        la información sensible de identificación personal (<b>PII</b>: nombres, correos, teléfonos y números de medidor) se filtra mediante
        <b>expresiones regulares compatibles con RE2 (DuckDB)</b> y se minimiza dejando únicamente claves seudonimizadas (<code>SOL-001</code> a <code>SOL-150</code>).
    </div>
    """, unsafe_allow_html=True)

    # Tarjetas del flujo de seguridad en 3 capas
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown("""
        <div class="sec-step-card" style="background:linear-gradient(155deg, rgba(136,19,55,0.52), rgba(12,16,38,0.96)); border:1px solid rgba(251,113,133,0.5); border-top:4px solid #f43f5e;">
            <div style="font-size:0.75rem; font-weight:800; color:#fda4af; font-family:'JetBrains Mono',monospace;">CAPA 1 · INGESTA CRUDA (CRM PRIVADO)</div>
            <h4 style="font-family:'Outfit',sans-serif; color:#ffffff; margin:6px 0;">📥 Datos Personales (PII)</h4>
            <p style="color:#e2e8f0; font-size:0.88rem; margin:0; line-height:1.5;">
                Recibe titular, correo, teléfono y medidor CFE. <b>Nunca se expone</b> al área analítica ni al dashboard público.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with s2:
        st.markdown("""
        <div class="sec-step-card" style="background:linear-gradient(155deg, rgba(120,53,15,0.52), rgba(12,16,38,0.96)); border:1px solid rgba(251,191,36,0.55); border-top:4px solid #fbbf24;">
            <div style="font-size:0.75rem; font-weight:800; color:#fef08a; font-family:'JetBrains Mono',monospace;">CAPA 2 · VISTA PROTEGIDA (RE2)</div>
            <h4 style="font-family:'Outfit',sans-serif; color:#ffffff; margin:6px 0;">⚙️ Enmascaramiento RegEx</h4>
            <p style="color:#e2e8f0; font-size:0.88rem; margin:0; line-height:1.5;">
                Aplica <code>regexp_replace</code> en <code>v_datos_anonimizados</code> ocultando usuario de correo, prefijo telefónico y medidor.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with s3:
        st.markdown("""
        <div class="sec-step-card" style="background:linear-gradient(155deg, rgba(6,78,59,0.55), rgba(12,16,38,0.96)); border:1px solid rgba(52,211,153,0.55); border-top:4px solid #10b981;">
            <div style="font-size:0.75rem; font-weight:800; color:#6ee7b7; font-family:'JetBrains Mono',monospace;">CAPA 3 · CAPA ANALÍTICA (U2–U6)</div>
            <h4 style="font-family:'Outfit',sans-serif; color:#ffffff; margin:6px 0;">✅ Minimización de Datos</h4>
            <p style="color:#e2e8f0; font-size:0.88rem; margin:0; line-height:1.5;">
                Solo viajan <code>SOL-001</code> a <code>SOL-150</code> y variables energéticas hacia las pruebas estadísticas y K-Means.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="section-header" style="font-size:1.25rem;">🧪 Probador Interactivo: Observa Cómo se Filtran los Datos al Ingresar</div>', unsafe_allow_html=True)

    in_col, out_col = st.columns([1.05, 1.15])
    with in_col:
        st.caption("✏️ Modifica cualquier campo para simular el registro de un cliente nuevo entrando al sistema:")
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
        st.markdown(f"""
        <div class="sec-output-box">
            <div style="font-size:0.78rem; color:#6ee7b7; font-weight:800; letter-spacing:0.6px; text-transform:uppercase; margin-bottom:10px;">
                🛡️ Salida Filtrada en Tiempo Real (Capa v_datos_anonimizados → Capa Analítica)
            </div>
            <div class="sec-row">
                <span style="color:#94a3b8;">clave_seudonima</span>
                <span style="color:#fef08a; font-weight:800;">SOL-151 (ID Interno)</span>
            </div>
            <div class="sec-row">
                <span style="color:#94a3b8;">titular_protegido</span>
                <span style="color:#6ee7b7; font-weight:800;">{nom_mask}</span>
            </div>
            <div class="sec-row">
                <span style="color:#94a3b8;">email_protegido (RE2)</span>
                <span style="color:#67e8f9; font-weight:800;">{email_mask}</span>
            </div>
            <div class="sec-row">
                <span style="color:#94a3b8;">telefono_protegido (RE2)</span>
                <span style="color:#c4b5fd; font-weight:800;">{tel_mask}</span>
            </div>
            <div class="sec-row">
                <span style="color:#94a3b8;">medidor_protegido (RE2)</span>
                <span style="color:#fdba74; font-weight:800;">{med_mask}</span>
            </div>
            <div style="font-size:0.80rem; color:#a7f3d0; margin-top:10px;">
                ✅ <b>Reglas RE2 aplicadas:</b> <code>^(.{{2}}).*(@.*)$</code> y <code>.*(.{{4}})$</code> — Ningún dato personal sin cifrar llega a los modelos de U2–U6.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="section-header" style="font-size:1.25rem;">🔄 Comparativa Masiva en las 150 Viviendas: Antes (CRM Crudo Ficticio) vs. Después (Vista Anonimizada)</div>', unsafe_allow_html=True)

    c_raw_u1, c_sec_u1 = st.columns(2)
    with c_raw_u1:
        render_table_header("🚨 ANTES: Capa Cruda Simulada (PII Expuesta)", "Solo uso interno CRM")
        styled_raw_u1 = (
            df_pii_crudo.head(15).style
            .set_properties(subset=['id_vivienda'], **{'background-color': '#0f172a', 'color': '#7dd3fc', 'font-weight': '800'})
            .set_properties(subset=['titular_crm', 'email_real', 'telefono_real', 'medidor_cfe'], **{'background-color': '#450a26', 'color': '#fda4af', 'font-weight': '700'})
            .set_properties(subset=['ciudad'], **{'background-color': '#0b1226', 'color': '#e2e8f0'})
        )
        st.dataframe(styled_raw_u1, use_container_width=True, hide_index=True, height=340)

    with c_sec_u1:
        render_table_header("🛡️ DESPUÉS: Vista v_datos_anonimizados (RE2)", "150 registros protegidos")
        styled_sec_u1 = (
            df_pii_protegido.head(15).style
            .set_properties(subset=['id_vivienda'], **{'background-color': '#0f172a', 'color': '#7dd3fc', 'font-weight': '800'})
            .set_properties(subset=['titular_protegido', 'email_protegido', 'telefono_protegido', 'medidor_protegido'], **{'background-color': '#063d34', 'color': '#6ee7b7', 'font-weight': '800'})
            .set_properties(subset=['ciudad'], **{'background-color': '#0b1226', 'color': '#e2e8f0'})
        )
        st.dataframe(styled_sec_u1, use_container_width=True, hide_index=True, height=340)

    with st.expander("💻 Ver código SQL de Anonimización compatible con DuckDB (Motor RE2) aplicado en Unidad 1", expanded=False):
        st.code("""-- Escenario B: Anonimización en la Ingesta (Privacy by Design - Motor RE2 DuckDB)
CREATE VIEW v_datos_anonimizados AS
SELECT
    id_vivienda,
    -- Enmascaramiento de correo electrónico (conserva 2 caracteres iniciales + dominio)
    regexp_replace(email_real, '^(.{2}).*(@.*)$', '$1*****$2') AS email_protegido,
    -- Enmascaramiento de número telefónico (conserva solo los últimos 4 dígitos)
    regexp_replace(telefono_real, '.*(.{4})$', '***-***-$1') AS telefono_protegido,
    -- Enmascaramiento de medidor CFE (conserva solo los últimos 3 dígitos)
    regexp_replace(medidor_cfe, '.*(.{3})$', 'CFE-******-$1') AS medidor_protegido,
    ciudad
FROM crm_viviendas_raw;

-- Persistir tabla limpia y anonimizada para la capa analítica
CREATE TABLE historico_viviendas_seguro AS
SELECT * FROM v_datos_anonimizados;""", language="sql")

# ----------------------------------------------------------
# PESTAÑA 2: DESCRIPTIVA Y LIMPIEZA (U2-U3)
# ----------------------------------------------------------
with tab1:
    st.markdown('<div class="section-header">🔥 Diagnóstico de Calidad, Limpieza y Distribución</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="tab-banner banner-orange">
        <b>🔍 Auditoría de datos (Semilla {semilla_activa} · U2-U3):</b> Se detectaron <b>8 datos faltantes</b> y <b>3 anomalías extremas</b> con la
        <b>Regla de Tukey (IQR)</b> (-12.0, 85.0 y 92.5 kWh). Se aplicó <b>imputación por mediana</b> (inmune a extremos),
        <b>capping</b> para contener los fallos de sensor sin perder viviendas y <b>estandarización Z-score</b> para preparar el modelado.
    </div>
    """, unsafe_allow_html=True)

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
        .set_properties(subset=['Métrica'], **{'background-color': '#0f172a', 'color': '#e2e8f0', 'font-weight': '800'})
        .set_properties(subset=['Antes (Crudo)'], **{'background-color': '#450a26', 'color': '#fda4af', 'font-weight': '800'})
        .set_properties(subset=['Después (Limpio)'], **{'background-color': '#063d34', 'color': '#6ee7b7', 'font-weight': '800'})
    )

    c_tab, c_hist = st.columns([1.05, 1.4])
    with c_tab:
        render_table_header("📋 Comparativa Numérica", "Crudo vs. Limpio")
        st.dataframe(styled_comp, use_container_width=True, hide_index=True, height=265)

    with c_hist:
        fig_h, ax_h = plt.subplots(figsize=(7, 3.8))
        sns.histplot(df_filtrado['kwh_generados_dia'], bins=16, kde=True, color='#fb923c', edgecolor='#050816', alpha=0.92, ax=ax_h)
        cmap_solar = plt.cm.plasma
        barras = [p for p in ax_h.patches]
        for idx, barra in enumerate(barras):
            frac = 0.25 + 0.72 * (idx / max(len(barras) - 1, 1))
            barra.set_facecolor(cmap_solar(frac))
        if ax_h.lines:
            ax_h.lines[0].set_color('#22d3ee')
            ax_h.lines[0].set_linewidth(2.8)
        m_f = df_filtrado['kwh_generados_dia'].mean()
        med_f = df_filtrado['kwh_generados_dia'].median()
        ax_h.axvline(m_f, color='#ff2a85', linestyle='--', linewidth=2.4, label=f'Media ({m_f:.1f})')
        ax_h.axvline(med_f, color='#34d399', linestyle='-', linewidth=2.4, label=f'Mediana ({med_f:.1f})')
        estilizar_grafica(fig_h, ax_h, "Histograma Multicolor de Generación Limpia", "kWh por día", "Frecuencia", "#fde047")
        ax_h.legend(facecolor='#0f172a', edgecolor='#475569', labelcolor='#f8fafc')
        plt.tight_layout()
        st.pyplot(fig_h)
        plt.close(fig_h)

    st.write("")
    col_a, col_b = st.columns(2)
    with col_a:
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        sns.boxplot(
            y=df_crudo['kwh_generados_dia'],
            color='#f43f5e',
            width=0.38,
            boxprops=dict(edgecolor='#fda4af', linewidth=1.8),
            medianprops=dict(color='#fef08a', linewidth=2.5),
            whiskerprops=dict(color='#fda4af', linewidth=1.6),
            capprops=dict(color='#fda4af', linewidth=1.6),
            flierprops=dict(marker='D', markerfacecolor='#fde047', markeredgecolor='#f43f5e', markersize=8.5),
            ax=ax1
        )
        estilizar_grafica(fig1, ax1, "ANTES: Datos Crudos (Outliers en Diamante)", "", "kWh por día", "#fda4af")
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with col_b:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.boxplot(
            data=df_filtrado,
            x='temporada',
            y='kwh_generados_dia',
            hue='temporada',
            palette={'Seca': '#fb923c', 'Lluvias': '#22d3ee'},
            legend=False,
            width=0.44,
            medianprops=dict(color='#ffffff', linewidth=2.4),
            whiskerprops=dict(color='#cbd5e1', linewidth=1.5),
            capprops=dict(color='#cbd5e1', linewidth=1.5),
            ax=ax2
        )
        estilizar_grafica(fig2, ax2, "DESPUÉS: Comparación por Temporada", "Temporada", "kWh por día", "#67e8f9")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

# ----------------------------------------------------------
# PESTAÑA 3: ANÁLISIS INFERENCIAL (U4)
# ----------------------------------------------------------
with tab2:
    st.markdown('<div class="section-header">⚡ Prueba t de Student y Regresión Lineal Simple</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="tab-banner banner-cyan">
        <b>📐 Validación estadística (U4):</b> Se comprobó con la <b>Prueba t de Student</b> que el mantenimiento preventivo genera una ganancia real
        (con supuestos de normalidad y homogeneidad validados), mientras que la <b>Regresión Lineal Simple</b> cuantifica el aporte de cada hora solar.
    </div>
    """, unsafe_allow_html=True)

    g_si = df_limpio[df_limpio['mantenimiento_reciente'] == 'Si']['kwh_generados_dia']
    g_no = df_limpio[df_limpio['mantenimiento_reciente'] == 'No']['kwh_generados_dia']
    _, p_norm_si = stats.shapiro(g_si)
    _, p_norm_no = stats.shapiro(g_no)
    _, p_levene = stats.levene(g_si, g_no)

    t_stat, p_val = stats.ttest_ind(g_si, g_no, equal_var=(p_levene > 0.05))
    dif = g_si.mean() - g_no.mean()
    se = np.sqrt(g_si.var(ddof=1)/len(g_si) + g_no.var(ddof=1)/len(g_no))
    ic_inf, ic_sup = stats.t.interval(0.95, df=len(g_si)+len(g_no)-2, loc=dif, scale=se)

    i1, i2, i3, i4 = st.columns(4)
    with i1:
        render_kpi("Ganancia Mantenimiento", f"+{dif:.2f} kWh", f"IC 95%: [{ic_inf:.2f}, {ic_sup:.2f}]", "🛠️", "kpi-emerald")
    with i2:
        sig_txt = "✅ Significancia p < 0.05" if p_val < 0.05 else "⚠️ Revisar significancia"
        render_kpi("Valor p (Prueba t)", f"{p_val:.5f}", sig_txt, "🔬", "kpi-cyan")
    with i3:
        render_kpi("Pearson (r)", f"{reg_global.rvalue:.3f}", "📈 Correlación positiva fuerte", "⚡", "kpi-gold")
    with i4:
        render_kpi("Explicación (R²)", f"{reg_global.rvalue**2 * 100:.1f}%", f"+{reg_global.slope:.2f} kWh por hora solar", "🎯", "kpi-magenta")

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
        <div class="diag-card diag-green">
            ✅ <b>Prueba t confirmada:</b> Los paneles limpios generan entre <b>{ic_inf:.2f} y {ic_sup:.2f} kWh/día</b> extra (IC 95%).<br>
            <span style="color:#a7f3d0; font-size:0.84rem;">Supuestos: Shapiro-Wilk p={p_norm_si:.3f} / {p_norm_no:.3f} · Levene p={p_levene:.3f}</span>
        </div>
        """, unsafe_allow_html=True)
        fig3, ax3 = plt.subplots(figsize=(6, 4.2))
        sns.boxplot(
            data=df_limpio,
            x='mantenimiento_reciente',
            y='kwh_generados_dia',
            hue='mantenimiento_reciente',
            palette={'Si': '#10b981', 'No': '#f43f5e'},
            legend=False,
            width=0.44,
            medianprops=dict(color='#fef08a', linewidth=2.5),
            whiskerprops=dict(color='#cbd5e1', linewidth=1.5),
            capprops=dict(color='#cbd5e1', linewidth=1.5),
            ax=ax3
        )
        estilizar_grafica(fig3, ax3, "Impacto del Mantenimiento Preventivo", "¿Mantenimiento reciente?", "kWh por día", "#6ee7b7")
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

    with c2:
        st.markdown(f"""
        <div class="diag-card diag-blue">
            📐 <b>Ecuación OLS:</b> <code style="color:#fef08a;">kWh = {reg_global.intercept:.2f} + {reg_global.slope:.2f} × Horas_Sol</code><br>
            <span style="color:#bae6fd; font-size:0.84rem;">⭐ Tu Simulación ({horas_sim:.2f} hrs → {kwh_est:.2f} kWh) marcada con la estrella neón.</span>
        </div>
        """, unsafe_allow_html=True)
        fig4, ax4 = plt.subplots(figsize=(6, 4.2))
        ax4.scatter(
            df_filtrado['horas_sol_dia'],
            df_filtrado['kwh_generados_dia'],
            c=df_filtrado['kwh_generados_dia'],
            cmap='cool',
            s=58,
            alpha=0.85,
            edgecolor='#050816',
            linewidth=0.6
        )
        x_line = np.linspace(df_limpio['horas_sol_dia'].min(), df_limpio['horas_sol_dia'].max(), 100)
        y_line = reg_global.intercept + reg_global.slope * x_line
        ax4.plot(x_line, y_line, color='#fb923c', linewidth=7, alpha=0.22)
        ax4.plot(x_line, y_line, color='#fde047', linewidth=2.8, label='Recta OLS (U4)')
        ax4.scatter([horas_sim], [kwh_est], color='#ec4899', alpha=0.28, s=900, zorder=4)
        ax4.scatter([horas_sim], [kwh_est], color='#fde047', alpha=0.45, s=520, zorder=5)
        ax4.scatter([horas_sim], [kwh_est], color='#ffffff', edgecolor='#f97316', linewidth=1.8, s=300, marker='*', zorder=6,
                    label=f'⭐ Simulación ({horas_sim:.2f}h → {kwh_est:.1f} kWh)')
        estilizar_grafica(fig4, ax4, "Regresión Lineal Neón + Proyección en Vivo", "Horas de sol al día", "kWh por día", "#67e8f9")
        ax4.legend(facecolor='#0f172a', edgecolor='#475569', labelcolor='#f8fafc', loc='upper left')
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)

    st.markdown("""
    <div class="tab-banner banner-orange" style="margin-top: 12px;">
        ⚠️ <b>Limitación estadística:</b> Aunque existe una correlación positiva muy fuerte, <b>correlación no implica causalidad absoluta</b>.
        Factores externos no incluidos en este dataset (inclinación del techo, sombras de árboles, temperatura ambiente o antigüedad del panel) también influyen.
    </div>
    """, unsafe_allow_html=True)

# ----------------------------------------------------------
# PESTAÑA 4: SEGMENTACIÓN K-MEANS COMPLETA (PASOS 1 A 6 · U5)
# ----------------------------------------------------------
with tab3:
    st.markdown(f'<div class="section-header">🎯 Segmentación Inteligente con K-Means (k = {mejor_k})</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="tab-banner banner-purple">
        <b>🧠 Ruta completa de la Unidad 5 (Pasos 1 a 6):</b> Exploración inicial sin etiquetas → Estandarización <b>Z-score</b> (media 0, desv. est. 1)
        → Búsqueda óptima de <b>k = 2 a 6</b> mediante <b>Coeficiente de Silueta (máx. {max(siluetas):.3f} en k = {mejor_k})</b> → Entrenamiento K-Means con
        <b>centroides marcados (✖)</b> y perfilamiento de negocio en unidades reales.
    </div>
    """, unsafe_allow_html=True)

    with st.expander("🔎 Pasos 1, 2 y 4: Nube Inicial (Sin Etiquetas), Comprobación Z-Score y Centroides", expanded=True):
        p1_col, p2_col = st.columns([1.15, 1.05])

        with p1_col:
            fig_pre, ax_pre = plt.subplots(figsize=(6.4, 4.1))
            ax_pre.scatter(
                df_filtrado['horas_sol_dia'],
                df_filtrado['kwh_generados_dia'],
                color='#94a3b8',
                edgecolor='#38bdf8',
                linewidth=0.75,
                s=68,
                alpha=0.86,
                label='Viviendas sin clasificar'
            )
            estilizar_grafica(
                fig_pre, ax_pre,
                "Paso 1: Exploración Inicial (Sin Etiquetas ni Clústeres)",
                "Horas de sol al día",
                "kWh por día",
                "#e2e8f0"
            )
            ax_pre.legend(facecolor='#0f172a', edgecolor='#475569', labelcolor='#f8fafc', loc='upper left')
            plt.tight_layout()
            st.pyplot(fig_pre)
            plt.close(fig_pre)

        with p2_col:
            render_table_header("⚖️ Paso 2: Verificación StandardScaler", "Media = 0 · Desv = 1")
            z_check_df = pd.DataFrame({
                'Variable': ['Horas de Sol / día', 'Generación (kWh/día)'],
                'Media Orig.': [
                    round(df_limpio['horas_sol_dia'].mean(), 2),
                    round(df_limpio['kwh_generados_dia'].mean(), 2)
                ],
                'Desv. Orig.': [
                    round(df_limpio['horas_sol_dia'].std(ddof=0), 2),
                    round(df_limpio['kwh_generados_dia'].std(ddof=0), 2)
                ],
                'Media Z': [
                    cero_limpio(df_limpio['horas_sol_z'].mean()),
                    cero_limpio(df_limpio['kwh_z'].mean())
                ],
                'Desv. Z': [
                    round(df_limpio['horas_sol_z'].std(ddof=0), 2),
                    round(df_limpio['kwh_z'].std(ddof=0), 2)
                ]
            })
            styled_z = (
                z_check_df.style
                .format({'Media Orig.': '{:.2f}', 'Desv. Orig.': '{:.2f}', 'Media Z': '{:.2f}', 'Desv. Z': '{:.2f}'})
                .set_properties(subset=['Variable'], **{'background-color': '#0f172a', 'color': '#fef08a', 'font-weight': '800'})
                .set_properties(subset=['Media Orig.', 'Desv. Orig.'], **{'background-color': '#172554', 'color': '#bae6fd', 'font-weight': '700'})
                .set_properties(subset=['Media Z', 'Desv. Z'], **{'background-color': '#063d34', 'color': '#6ee7b7', 'font-weight': '800'})
            )
            st.dataframe(styled_z, use_container_width=True, hide_index=True)

            render_table_header("📍 Paso 4: Coordenadas de Centroides", f"k = {mejor_k}")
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

    st.write("")

    colores_base = ['#ff2a85', '#00f5d4', '#fde047', '#a855f7', '#fb923c']
    paleta_dict = {nombre: colores_base[i % len(colores_base)] for i, nombre in enumerate(nombres_seg)}

    k_col1, k_col2 = st.columns(2)
    with k_col1:
        fig5, ax5 = plt.subplots(figsize=(6, 4.3))
        ax5.fill_between(rango_k, siluetas, color='#c084fc', alpha=0.18)
        ax5.plot(rango_k, siluetas, color='#e879f9', linewidth=7, alpha=0.22)
        ax5.plot(rango_k, siluetas, marker='o', color='#22d3ee', linewidth=2.8, markersize=9, markerfacecolor='#050816', markeredgewidth=2.5)
        ax5.axvline(mejor_k, color='#fde047', linestyle='--', linewidth=2.2, label=f'Óptimo: k = {mejor_k} ({max(siluetas):.3f})')
        ax5.scatter([mejor_k], [max(siluetas)], color='#fde047', edgecolor='#f97316', s=180, zorder=6)
        for k_val, s_val in zip(rango_k, siluetas):
            ax5.annotate(f"{s_val:.3f}", (k_val, s_val), textcoords="offset points", xytext=(0, 10),
                         ha='center', color='#f8fafc', fontsize=8.5, fontweight='bold')
        ax5.set_ylim(min(siluetas) - 0.06, max(siluetas) + 0.08)
        estilizar_grafica(fig5, ax5, "Paso 3: Evaluación de k (Coeficiente de Silueta)", "Número de clústeres (k)", "Coeficiente de Silueta", "#f5d0fe")
        ax5.legend(facecolor='#0f172a', edgecolor='#475569', labelcolor='#f8fafc')
        plt.tight_layout()
        st.pyplot(fig5)
        plt.close(fig5)

    with k_col2:
        fig6, ax6 = plt.subplots(figsize=(6, 4.3))
        sns.scatterplot(
            data=df_filtrado,
            x='horas_sol_dia',
            y='kwh_generados_dia',
            hue='segmento',
            palette=paleta_dict,
            s=88,
            alpha=0.88,
            edgecolor='#050816',
            linewidth=0.8,
            ax=ax6
        )
        ax6.scatter(
            df_centroides['Centroide_Horas_Sol'],
            df_centroides['Centroide_kWh_Dia'],
            color='#22d3ee',
            alpha=0.28,
            s=650,
            zorder=5
        )
        ax6.scatter(
            df_centroides['Centroide_Horas_Sol'],
            df_centroides['Centroide_kWh_Dia'],
            color='#ffffff',
            edgecolor='#060714',
            linewidth=2.0,
            s=230,
            marker='X',
            zorder=6,
            label='✖ Centroides K-Means'
        )
        for _, c_row in df_centroides.iterrows():
            ax6.annotate(
                f"C{int(c_row['Cluster_ID'])}",
                (c_row['Centroide_Horas_Sol'], c_row['Centroide_kWh_Dia']),
                textcoords="offset points",
                xytext=(9, 8),
                color='#ffffff',
                fontsize=9,
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.22', facecolor='#0f172a', edgecolor='#22d3ee', alpha=0.92),
                zorder=8
            )

        ax6.scatter([horas_sim], [kwh_est], color='#ec4899', alpha=0.28, s=850, zorder=5)
        ax6.scatter([horas_sim], [kwh_est], color='#fde047', alpha=0.45, s=500, zorder=6)
        ax6.scatter([horas_sim], [kwh_est], color='#ffffff', edgecolor='#f97316', linewidth=1.8, s=300, marker='*', zorder=7,
                    label='⭐ Tu Simulación')

        estilizar_grafica(fig6, ax6, f"Paso 6: Mapa de Segmentos y Centroides (k={mejor_k})", "Horas de sol al día", "kWh por día", "#67e8f9")
        ax6.legend(title="Perfil y Referencias", facecolor='#0f172a', edgecolor='#475569', labelcolor='#f8fafc', title_fontsize=8.5, fontsize=7.8, loc='upper left')
        plt.tight_layout()
        st.pyplot(fig6)
        plt.close(fig6)

    st.write("")
    st.markdown('<div class="section-header" style="font-size:1.25rem;">📊 Paso 5: Perfilamiento de Negocio (Promedios Reales)</div>', unsafe_allow_html=True)
    resumen = df_limpio.groupby(['cluster', 'segmento']).agg(
        Viviendas=('id_vivienda', 'count'),
        Horas_Sol_Prom=('horas_sol_dia', 'mean'),
        kWh_Prom=('kwh_generados_dia', 'mean'),
        Ahorro_Mensual_MXN=('ahorro_mensual_mxn', 'mean')
    ).round(2).sort_values('kWh_Prom').reset_index()

    seg_cols = st.columns(len(resumen))
    estilos_seg = [
        ("linear-gradient(145deg, rgba(136, 19, 55, 0.55), rgba(15, 23, 42, 0.95))", "#ff2a85", "#fda4af", "🚨 Acción: Mantenimiento prioritario"),
        ("linear-gradient(145deg, rgba(6, 78, 59, 0.55), rgba(15, 23, 42, 0.95))", "#00f5d4", "#6ee7b7", "🌟 Acción: Plan referidos / baterías"),
        ("linear-gradient(145deg, rgba(113, 63, 18, 0.55), rgba(15, 23, 42, 0.95))", "#fde047", "#fef08a", "🛠️ Acción: Limpieza semestral")
    ]
    for idx, row in resumen.iterrows():
        if "Alto" in row['segmento']:
            bg, bord, col_txt, accion = estilos_seg[1]
        elif "Moderado" in row['segmento']:
            bg, bord, col_txt, accion = estilos_seg[2]
        else:
            bg, bord, col_txt, accion = estilos_seg[0]
        with seg_cols[idx]:
            st.markdown(f"""
            <div class="seg-card" style="background:{bg}; border:1px solid {bord}; border-left:6px solid {bord}; box-shadow: 0 8px 22px rgba(0,0,0,0.35);">
                <div style="font-size:0.78rem; font-weight:800; color:{col_txt}; text-transform:uppercase;">
                    Clúster C{int(row['cluster'])} · {row['segmento']}
                </div>
                <div style="font-family:'Outfit',sans-serif; font-size:1.72rem; font-weight:900; color:#ffffff; margin:6px 0;">
                    {int(row['Viviendas'])} viviendas · {row['kWh_Prom']:.2f} kWh/día
                </div>
                <div style="font-size:0.86rem; color:#e2e8f0;">
                    ✖ Centroide: <b>{row['Horas_Sol_Prom']:.2f} hrs</b> / <b>{row['kWh_Prom']:.2f} kWh</b> &nbsp;|&nbsp; 💰 <b>${row['Ahorro_Mensual_MXN']:,.2f} MXN/mes</b>
                </div>
                <div style="font-size:0.82rem; color:{col_txt}; font-weight:700; margin-top:8px;">{accion}</div>
            </div>
            """, unsafe_allow_html=True)

    render_table_header("📋 Tabla Consolidada por Segmento K-Means", f"{len(resumen)} Perfiles Detectados")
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

# ----------------------------------------------------------
# PESTAÑA 5: CONCLUSIONES Y 150 REGISTROS + SIMULACIÓN EN VIVO
# ----------------------------------------------------------
with tab4:
    st.markdown('<div class="section-header">🚀 Plan de Acción Estratégico para la Empresa</div>', unsafe_allow_html=True)

    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown("""
        <div class="rec-card" style="background:linear-gradient(155deg, rgba(136,19,55,0.55), rgba(12,16,38,0.96)); border:1px solid rgba(251,113,133,0.5); border-top:5px solid #ff2a85; box-shadow: 0 0 28px rgba(244,63,94,0.22);">
            <span class="rec-badge" style="background:rgba(255,42,133,0.22); color:#fda4af; border:1px solid #ff2a85;">01 · IMPACTO INMEDIATO</span>
            <h4 style="color: #fda4af;">🚨 Prioridad Alta (Bajo Rendimiento)</h4>
            <p>Enviar cuadrilla técnica de <b>mantenimiento preventivo urgente</b> para lavado de paneles, poda de sombras y revisión de inversores en este segmento.</p>
        </div>
        """, unsafe_allow_html=True)
    with r2:
        st.markdown("""
        <div class="rec-card" style="background:linear-gradient(155deg, rgba(120,53,15,0.55), rgba(12,16,38,0.96)); border:1px solid rgba(251,191,36,0.5); border-top:5px solid #fbbf24; box-shadow: 0 0 28px rgba(245,158,11,0.22);">
            <span class="rec-badge" style="background:rgba(251,191,36,0.22); color:#fef08a; border:1px solid #fbbf24;">02 · MÁXIMO RETORNO</span>
            <h4 style="color: #fef08a;">🛠️ Campaña Pre-Temporada Seca</h4>
            <p>La prueba <i>t</i> confirmó un incremento significativo por limpieza. Agendar mantenimientos masivos justo antes de la <b>temporada Seca</b> maximiza el ahorro.</p>
        </div>
        """, unsafe_allow_html=True)
    with r3:
        st.markdown("""
        <div class="rec-card" style="background:linear-gradient(155deg, rgba(6,78,59,0.55), rgba(12,16,38,0.96)); border:1px solid rgba(52,211,153,0.5); border-top:5px solid #00f5d4; box-shadow: 0 0 28px rgba(16,185,129,0.22);">
            <span class="rec-badge" style="background:rgba(0,245,212,0.18); color:#6ee7b7; border:1px solid #00f5d4;">03 · FIDELIZACIÓN</span>
            <h4 style="color: #6ee7b7;">🔋 Retención (Alto Rendimiento)</h4>
            <p>No requieren visita inmediata. Ofrecer <b>programas de referidos o expansión de baterías</b> para almacenar excedentes y alertas automáticas vía Tukey.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown(f'<div class="section-header">📂 Base de Datos Completa ({len(df_filtrado)} viviendas · Semilla {semilla_activa} + ⭐ 1 Simulación)</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="legend-strip">
        <span class="legend-chip" style="background:#451a03; color:#fef08a; border-color:#fbbf24;">⭐ Fila Dorada: Simulación en Vivo</span>
        <span class="legend-chip" style="background:#431407; color:#fdba74; border-color:#fb923c;">☀️ Seca</span>
        <span class="legend-chip" style="background:#083344; color:#67e8f9; border-color:#22d3ee;">🌧️ Lluvias</span>
        <span class="legend-chip" style="background:#064e3b; color:#6ee7b7; border-color:#10b981;">✅ Mant. Sí / Alto Rendimiento</span>
        <span class="legend-chip" style="background:#4c0519; color:#fda4af; border-color:#f43f5e;">🚨 Mant. No / Prioridad</span>
    </div>
    """, unsafe_allow_html=True)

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
        height=560,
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
# 9. PIE DE PÁGINA
# ==========================================================
st.markdown(f"""
<div class="footer-bar">
    ☀️ <b style="color:#fef08a;">Solar Prism Analytics</b> · Proyecto Final INC-2505 Análisis y Exploración de Datos (Semilla {semilla_activa}) ·
    Elaborado por <b style="color:#67e8f9;">Yair Gustavo Tapia Vazquez (23680100)</b>
</div>
""", unsafe_allow_html=True)
