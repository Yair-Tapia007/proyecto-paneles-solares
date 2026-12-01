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
# 1. CONFIGURACIÓN Y PALETA ARMONIZADA (SOLAR SAPPHIRE & AMBER)
# ==========================================================
st.set_page_config(
    page_title="Solar Analytics · Eficiencia y Ahorro",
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

    @keyframes pulseDot {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.80); }
        70% { transform: scale(1.1); box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }

    /* Barra superior translúcida */
    header[data-testid="stHeader"] {
        background: rgba(7, 13, 25, 0.72) !important;
        backdrop-filter: blur(12px);
        border-bottom: 1px solid rgba(56, 189, 248, 0.16);
    }

    /* Scrollbar sutil solar-cielo */
    ::-webkit-scrollbar {
        width: 9px;
        height: 9px;
    }
    ::-webkit-scrollbar-track {
        background: #070d19;
    }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #f59e0b, #0ea5e9);
        border-radius: 999px;
    }

    /* Fondo principal limpio: azul fotovoltaico profundo con iluminación controlada */
    .stApp {
        background-color: #070d19;
        background-image:
            radial-gradient(circle at 10% 6%, rgba(245, 158, 11, 0.14) 0%, transparent 34%),
            radial-gradient(circle at 90% 8%, rgba(14, 165, 233, 0.15) 0%, transparent 36%),
            radial-gradient(circle at 85% 90%, rgba(16, 185, 129, 0.10) 0%, transparent 38%),
            linear-gradient(rgba(148, 163, 184, 0.035) 1px, transparent 1px),
            linear-gradient(90deg, rgba(148, 163, 184, 0.035) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 100% 100%, 36px 36px, 36px 36px;
        color: #f8fafc;
    }

    /* Divisores limpios */
    hr {
        border: none !important;
        height: 1px !important;
        background: linear-gradient(90deg, transparent, rgba(245, 158, 11, 0.45), rgba(56, 189, 248, 0.45), transparent) !important;
        margin: 18px 0 !important;
    }

    /* Barra lateral con claro contraste frente al fondo */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0c162b 0%, #091122 60%, #060b16 100%);
        border-right: 1.5px solid rgba(56, 189, 248, 0.25);
        box-shadow: 6px 0 28px rgba(0, 0, 0, 0.55);
    }

    /* Radio buttons de semillas */
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 8px;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: #101d35;
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 9px 12px !important;
        transition: all 0.2s ease;
        width: 100%;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        border-color: #38bdf8;
        background: #152645;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.22), rgba(14, 165, 233, 0.16));
        border: 1.5px solid #fbbf24;
        box-shadow: 0 0 14px rgba(245, 158, 11, 0.22);
    }

    /* Etiquetas de multiselect armonizadas en azul cielo */
    span[data-baseweb="tag"] {
        background: #0284c7 !important;
        color: #ffffff !important;
        border: 1px solid #38bdf8 !important;
        border-radius: 999px !important;
        font-weight: 700 !important;
    }

    /* Inputs y selects */
    div[data-baseweb="select"] > div,
    div[data-testid="stTextInput"] input {
        background-color: #0e1a30 !important;
        border: 1px solid rgba(56, 189, 248, 0.32) !important;
        border-radius: 12px !important;
        color: #f8fafc !important;
    }

    /* Expanders bien diferenciados */
    div[data-testid="stExpander"] {
        background: #0e182c !important;
        border: 1px solid rgba(56, 189, 248, 0.30) !important;
        border-radius: 16px !important;
        box-shadow: 0 10px 26px rgba(0, 0, 0, 0.40) !important;
        overflow: hidden;
        margin-bottom: 18px;
    }
    div[data-testid="stExpander"] summary {
        background: linear-gradient(90deg, #13223d, #0f1c33);
        padding: 12px 18px !important;
        font-weight: 800 !important;
        color: #fde68a !important;
        border-bottom: 1px solid rgba(56, 189, 248, 0.18);
    }
    div[data-testid="stExpander"] summary:hover {
        color: #ffffff !important;
        background: #182b4d;
    }

    /* Contenedor de todas las tablas */
    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(56, 189, 248, 0.35) !important;
        border-radius: 0 0 14px 14px !important;
        overflow: hidden !important;
        background: #0b1324 !important;
        box-shadow: 0 10px 26px rgba(0, 0, 0, 0.45) !important;
        padding: 4px;
        margin-bottom: 14px;
    }

    /* Barra superior decorativa de tablas */
    .table-header-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        background: linear-gradient(90deg, #132340, #0f1d36);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-bottom: none;
        border-radius: 14px 14px 0 0;
        padding: 10px 16px;
        margin-bottom: -4px;
        margin-top: 8px;
    }
    .table-header-title {
        font-family: 'Outfit', sans-serif;
        font-size: 0.96rem;
        font-weight: 800;
        color: #f8fafc;
    }
    .table-header-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        color: #bae6fd;
        background: rgba(14, 165, 233, 0.18);
        border: 1px solid rgba(56, 189, 248, 0.45);
        padding: 2px 10px;
        border-radius: 999px;
    }

    /* Tarjetas de flujo de seguridad (U1) */
    .sec-step-card {
        border-radius: 16px;
        padding: 18px 20px;
        height: 100%;
        background: #0f1b31;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.38);
    }
    .sec-output-box {
        background: linear-gradient(155deg, rgba(16, 185, 129, 0.14), #0e192d 75%);
        border: 1.5px solid rgba(52, 211, 153, 0.50);
        border-radius: 16px;
        padding: 18px 22px;
        box-shadow: 0 10px 26px rgba(0, 0, 0, 0.40);
    }
    .sec-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        padding: 9px 12px;
        border-radius: 10px;
        background: #08101f;
        border: 1px solid rgba(148, 163, 184, 0.20);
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

    /* Alertas nativas */
    div[data-testid="stAlert"] {
        border-radius: 14px !important;
        border: 1px solid rgba(56, 189, 248, 0.32) !important;
        background: #0f1b31 !important;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.30) !important;
    }

    /* Marca lateral */
    .sidebar-brand {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.18), rgba(14, 165, 233, 0.18));
        border: 1px solid rgba(251, 191, 36, 0.50);
        border-radius: 16px;
        padding: 16px;
        text-align: center;
        margin-bottom: 18px;
    }
    .sidebar-brand-title {
        font-family: 'Outfit', sans-serif;
        font-size: 1.30rem;
        font-weight: 900;
        background: linear-gradient(90deg, #fde68a, #fbbf24, #38bdf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .sidebar-brand-sub {
        font-size: 0.72rem;
        color: #cbd5e1;
        letter-spacing: 0.9px;
        text-transform: uppercase;
        font-weight: 700;
        margin-top: 3px;
    }

    /* Encabezado Hero elegante y legible */
    .hero-container {
        position: relative;
        background: linear-gradient(135deg, #0f1b33 0%, #122442 60%, #0d1d36 100%);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 22px;
        padding: 28px 34px 24px 34px;
        margin-bottom: 20px;
        overflow: hidden;
        box-shadow: 0 18px 40px rgba(0, 0, 0, 0.50);
    }
    .hero-ribbon {
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 5px;
        background: linear-gradient(90deg, #f59e0b 0%, #fbbf24 38%, #38bdf8 72%, #10b981 100%);
    }
    .hero-top-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 10px;
        margin-bottom: 14px;
    }
    .pill {
        background: rgba(245, 158, 11, 0.16);
        color: #fde68a;
        border: 1px solid rgba(251, 191, 36, 0.50);
        padding: 5px 13px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 800;
        font-family: 'JetBrains Mono', monospace;
    }
    .pill-blue {
        background: rgba(14, 165, 233, 0.16);
        color: #bae6fd;
        border-color: rgba(56, 189, 248, 0.50);
    }
    .pill-slate {
        background: rgba(148, 163, 184, 0.16);
        color: #f1f5f9;
        border-color: rgba(148, 163, 184, 0.42);
    }
    .pill-live {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(16, 185, 129, 0.16);
        color: #a7f3d0;
        border: 1px solid rgba(52, 211, 153, 0.50);
        padding: 5px 13px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 800;
        font-family: 'JetBrains Mono', monospace;
    }
    .live-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #34d399;
        display: inline-block;
        animation: pulseDot 2s infinite;
    }
    .hero-title {
        font-family: 'Outfit', sans-serif;
        background: linear-gradient(90deg, #fef08a 0%, #fbbf24 45%, #7dd3fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.55rem;
        font-weight: 900;
        margin: 0 0 10px 0;
        line-height: 1.14;
        letter-spacing: -0.5px;
    }
    .hero-desc {
        color: #dbeafe;
        font-size: 1.01rem;
        margin: 0 0 18px 0;
        line-height: 1.55;
    }
    .author-bar {
        display: inline-flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 12px;
        background: #081020;
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 8px 18px;
        border-radius: 12px;
        font-size: 0.89rem;
        color: #f8fafc;
    }
    .author-id {
        font-family: 'JetBrains Mono', monospace;
        color: #070d19;
        font-weight: 800;
        background: #fbbf24;
        padding: 2px 10px;
        border-radius: 7px;
    }

    /* Tarjetas KPI con contraste limpio y acentos bien diferenciados */
    .kpi-card {
        background: linear-gradient(160deg, #12203a 0%, #0c1528 100%);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 18px;
        padding: 18px 20px;
        transition: transform 0.22s ease, border-color 0.22s ease;
        margin-bottom: 12px;
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.38);
    }
    .kpi-card:hover {
        transform: translateY(-4px);
    }
    .kpi-sky {
        border-top: 4px solid #38bdf8;
    }
    .kpi-amber {
        border-top: 4px solid #fbbf24;
    }
    .kpi-emerald {
        border-top: 4px solid #10b981;
    }
    .kpi-coral {
        border-top: 4px solid #f43f5e;
    }
    .kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }
    .kpi-label {
        font-size: 0.73rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.85px;
        color: #94a3b8;
    }
    .kpi-icon {
        width: 36px;
        height: 36px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.18);
    }
    .kpi-value {
        font-family: 'Outfit', sans-serif;
        font-size: 2.0rem;
        font-weight: 900;
        color: #ffffff;
        line-height: 1.12;
    }
    .kpi-sub {
        font-size: 0.79rem;
        margin-top: 6px;
        font-weight: 600;
        color: #cbd5e1;
    }

    /* Pestañas limpias y muy diferenciadas */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #0d172a;
        padding: 8px;
        border-radius: 16px;
        border: 1px solid rgba(56, 189, 248, 0.25);
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.38);
        margin-bottom: 22px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #13213a;
        color: #cbd5e1;
        border-radius: 11px;
        padding: 11px 16px;
        font-weight: 700;
        font-size: 0.89rem;
        border: 1px solid rgba(148, 163, 184, 0.14);
        transition: all 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #1a2e52;
        color: #ffffff;
        border-color: rgba(56, 189, 248, 0.50);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #fbbf24 0%, #f59e0b 100%) !important;
        color: #070d19 !important;
        font-weight: 900 !important;
        border: none !important;
        box-shadow: 0 0 18px rgba(245, 158, 11, 0.40);
    }

    /* Banners de sección armonizados */
    .tab-banner {
        border-radius: 14px;
        padding: 15px 20px;
        margin-bottom: 18px;
        color: #e2e8f0;
        font-size: 0.94rem;
        line-height: 1.6;
        background: #0f1b31;
        border: 1px solid rgba(148, 163, 184, 0.22);
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.30);
    }
    .banner-emerald { border-left: 5px solid #10b981; }
    .banner-amber { border-left: 5px solid #f59e0b; }
    .banner-sky { border-left: 5px solid #38bdf8; }

    /* Tarjetas de diagnóstico U4 */
    .diag-card {
        border-radius: 14px;
        padding: 14px 18px;
        margin-bottom: 14px;
        font-size: 0.92rem;
        line-height: 1.55;
        color: #f8fafc;
        background: #0f1b31;
        border: 1px solid rgba(148, 163, 184, 0.22);
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.32);
    }
    .diag-green { border-left: 5px solid #10b981; }
    .diag-blue { border-left: 5px solid #38bdf8; }

    /* Caja del Simulador */
    .sim-box {
        border-radius: 16px;
        padding: 16px;
        margin-top: 10px;
        margin-bottom: 14px;
    }
    .sim-bar-bg {
        width: 100%;
        height: 10px;
        background: rgba(148, 163, 184, 0.22);
        border-radius: 999px;
        overflow: hidden;
        margin: 10px 0 5px 0;
    }
    .sim-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #f43f5e, #f59e0b, #10b981);
        border-radius: 999px;
    }

    /* Tarjetas de Segmento y Recomendación */
    .seg-card {
        border-radius: 16px;
        padding: 18px 20px;
        height: 100%;
        margin-bottom: 12px;
        background: #0f1b31;
        transition: transform 0.2s ease;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.36);
    }
    .seg-card:hover { transform: translateY(-3px); }

    .rec-card {
        border-radius: 18px;
        padding: 22px;
        height: 100%;
        background: linear-gradient(160deg, #12203a 0%, #0c1528 100%);
        border: 1px solid rgba(148, 163, 184, 0.22);
        transition: transform 0.2s ease;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.38);
    }
    .rec-card:hover { transform: translateY(-4px); }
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
        font-size: 1.14rem;
        font-weight: 800;
    }
    .rec-card p {
        color: #cbd5e1;
        font-size: 0.92rem;
        line-height: 1.58;
        margin: 0;
    }

    /* Títulos de sección */
    .section-header {
        font-family: 'Outfit', sans-serif;
        font-size: 1.46rem;
        font-weight: 900;
        color: #f8fafc;
        border-bottom: 2px solid rgba(251, 191, 36, 0.38);
        padding-bottom: 8px;
        margin: 6px 0 18px 0;
    }

    /* Marco para gráficas */
    div[data-testid="stPyplot"] {
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-radius: 16px;
        overflow: hidden;
        box-shadow: 0 10px 26px rgba(0, 0, 0, 0.45);
        background: #0d1629;
        padding: 8px;
    }

    /* Botón de descarga dorado solar */
    div.stDownloadButton > button {
        background: linear-gradient(90deg, #fbbf24 0%, #f59e0b 100%) !important;
        color: #070d19 !important;
        font-weight: 900 !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 26px !important;
        font-size: 0.96rem !important;
        box-shadow: 0 8px 22px rgba(245, 158, 11, 0.32) !important;
        transition: all 0.2s ease !important;
    }
    div.stDownloadButton > button:hover {
        background: linear-gradient(90deg, #fde047 0%, #fbbf24 100%) !important;
        transform: translateY(-2px) !important;
    }

    /* Pie de página */
    .footer-bar {
        margin-top: 30px;
        padding: 15px 22px;
        background: #0d172a;
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        text-align: center;
        color: #cbd5e1;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

def render_kpi(titulo, valor, subtitulo, icono, estilo="kpi-amber"):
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

def estilizar_grafica(fig, ax, titulo, xlabel="", ylabel="", color_titulo="#f8fafc"):
    fig.patch.set_facecolor('#0d1629')
    ax.set_facecolor('#08101f')
    ax.set_title(titulo, color=color_titulo, fontsize=12, fontweight='bold', pad=13)
    ax.set_xlabel(xlabel, color='#cbd5e1', fontsize=9.8, fontweight='semibold')
    ax.set_ylabel(ylabel, color='#cbd5e1', fontsize=9.8, fontweight='semibold')
    ax.tick_params(colors='#94a3b8', labelsize=9)
    ax.grid(color='#1e293b', linestyle='--', linewidth=0.8, alpha=0.9)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['bottom', 'left']:
        ax.spines[spine].set_color('#334155')

def cero_limpio(val):
    return 0.0 if abs(val) < 1e-10 else round(float(val), 2)

def formatear_p(p: float) -> str:
    """Muestra p-valores muy pequeños en notación científica compacta (ej. 2.34e-8)."""
    return f"{p:.2e}".replace("e-0", "e-") if p < 0.001 else f"{p:.4f}"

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
    """Oculta el número de servicio CFE dejando solo los últimos 3 dígitos."""
    return re.sub(r'.*(.{3})$', r'CFE-******-\1', str(medidor).strip())

@st.cache_data
def generar_demo_privacidad_u1(semilla: int):
    """Genera registros ficticios de CRM sin alterar la semilla estadística principal."""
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
# 3. FUNCIONES DE ESTILO PARA TABLAS (ALTO CONTRASTE COHESIVO)
# ==========================================================
def estilizar_tabla_semillas(df, semilla_actual):
    nombre_activo = SEMILLAS_OPCIONES[semilla_actual]
    def estilos_fila(row):
        es_activa = row['Escenario'] == nombre_activo
        estilos = []
        for col in row.index:
            if es_activa:
                if col == 'Escenario':
                    estilos.append('background-color: #3f2806; color: #fde68a; font-weight: 900;')
                elif col in ['p-valor (Prueba t)', 'Ahorro Prom. (MXN)']:
                    estilos.append('background-color: #0b3b30; color: #6ee7b7; font-weight: 800;')
                else:
                    estilos.append('background-color: #162a4a; color: #ffffff; font-weight: 800;')
            else:
                if col == 'Escenario':
                    estilos.append('background-color: #0e192d; color: #e2e8f0; font-weight: 700;')
                elif col in ['p-valor (Prueba t)', 'Ahorro Prom. (MXN)']:
                    estilos.append('background-color: #092622; color: #6ee7b7; font-weight: 700;')
                elif col in ['Pearson (r)', 'Silueta Máx.', 'Estadístico t']:
                    estilos.append('background-color: #0f243d; color: #7dd3fc; font-weight: 700;')
                else:
                    estilos.append('background-color: #0b1324; color: #cbd5e1;')
        return estilos
    return df.style.apply(estilos_fila, axis=1)

def estilizar_tabla_segmento(df, col_seg='segmento'):
    def estilos_fila(row):
        seg = str(row[col_seg])
        if 'Alto' in seg:
            bg_main, txt_main = '#0b3b30', '#6ee7b7'
        elif 'Moderado' in seg:
            bg_main, txt_main = '#3f2806', '#fde68a'
        else:
            bg_main, txt_main = '#3f1224', '#fda4af'
        estilos = []
        for col in row.index:
            if col in ['cluster', 'Cluster_ID', col_seg]:
                estilos.append(f'background-color: {bg_main}; color: {txt_main}; font-weight: 800;')
            elif 'Ahorro' in col:
                estilos.append('background-color: #092622; color: #34d399; font-weight: 800;')
            elif 'Z' in col:
                estilos.append('background-color: #11223d; color: #7dd3fc; font-weight: 700;')
            else:
                estilos.append('background-color: #0c1629; color: #f8fafc; font-weight: 700;')
        return estilos
    return df.style.apply(estilos_fila, axis=1)

def estilizar_base_completa(df):
    def estilos_fila(row):
        if row['id_vivienda'] == '⭐ SIMULACIÓN':
            return ['background-color: #3f2806; color: #fef08a; font-weight: 900;'] * len(row)

        estilos = []
        for col in row.index:
            val = row[col]
            if col == 'id_vivienda':
                estilos.append('background-color: #0e1a30; color: #7dd3fc; font-weight: 800;')
            elif col == 'temporada':
                if val == 'Seca':
                    estilos.append('background-color: #362107; color: #fcd34d; font-weight: 700;')
                else:
                    estilos.append('background-color: #0c2a42; color: #7dd3fc; font-weight: 700;')
            elif col == 'mantenimiento_reciente':
                if val == 'Si':
                    estilos.append('background-color: #0b3b30; color: #6ee7b7; font-weight: 800;')
                else:
                    estilos.append('background-color: #3f1224; color: #fda4af; font-weight: 800;')
            elif col == 'ahorro_mensual_mxn':
                estilos.append('background-color: #092622; color: #34d399; font-weight: 800;')
            elif col == 'segmento':
                s = str(val)
                if 'Alto' in s:
                    estilos.append('background-color: #0b3b30; color: #6ee7b7; font-weight: 800;')
                elif 'Moderado' in s:
                    estilos.append('background-color: #362107; color: #fde047; font-weight: 800;')
                else:
                    estilos.append('background-color: #3f1224; color: #fda4af; font-weight: 800;')
            else:
                estilos.append('background-color: #0b1324; color: #f8fafc; font-weight: 600;')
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
# 5. BARRA LATERAL: SELECTOR DE 3 SEMILLAS, FILTROS Y SIMULADOR
# ==========================================================
st.sidebar.markdown("""
<div class="sidebar-brand">
    <div class="sidebar-brand-title">☀️ SOLAR ANALYTICS</div>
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
    sim_bg = "linear-gradient(155deg, rgba(16, 185, 129, 0.20) 0%, #0d182d 78%)"
    sim_border = "rgba(52, 211, 153, 0.65)"
    sim_tag_color = "#34d399"
elif "Moderado" in sim_segmento:
    sim_bg = "linear-gradient(155deg, rgba(245, 158, 11, 0.20) 0%, #0d182d 78%)"
    sim_border = "rgba(251, 191, 36, 0.65)"
    sim_tag_color = "#fbbf24"
else:
    sim_bg = "linear-gradient(155deg, rgba(244, 63, 94, 0.20) 0%, #0d182d 78%)"
    sim_border = "rgba(251, 113, 133, 0.65)"
    sim_tag_color = "#fb7185"

st.sidebar.markdown(f"""
<div class="sim-box" style="background:{sim_bg}; border:1.5px solid {sim_border};">
    <div style="font-size:0.73rem; color:#fde68a; font-weight:800; text-transform:uppercase; letter-spacing:0.6px;">⭐ Vivienda Simulada en Vivo</div>
    <div style="font-family:'Outfit',sans-serif; font-size:1.80rem; font-weight:900; color:#ffffff; margin:4px 0;">{kwh_est:.2f} kWh/día</div>
    <div style="font-size:1.02rem; color:#34d399; font-weight:800;">💰 ${ahorro_est:,.2f} MXN / mes</div>
    <div class="sim-bar-bg"><div class="sim-bar-fill" style="width:{potencial_pct}%;"></div></div>
    <div style="font-size:0.73rem; color:#cbd5e1; margin-bottom:8px;">Potencial solar: <b>{potencial_pct}%</b> del máximo histórico</div>
    <hr style="margin:8px 0;">
    <div style="font-size:0.72rem; color:#94a3b8;">Perfil K-Means asignado (Clúster C{sim_cluster}):</div>
    <div style="font-size:0.86rem; color:{sim_tag_color}; font-weight:800; margin-top:2px;">● {sim_segmento}</div>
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
        <span class="pill pill-slate">🎲 Semilla {SEMILLAS_OPCIONES[semilla_activa]}</span>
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
            "Estadístico t": st.column_config.NumberColumn("Estadístico t", format="%.2f"),
            "p-valor (Prueba t)": st.column_config.TextColumn("p-valor (t)"),
            "Pearson (r)": st.column_config.NumberColumn("Pearson r", format="%.3f"),
            "Silueta Máx.": st.column_config.NumberColumn("Silueta Máx.", format="%.3f")
        }
    )

# ==========================================================
# 7. KPIs PRINCIPALES (ALTO CONTRASTE)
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
        "kpi-sky"
    )
with k2:
    render_kpi(
        "Generación Promedio",
        f"{df_filtrado['kwh_generados_dia'].mean():.2f} kWh",
        f"⚡ Dispersión: ±{df_filtrado['kwh_generados_dia'].std():.2f} kWh",
        "☀️",
        "kpi-amber"
    )
with k3:
    render_kpi(
        "Mediana Generación",
        f"{df_filtrado['kwh_generados_dia'].median():.2f} kWh",
        f"🌤️ Sol promedio: {df_filtrado['horas_sol_dia'].mean():.2f} hrs/día",
        "📊",
        "kpi-sky"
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

    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown("""
        <div class="sec-step-card" style="border:1px solid rgba(244,63,94,0.35); border-top:4px solid #f43f5e;">
            <div style="font-size:0.74rem; font-weight:800; color:#fda4af; font-family:'JetBrains Mono',monospace;">CAPA 1 · INGESTA CRUDA (CRM PRIVADO)</div>
            <h4 style="font-family:'Outfit',sans-serif; color:#ffffff; margin:6px 0;">📥 Datos Personales (PII)</h4>
            <p style="color:#cbd5e1; font-size:0.88rem; margin:0; line-height:1.5;">
                Recibe titular, correo, teléfono y medidor CFE. <b>Nunca se expone</b> al área analítica ni al dashboard público.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with s2:
        st.markdown("""
        <div class="sec-step-card" style="border:1px solid rgba(245,158,11,0.38); border-top:4px solid #f59e0b;">
            <div style="font-size:0.74rem; font-weight:800; color:#fde68a; font-family:'JetBrains Mono',monospace;">CAPA 2 · VISTA PROTEGIDA (RE2)</div>
            <h4 style="font-family:'Outfit',sans-serif; color:#ffffff; margin:6px 0;">⚙️ Enmascaramiento RegEx</h4>
            <p style="color:#cbd5e1; font-size:0.88rem; margin:0; line-height:1.5;">
                Aplica <code>regexp_replace</code> en <code>v_datos_anonimizados</code> ocultando usuario de correo, prefijo telefónico y medidor.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with s3:
        st.markdown("""
        <div class="sec-step-card" style="border:1px solid rgba(16,185,129,0.38); border-top:4px solid #10b981;">
            <div style="font-size:0.74rem; font-weight:800; color:#6ee7b7; font-family:'JetBrains Mono',monospace;">CAPA 3 · CAPA ANALÍTICA (U2–U6)</div>
            <h4 style="font-family:'Outfit',sans-serif; color:#ffffff; margin:6px 0;">✅ Minimización de Datos</h4>
            <p style="color:#cbd5e1; font-size:0.88rem; margin:0; line-height:1.5;">
                Solo viajan <code>SOL-001</code> a <code>SOL-150</code> y variables energéticas hacia las pruebas estadísticas y K-Means.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="section-header" style="font-size:1.22rem;">🧪 Probador Interactivo: Observa Cómo se Filtran los Datos al Ingresar</div>', unsafe_allow_html=True)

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
            <div style="font-size:0.76rem; color:#6ee7b7; font-weight:800; letter-spacing:0.6px; text-transform:uppercase; margin-bottom:10px;">
                🛡️ Salida Filtrada en Tiempo Real (v_datos_anonimizados → Capa Analítica)
            </div>
            <div class="sec-row">
                <span style="color:#94a3b8;">clave_seudonima</span>
                <span style="color:#fde68a; font-weight:800;">SOL-151 (ID Interno)</span>
            </div>
            <div class="sec-row">
                <span style="color:#94a3b8;">titular_protegido</span>
                <span style="color:#6ee7b7; font-weight:800;">{nom_mask}</span>
            </div>
            <div class="sec-row">
                <span style="color:#94a3b8;">email_protegido (RE2)</span>
                <span style="color:#7dd3fc; font-weight:800;">{email_mask}</span>
            </div>
            <div class="sec-row">
                <span style="color:#94a3b8;">telefono_protegido (RE2)</span>
                <span style="color:#e2e8f0; font-weight:800;">{tel_mask}</span>
            </div>
            <div class="sec-row">
                <span style="color:#94a3b8;">medidor_protegido (RE2)</span>
                <span style="color:#fcd34d; font-weight:800;">{med_mask}</span>
            </div>
            <div style="font-size:0.80rem; color:#a7f3d0; margin-top:10px;">
                ✅ <b>Reglas RE2 aplicadas:</b> <code>^(.{{2}}).*(@.*)$</code> y <code>.*(.{{4}})$</code> — Ningún dato personal sin cifrar llega a los modelos de U2–U6.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="section-header" style="font-size:1.22rem;">🔄 Comparativa en las 150 Viviendas: Antes (CRM Crudo Ficticio) vs. Después (Vista Anonimizada)</div>', unsafe_allow_html=True)

    c_raw_u1, c_sec_u1 = st.columns(2)
    with c_raw_u1:
        render_table_header("🚨 ANTES: Capa Cruda Simulada (PII Expuesta)", "Solo uso interno CRM")
        styled_raw_u1 = (
            df_pii_crudo.head(15).style
            .set_properties(subset=['id_vivienda'], **{'background-color': '#0e1a30', 'color': '#7dd3fc', 'font-weight': '800'})
            .set_properties(subset=['titular_crm', 'email_real', 'telefono_real', 'medidor_cfe'], **{'background-color': '#3f1224', 'color': '#fda4af', 'font-weight': '700'})
            .set_properties(subset=['ciudad'], **{'background-color': '#0b1324', 'color': '#cbd5e1'})
        )
        st.dataframe(styled_raw_u1, use_container_width=True, hide_index=True, height=340)

    with c_sec_u1:
        render_table_header("🛡️ DESPUÉS: Vista v_datos_anonimizados (RE2)", "150 registros protegidos")
        styled_sec_u1 = (
            df_pii_protegido.head(15).style
            .set_properties(subset=['id_vivienda'], **{'background-color': '#0e1a30', 'color': '#7dd3fc', 'font-weight': '800'})
            .set_properties(subset=['titular_protegido', 'email_protegido', 'telefono_protegido', 'medidor_protegido'], **{'background-color': '#0b3b30', 'color': '#6ee7b7', 'font-weight': '800'})
            .set_properties(subset=['ciudad'], **{'background-color': '#0b1324', 'color': '#cbd5e1'})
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
    st.markdown('<div class="section-header">📊 Diagnóstico de Calidad, Limpieza y Distribución</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="tab-banner banner-amber">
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
        .set_properties(subset=['Métrica'], **{'background-color': '#0e1a30', 'color': '#e2e8f0', 'font-weight': '800'})
        .set_properties(subset=['Antes (Crudo)'], **{'background-color': '#3f1224', 'color': '#fda4af', 'font-weight': '800'})
        .set_properties(subset=['Después (Limpio)'], **{'background-color': '#0b3b30', 'color': '#6ee7b7', 'font-weight': '800'})
    )

    c_tab, c_hist = st.columns([1.05, 1.4])
    with c_tab:
        render_table_header("📋 Comparativa Numérica", "Crudo vs. Limpio")
        st.dataframe(styled_comp, use_container_width=True, hide_index=True, height=265)

    with c_hist:
        fig_h, ax_h = plt.subplots(figsize=(7, 3.8))
        sns.histplot(df_filtrado['kwh_generados_dia'], bins=16, kde=True, color='#f59e0b', edgecolor='#08101f', alpha=0.86, ax=ax_h)
        # Degradado solar coherente (azul cielo -> ámbar dorado)
        cmap_solar = plt.cm.YlOrBr
        barras = [p for p in ax_h.patches]
        for idx, barra in enumerate(barras):
            frac = 0.25 + 0.55 * (idx / max(len(barras) - 1, 1))
            barra.set_facecolor(cmap_solar(frac))
        if ax_h.lines:
            ax_h.lines[0].set_color('#38bdf8')
            ax_h.lines[0].set_linewidth(2.6)
        m_f = df_filtrado['kwh_generados_dia'].mean()
        med_f = df_filtrado['kwh_generados_dia'].median()
        ax_h.axvline(m_f, color='#f43f5e', linestyle='--', linewidth=2.3, label=f'Media ({m_f:.1f})')
        ax_h.axvline(med_f, color='#10b981', linestyle='-', linewidth=2.3, label=f'Mediana ({med_f:.1f})')
        estilizar_grafica(fig_h, ax_h, "Histograma de Generación Limpia (Filtrado)", "kWh por día", "Frecuencia", "#fde68a")
        ax_h.legend(facecolor='#0f1b31', edgecolor='#334155', labelcolor='#f8fafc')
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
            boxprops=dict(edgecolor='#fda4af', linewidth=1.7),
            medianprops=dict(color='#fef08a', linewidth=2.4),
            whiskerprops=dict(color='#fda4af', linewidth=1.5),
            capprops=dict(color='#fda4af', linewidth=1.5),
            flierprops=dict(marker='D', markerfacecolor='#fbbf24', markeredgecolor='#f43f5e', markersize=8.5),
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
            palette={'Seca': '#f59e0b', 'Lluvias': '#38bdf8'},
            legend=False,
            width=0.44,
            medianprops=dict(color='#ffffff', linewidth=2.4),
            whiskerprops=dict(color='#cbd5e1', linewidth=1.5),
            capprops=dict(color='#cbd5e1', linewidth=1.5),
            ax=ax2
        )
        estilizar_grafica(fig2, ax2, "DESPUÉS: Comparación por Temporada", "Temporada", "kWh por día", "#7dd3fc")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

# ----------------------------------------------------------
# PESTAÑA 3: ANÁLISIS INFERENCIAL (U4)
# ----------------------------------------------------------
with tab2:
    st.markdown('<div class="section-header">⚡ Prueba t de Student y Regresión Lineal Simple</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="tab-banner banner-sky">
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
        sig_txt = f"✅ t = {t_stat:.2f} · p < 0.05" if p_val < 0.05 else f"⚠️ t = {t_stat:.2f} · p ≥ 0.05"
        render_kpi("Valor p (Prueba t)", formatear_p(p_val), sig_txt, "🔬", "kpi-sky")
    with i3:
        render_kpi("Pearson (r)", f"{reg_global.rvalue:.3f}", "📈 Correlación positiva fuerte", "⚡", "kpi-amber")
    with i4:
        render_kpi("Explicación (R²)", f"{reg_global.rvalue**2 * 100:.1f}%", f"+{reg_global.slope:.2f} kWh por hora solar", "🎯", "kpi-sky")

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
        <div class="diag-card diag-green">
            ✅ <b>Prueba t confirmada (t = {t_stat:.2f}, p = {formatear_p(p_val)}):</b> Los paneles limpios generan entre <b>{ic_inf:.2f} y {ic_sup:.2f} kWh/día</b> extra (IC 95%).<br>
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
            📐 <b>Ecuación OLS:</b> <code style="color:#fde68a;">kWh = {reg_global.intercept:.2f} + {reg_global.slope:.2f} × Horas_Sol</code><br>
            <span style="color:#bae6fd; font-size:0.84rem;">⭐ Tu Simulación ({horas_sim:.2f} hrs → {kwh_est:.2f} kWh) marcada con la estrella dorada.</span>
        </div>
        """, unsafe_allow_html=True)
        fig4, ax4 = plt.subplots(figsize=(6, 4.2))
        ax4.scatter(
            df_filtrado['horas_sol_dia'],
            df_filtrado['kwh_generados_dia'],
            color='#38bdf8',
            s=56,
            alpha=0.80,
            edgecolor='#08101f',
            linewidth=0.7,
            label='Viviendas monitoreadas'
        )
        x_line = np.linspace(df_limpio['horas_sol_dia'].min(), df_limpio['horas_sol_dia'].max(), 100)
        y_line = reg_global.intercept + reg_global.slope * x_line
        ax4.plot(x_line, y_line, color='#f59e0b', linewidth=6, alpha=0.22)
        ax4.plot(x_line, y_line, color='#fbbf24', linewidth=2.6, label='Recta OLS (U4)')
        ax4.scatter([horas_sim], [kwh_est], color='#fbbf24', alpha=0.35, s=620, zorder=5)
        ax4.scatter([horas_sim], [kwh_est], color='#ffffff', edgecolor='#f59e0b', linewidth=1.8, s=280, marker='*', zorder=6,
                    label=f'⭐ Simulación ({horas_sim:.2f}h → {kwh_est:.1f} kWh)')
        estilizar_grafica(fig4, ax4, "Regresión Lineal + Proyección en Vivo", "Horas de sol al día", "kWh por día", "#7dd3fc")
        ax4.legend(facecolor='#0f1b31', edgecolor='#334155', labelcolor='#f8fafc', loc='upper left')
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)

    st.markdown("""
    <div class="tab-banner banner-amber" style="margin-top: 12px;">
        ⚠️ <b>Limitación estadística:</b> Aunque existe una correlación positiva fuerte, <b>correlación no implica causalidad absoluta</b>.
        Factores externos no incluidos en este dataset (inclinación del techo, sombras de árboles, temperatura ambiente o antigüedad del panel) también influyen.
    </div>
    """, unsafe_allow_html=True)

# ----------------------------------------------------------
# PESTAÑA 4: SEGMENTACIÓN K-MEANS COMPLETA (PASOS 1 A 6 · U5)
# ----------------------------------------------------------
with tab3:
    st.markdown(f'<div class="section-header">🎯 Segmentación Inteligente con K-Means (k = {mejor_k})</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="tab-banner banner-sky">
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
                s=66,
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
            ax_pre.legend(facecolor='#0f1b31', edgecolor='#334155', labelcolor='#f8fafc', loc='upper left')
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
                .set_properties(subset=['Variable'], **{'background-color': '#0e1a30', 'color': '#fde68a', 'font-weight': '800'})
                .set_properties(subset=['Media Orig.', 'Desv. Orig.'], **{'background-color': '#0f243d', 'color': '#bae6fd', 'font-weight': '700'})
                .set_properties(subset=['Media Z', 'Desv. Z'], **{'background-color': '#0b3b30', 'color': '#6ee7b7', 'font-weight': '800'})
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

    # Colores semánticos claros: Coral (Bajo), Esmeralda (Alto), Ámbar (Moderado)
    paleta_dict = {}
    colores_extra = ['#38bdf8', '#fbbf24', '#a78bfa']
    idx_extra = 0
    for nombre in nombres_seg:
        if "Alto" in nombre:
            paleta_dict[nombre] = '#10b981'
        elif "Bajo" in nombre:
            paleta_dict[nombre] = '#f43f5e'
        elif "Moderado" in nombre:
            paleta_dict[nombre] = '#f59e0b'
        else:
            paleta_dict[nombre] = colores_extra[idx_extra % len(colores_extra)]
            idx_extra += 1

    k_col1, k_col2 = st.columns(2)
    with k_col1:
        fig5, ax5 = plt.subplots(figsize=(6, 4.3))
        ax5.fill_between(rango_k, siluetas, color='#38bdf8', alpha=0.14)
        ax5.plot(rango_k, siluetas, marker='o', color='#38bdf8', linewidth=2.6, markersize=9, markerfacecolor='#08101f', markeredgewidth=2.4)
        ax5.axvline(mejor_k, color='#fbbf24', linestyle='--', linewidth=2.2, label=f'Óptimo: k = {mejor_k} ({max(siluetas):.3f})')
        ax5.scatter([mejor_k], [max(siluetas)], color='#fbbf24', edgecolor='#08101f', s=170, zorder=6)
        for k_val, s_val in zip(rango_k, siluetas):
            ax5.annotate(f"{s_val:.3f}", (k_val, s_val), textcoords="offset points", xytext=(0, 10),
                         ha='center', color='#f8fafc', fontsize=8.5, fontweight='bold')
        ax5.set_ylim(min(siluetas) - 0.06, max(siluetas) + 0.08)
        estilizar_grafica(fig5, ax5, "Paso 3: Evaluación de k (Coeficiente de Silueta)", "Número de clústeres (k)", "Coeficiente de Silueta", "#7dd3fc")
        ax5.legend(facecolor='#0f1b31', edgecolor='#334155', labelcolor='#f8fafc')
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
            s=86,
            alpha=0.88,
            edgecolor='#08101f',
            linewidth=0.8,
            ax=ax6
        )
        ax6.scatter(
            df_centroides['Centroide_Horas_Sol'],
            df_centroides['Centroide_kWh_Dia'],
            color='#38bdf8',
            alpha=0.25,
            s=620,
            zorder=5
        )
        ax6.scatter(
            df_centroides['Centroide_Horas_Sol'],
            df_centroides['Centroide_kWh_Dia'],
            color='#ffffff',
            edgecolor='#08101f',
            linewidth=2.0,
            s=220,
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
                bbox=dict(boxstyle='round,pad=0.22', facecolor='#0f1b31', edgecolor='#38bdf8', alpha=0.95),
                zorder=8
            )

        ax6.scatter([horas_sim], [kwh_est], color='#fbbf24', alpha=0.35, s=620, zorder=6)
        ax6.scatter([horas_sim], [kwh_est], color='#ffffff', edgecolor='#f59e0b', linewidth=1.8, s=290, marker='*', zorder=7,
                    label='⭐ Tu Simulación')

        estilizar_grafica(fig6, ax6, f"Paso 6: Mapa de Segmentos y Centroides (k={mejor_k})", "Horas de sol al día", "kWh por día", "#fde68a")
        ax6.legend(title="Perfil y Referencias", facecolor='#0f1b31', edgecolor='#334155', labelcolor='#f8fafc', title_fontsize=8.5, fontsize=7.8, loc='upper left')
        plt.tight_layout()
        st.pyplot(fig6)
        plt.close(fig6)

    st.write("")
    st.markdown('<div class="section-header" style="font-size:1.22rem;">📊 Paso 5: Perfilamiento de Negocio (Promedios Reales)</div>', unsafe_allow_html=True)
    resumen = df_limpio.groupby(['cluster', 'segmento']).agg(
        Viviendas=('id_vivienda', 'count'),
        Horas_Sol_Prom=('horas_sol_dia', 'mean'),
        kWh_Prom=('kwh_generados_dia', 'mean'),
        Ahorro_Mensual_MXN=('ahorro_mensual_mxn', 'mean')
    ).round(2).sort_values('kWh_Prom').reset_index()

    seg_cols = st.columns(len(resumen))
    for idx, row in resumen.iterrows():
        if "Alto" in row['segmento']:
            bord, col_txt, accion = "#10b981", "#6ee7b7", "🌟 Acción: Plan referidos / baterías"
        elif "Moderado" in row['segmento']:
            bord, col_txt, accion = "#f59e0b", "#fde68a", "🛠️ Acción: Limpieza semestral"
        else:
            bord, col_txt, accion = "#f43f5e", "#fda4af", "🚨 Acción: Mantenimiento prioritario"
        with seg_cols[idx]:
            st.markdown(f"""
            <div class="seg-card" style="border:1px solid rgba(148,163,184,0.22); border-left:6px solid {bord};">
                <div style="font-size:0.78rem; font-weight:800; color:{col_txt}; text-transform:uppercase;">
                    Clúster C{int(row['cluster'])} · {row['segmento']}
                </div>
                <div style="font-family:'Outfit',sans-serif; font-size:1.70rem; font-weight:900; color:#ffffff; margin:6px 0;">
                    {int(row['Viviendas'])} viviendas · {row['kWh_Prom']:.2f} kWh/día
                </div>
                <div style="font-size:0.86rem; color:#cbd5e1;">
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
        <div class="rec-card" style="border-top: 5px solid #f43f5e;">
            <span class="rec-badge" style="background:rgba(244,63,94,0.16); color:#fda4af; border:1px solid rgba(244,63,94,0.45);">01 · IMPACTO INMEDIATO</span>
            <h4 style="color: #fda4af;">🚨 Prioridad Alta (Bajo Rendimiento)</h4>
            <p>Enviar cuadrilla técnica de <b>mantenimiento preventivo urgente</b> para lavado de paneles, poda de sombras y revisión de inversores en este segmento.</p>
        </div>
        """, unsafe_allow_html=True)
    with r2:
        st.markdown("""
        <div class="rec-card" style="border-top: 5px solid #f59e0b;">
            <span class="rec-badge" style="background:rgba(245,158,11,0.16); color:#fde68a; border:1px solid rgba(245,158,11,0.45);">02 · MÁXIMO RETORNO</span>
            <h4 style="color: #fde68a;">🛠️ Campaña Pre-Temporada Seca</h4>
            <p>La prueba <i>t</i> confirmó un incremento significativo por limpieza. Agendar mantenimientos masivos justo antes de la <b>temporada Seca</b> maximiza el ahorro.</p>
        </div>
        """, unsafe_allow_html=True)
    with r3:
        st.markdown("""
        <div class="rec-card" style="border-top: 5px solid #10b981;">
            <span class="rec-badge" style="background:rgba(16,185,129,0.16); color:#6ee7b7; border:1px solid rgba(16,185,129,0.45);">03 · FIDELIZACIÓN</span>
            <h4 style="color: #6ee7b7;">🔋 Retención (Alto Rendimiento)</h4>
            <p>No requieren visita inmediata. Ofrecer <b>programas de referidos o expansión de baterías</b> para almacenar excedentes y alertas automáticas vía Tukey.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown(f'<div class="section-header">📂 Base de Datos Completa ({len(df_filtrado)} viviendas · Semilla {semilla_activa} + ⭐ 1 Simulación)</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="legend-strip">
        <span class="legend-chip" style="background:#3f2806; color:#fef08a; border-color:#fbbf24;">⭐ Fila Dorada: Simulación en Vivo</span>
        <span class="legend-chip" style="background:#362107; color:#fcd34d; border-color:#f59e0b;">☀️ Seca</span>
        <span class="legend-chip" style="background:#0c2a42; color:#7dd3fc; border-color:#38bdf8;">🌧️ Lluvias</span>
        <span class="legend-chip" style="background:#0b3b30; color:#6ee7b7; border-color:#10b981;">✅ Mant. Sí / Alto Rendimiento</span>
        <span class="legend-chip" style="background:#3f1224; color:#fda4af; border-color:#f43f5e;">🚨 Mant. No / Prioridad</span>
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
    ☀️ <b style="color:#fde68a;">Solar Analytics</b> · Proyecto Final INC-2505 Análisis y Exploración de Datos (Semilla {semilla_activa}) ·
    Elaborado por <b style="color:#7dd3fc;">Yair Gustavo Tapia Vazquez (23680100)</b>
</div>
""", unsafe_allow_html=True)
