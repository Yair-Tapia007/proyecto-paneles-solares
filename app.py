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
# 1. CONFIGURACIÓN Y DISEÑO CSS (SOLAR CYBER-GLASS)
# ==========================================================
st.set_page_config(
    page_title="Solar Analytics · Eficiencia y Ahorro",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap');

    /* Tipografía global */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Fondo principal atmosférico con auroras y cuadrícula tech */
    .stApp {
        background-color: #030712;
        background-image:
            radial-gradient(circle at 12% 8%, rgba(245, 158, 11, 0.22) 0%, transparent 36%),
            radial-gradient(circle at 88% 12%, rgba(56, 189, 248, 0.22) 0%, transparent 38%),
            radial-gradient(circle at 52% 85%, rgba(168, 85, 247, 0.16) 0%, transparent 45%),
            radial-gradient(circle at 15% 75%, rgba(16, 185, 129, 0.12) 0%, transparent 35%),
            linear-gradient(rgba(148, 163, 184, 0.04) 1px, transparent 1px),
            linear-gradient(90deg, rgba(148, 163, 184, 0.04) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 100% 100%, 100% 100%, 42px 42px, 42px 42px;
        background-attachment: fixed;
        color: #f8fafc;
    }

    /* Ocultar decoración superior por defecto */
    header[data-testid="stHeader"] {
        background: rgba(3, 7, 18, 0.55);
        backdrop-filter: blur(12px);
    }

    /* Barra lateral futurista */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(10, 18, 38, 0.96) 0%, rgba(5, 9, 20, 0.98) 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.30);
        box-shadow: 6px 0 32px rgba(0, 0, 0, 0.55);
    }
    section[data-testid="stSidebar"] h2 {
        font-family: 'Space Grotesk', sans-serif;
        background: linear-gradient(90deg, #fde047, #38bdf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 1.25rem !important;
        letter-spacing: 0.3px;
    }

    /* Animación sutil de gradiente */
    @keyframes gradientFlow {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes pulseGlow {
        0%, 100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.7); }
        50% { box-shadow: 0 0 0 7px rgba(52, 211, 153, 0); }
    }

    /* Encabezado Hero Premium */
    .hero-container {
        position: relative;
        overflow: hidden;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.88) 0%, rgba(23, 37, 84, 0.78) 52%, rgba(30, 27, 75, 0.85) 100%);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(251, 191, 36, 0.35);
        border-radius: 24px;
        padding: 32px 38px;
        margin-bottom: 26px;
        box-shadow:
            0 0 45px rgba(245, 158, 11, 0.16),
            0 0 65px rgba(56, 189, 248, 0.12),
            0 18px 40px rgba(0, 0, 0, 0.55);
    }
    .hero-container::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 5px;
        background: linear-gradient(90deg, #fbbf24, #f97316, #ec4899, #a855f7, #38bdf8, #34d399, #fbbf24);
        background-size: 300% 100%;
        animation: gradientFlow 7s ease infinite;
    }
    .hero-top-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 10px;
        margin-bottom: 16px;
    }
    .pill {
        background: rgba(251, 191, 36, 0.15);
        color: #fde047;
        border: 1px solid rgba(251, 191, 36, 0.55);
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 0.6px;
        text-transform: uppercase;
        box-shadow: 0 0 12px rgba(251, 191, 36, 0.18);
    }
    .pill-blue {
        background: rgba(56, 189, 248, 0.15);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.55);
        box-shadow: 0 0 12px rgba(56, 189, 248, 0.18);
    }
    .pill-green {
        background: rgba(16, 185, 129, 0.16);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.55);
        box-shadow: 0 0 12px rgba(16, 185, 129, 0.2);
        display: inline-flex;
        align-items: center;
        gap: 7px;
    }
    .live-dot {
        width: 8px;
        height: 8px;
        background-color: #34d399;
        border-radius: 50%;
        display: inline-block;
        animation: pulseGlow 2s infinite;
    }
    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        background: linear-gradient(95deg, #fef08a 0%, #fb923c 35%, #f472b6 65%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.65rem;
        font-weight: 700;
        margin: 0 0 14px 0;
        line-height: 1.12;
        letter-spacing: -0.6px;
    }
    .hero-desc {
        color: #e2e8f0;
        font-size: 1.03rem;
        margin: 0 0 18px 0;
        line-height: 1.6;
        background: rgba(2, 6, 23, 0.45);
        border-left: 3px solid #38bdf8;
        padding: 12px 16px;
        border-radius: 0 12px 12px 0;
    }
    .author-badge {
        display: inline-flex;
        align-items: center;
        gap: 10px;
        background: linear-gradient(90deg, rgba(168, 85, 247, 0.22), rgba(56, 189, 248, 0.22));
        border: 1px solid rgba(192, 132, 252, 0.5);
        padding: 7px 16px;
        border-radius: 12px;
        color: #f8fafc;
        font-size: 0.88rem;
        font-weight: 700;
        letter-spacing: 0.3px;
    }

    /* Tarjetas KPI multicolor con glassmorphism y hover */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.88), rgba(9, 14, 28, 0.96));
        backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-top: 4px solid #38bdf8;
        padding: 20px 22px;
        border-radius: 18px;
        box-shadow: 0 10px 26px rgba(0, 0, 0, 0.42);
        transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-4px);
    }

    /* Colores individuales para las 4 columnas de KPIs */
    div[data-testid="column"]:nth-of-type(1) div[data-testid="stMetric"] {
        border-top-color: #38bdf8;
        background: linear-gradient(145deg, rgba(14, 116, 144, 0.24), rgba(15, 23, 42, 0.94));
        box-shadow: 0 0 22px rgba(56, 189, 248, 0.14), 0 10px 24px rgba(0, 0, 0, 0.4);
    }
    div[data-testid="column"]:nth-of-type(2) div[data-testid="stMetric"] {
        border-top-color: #fbbf24;
        background: linear-gradient(145deg, rgba(180, 83, 9, 0.25), rgba(15, 23, 42, 0.94));
        box-shadow: 0 0 22px rgba(251, 191, 36, 0.15), 0 10px 24px rgba(0, 0, 0, 0.4);
    }
    div[data-testid="column"]:nth-of-type(3) div[data-testid="stMetric"] {
        border-top-color: #c084fc;
        background: linear-gradient(145deg, rgba(126, 34, 206, 0.25), rgba(15, 23, 42, 0.94));
        box-shadow: 0 0 22px rgba(192, 132, 252, 0.15), 0 10px 24px rgba(0, 0, 0, 0.4);
    }
    div[data-testid="column"]:nth-of-type(4) div[data-testid="stMetric"] {
        border-top-color: #34d399;
        background: linear-gradient(145deg, rgba(4, 120, 87, 0.26), rgba(15, 23, 42, 0.94));
        box-shadow: 0 0 22px rgba(52, 211, 153, 0.15), 0 10px 24px rgba(0, 0, 0, 0.4);
    }

    div[data-testid="stMetricLabel"] {
        color: #cbd5e1 !important;
        font-size: 0.78rem !important;
        font-weight: 800 !important;
        text-transform: uppercase;
        letter-spacing: 0.9px;
    }
    div[data-testid="stMetricValue"] {
        font-family: 'Space Grotesk', sans-serif !important;
        color: #ffffff !important;
        font-size: 2.0rem !important;
        font-weight: 700 !important;
        text-shadow: 0 2px 12px rgba(255, 255, 255, 0.14);
    }

    /* Pestañas estilo barra neón flotante */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: rgba(15, 23, 42, 0.85);
        backdrop-filter: blur(12px);
        padding: 9px;
        border-radius: 16px;
        border: 1px solid rgba(56, 189, 248, 0.28);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.38);
        margin-bottom: 22px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(30, 41, 59, 0.45);
        color: #cbd5e1;
        border-radius: 12px;
        padding: 12px 20px;
        font-weight: 700;
        border: 1px solid rgba(148, 163, 184, 0.12);
        transition: all 0.25s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: rgba(56, 189, 248, 0.16);
        color: #ffffff;
        border-color: rgba(56, 189, 248, 0.45);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(95deg, #fbbf24 0%, #f97316 55%, #ec4899 100%) !important;
        color: #030712 !important;
        font-weight: 900 !important;
        border: none !important;
        box-shadow: 0 0 22px rgba(249, 115, 22, 0.5) !important;
    }

    /* Tarjetas de narrativa (Glassmorphism) */
    .glass-card {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.88), rgba(30, 41, 59, 0.72));
        backdrop-filter: blur(12px);
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-left: 5px solid #38bdf8;
        border-radius: 16px;
        padding: 18px 24px;
        margin-bottom: 20px;
        color: #e2e8f0;
        font-size: 0.96rem;
        line-height: 1.65;
        box-shadow: 0 8px 26px rgba(0, 0, 0, 0.32);
    }

    /* Caja holográfica del simulador en Sidebar */
    .sim-box {
        background: linear-gradient(145deg, rgba(245, 158, 11, 0.22) 0%, rgba(236, 72, 153, 0.14) 45%, rgba(15, 23, 42, 0.96) 100%);
        border: 1px solid rgba(251, 191, 36, 0.65);
        border-radius: 18px;
        padding: 18px;
        margin-top: 10px;
        margin-bottom: 16px;
        box-shadow: 0 0 28px rgba(251, 191, 36, 0.18), inset 0 0 18px rgba(251, 191, 36, 0.08);
    }

    /* Tarjetas de recomendación estratégicas */
    .rec-card {
        background: linear-gradient(160deg, rgba(23, 32, 56, 0.92) 0%, rgba(9, 14, 28, 0.96) 100%);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 18px;
        padding: 24px;
        height: 100%;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    .rec-card:hover {
        transform: translateY(-4px);
    }
    .rec-card h4 {
        font-family: 'Space Grotesk', sans-serif;
        margin: 0 0 12px 0;
        font-size: 1.12rem;
        font-weight: 700;
    }
    .rec-card p {
        color: #cbd5e1;
        font-size: 0.93rem;
        line-height: 1.6;
        margin: 0;
    }

    /* Encabezados de sección con degradado luminoso */
    .section-header {
        font-family: 'Space Grotesk', sans-serif;
        background: linear-gradient(90deg, #fef08a 0%, #38bdf8 60%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 1.48rem;
        font-weight: 700;
        border-bottom: 2px solid rgba(56, 189, 248, 0.30);
        padding-bottom: 10px;
        margin: 6px 0 20px 0;
        letter-spacing: -0.2px;
    }

    /* Contenedor visual para gráficas */
    div[data-testid="stImage"], div[data-testid="stPyplot"] {
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid rgba(56, 189, 248, 0.24);
        box-shadow: 0 12px 28px rgba(0, 0, 0, 0.45);
    }

    /* Botón de descarga degradado vibrante */
    div.stDownloadButton > button {
        background: linear-gradient(95deg, #fbbf24 0%, #f97316 55%, #ec4899 100%) !important;
        color: #030712 !important;
        font-weight: 900 !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 26px !important;
        font-size: 0.95rem !important;
        box-shadow: 0 0 24px rgba(249, 115, 22, 0.42) !important;
        transition: all 0.25s ease !important;
    }
    div.stDownloadButton > button:hover {
        transform: translateY(-2px) scale(1.01);
        box-shadow: 0 0 32px rgba(236, 72, 153, 0.55) !important;
    }

    /* Scrollbar estilizado */
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: #030712; }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #fbbf24, #38bdf8);
        border-radius: 999px;
    }
</style>
""", unsafe_allow_html=True)

def estilizar_grafica(fig, ax, titulo, xlabel="", ylabel="", accent="#38bdf8"):
    fig.set_dpi(120)
    fig.patch.set_facecolor('#0b1121')
    ax.set_facecolor('#060a14')
    ax.set_title(titulo, color='#fef08a', fontsize=11.5, fontweight='bold', pad=14)
    ax.set_xlabel(xlabel, color='#cbd5e1', fontsize=9.5, fontweight='semibold', labelpad=8)
    ax.set_ylabel(ylabel, color='#cbd5e1', fontsize=9.5, fontweight='semibold', labelpad=8)
    ax.tick_params(colors='#94a3b8', labelsize=9)
    ax.grid(color='#1e293b', linestyle='--', linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['bottom', 'left']:
        ax.spines[spine].set_color(accent)
        ax.spines[spine].set_alpha(0.55)
        ax.spines[spine].set_linewidth(1.2)

# ==========================================================
# 2. CARGA Y PROCESAMIENTO DE DATOS (U1, U3, U5)
# ==========================================================
@st.cache_data
def cargar_y_procesar_datos():
    np.random.seed(42)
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

    # Limpieza (U3)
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
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        siluetas.append(silhouette_score(X_cluster, km.fit_predict(X_cluster)))

    mejor_k = rango_k[np.argmax(siluetas)]
    km_final = KMeans(n_clusters=mejor_k, random_state=42, n_init=10)
    df_limpio['cluster'] = km_final.fit_predict(X_cluster)

    orden = df_limpio.groupby('cluster')['kwh_generados_dia'].mean().sort_values().index
    if mejor_k == 2:
        nombres = ['Bajo Rendimiento (Prioridad Mantenimiento)', 'Alto Rendimiento (Óptimo)']
    elif mejor_k == 3:
        nombres = ['Bajo Rendimiento (Sombra/Suciedad)', 'Rendimiento Moderado (Estándar)', 'Alto Rendimiento (Óptimo)']
    else:
        nombres = [f'Segmento {i+1}' for i in range(mejor_k)]

    mapa_nombres = dict(zip(orden, nombres))
    df_limpio['segmento'] = df_limpio['cluster'].map(mapa_nombres)
    return df_crudo, df_limpio, rango_k, siluetas, mejor_k, scaler, km_final, mapa_nombres

df_crudo, df_limpio, rango_k, siluetas, mejor_k, scaler, km_final, mapa_nombres = cargar_y_procesar_datos()

# ==========================================================
# 3. ENCABEZADO HERO
# ==========================================================
st.markdown("""
<div class="hero-container">
    <div class="hero-top-row">
        <span class="pill">⚡ INC-2505 · Análisis y Exploración de Datos</span>
        <span class="pill pill-blue">🏠 150 Viviendas Monitoreadas</span>
        <span class="pill pill-green"><span class="live-dot"></span> Dashboard Interactivo Activo</span>
    </div>
    <h1 class="hero-title">☀️ Eficiencia de Paneles Solares y Ahorro Eléctrico</h1>
    <p class="hero-desc">
        <b>Pregunta de decisión:</b> <i>¿Qué factores determinan la generación eléctrica diaria y cómo debemos
        segmentar a las viviendas para priorizar las rutas de mantenimiento preventivo?</i>
    </p>
    <div class="author-badge">
        👨‍💻 Yair Gustavo Tapia Vázquez &nbsp;|&nbsp; <span style="color:#fde047;">23680100</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================================
# 4. BARRA LATERAL INTERACTIVA (FILTROS + SIMULADOR)
# ==========================================================
st.sidebar.markdown("## 🎛️ Filtros de Base de Datos")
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
    step=0.1
)

df_filtrado = df_limpio[
    (df_limpio['temporada'].isin(filtro_temp)) &
    (df_limpio['mantenimiento_reciente'].isin(filtro_mant)) &
    (df_limpio['horas_sol_dia'] >= rango_sol[0]) &
    (df_limpio['horas_sol_dia'] <= rango_sol[1])
]

st.sidebar.divider()
st.sidebar.markdown("## ⚡ Simulador Predictivo")
st.sidebar.caption("Proyecta una vivienda nueva en U4, U5 y al inicio de la tabla (U6).")

reg_global = stats.linregress(df_limpio['horas_sol_dia'], df_limpio['kwh_generados_dia'])
horas_sim = st.sidebar.slider("Horas de radiación solar (Simulación):", min_value=2.0, max_value=10.0, value=7.5, step=0.25)

kwh_est = round(reg_global.intercept + reg_global.slope * horas_sim, 2)
ahorro_est = round(kwh_est * 30 * 3.5, 2)

sim_scaled = scaler.transform(pd.DataFrame(
    [[horas_sim, kwh_est, ahorro_est]],
    columns=['horas_sol_dia', 'kwh_generados_dia', 'ahorro_mensual_mxn']
))
sim_cluster = km_final.predict(sim_scaled[:, :2])[0]
sim_segmento = mapa_nombres[sim_cluster]

st.sidebar.markdown(f"""
<div class="sim-box">
    <div style="display:flex; align-items:center; gap:8px; font-size:0.75rem; color:#fde047; font-weight:800; text-transform:uppercase; letter-spacing:0.7px;">
        <span class="live-dot"></span> ⭐ Vivienda Simulada
    </div>
    <div style="font-family:'Space Grotesk', sans-serif; font-size:1.85rem; font-weight:700; color:#ffffff; margin:6px 0 2px 0;">
        {kwh_est:.2f} <span style="font-size:0.95rem; color:#fde047;">kWh/día</span>
    </div>
    <div style="font-size:1.05rem; color:#34d399; font-weight:800;">💰 ${ahorro_est:,.2f} MXN / mes</div>
    <hr style="border-color:rgba(255,255,255,0.14); margin:12px 0;">
    <div style="font-size:0.74rem; color:#cbd5e1; text-transform:uppercase; letter-spacing:0.5px;">Perfil K-Means asignado:</div>
    <div style="font-size:0.9rem; color:#7dd3fc; font-weight:800; margin-top:3px;">{sim_segmento}</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.info("🔒 **Ética y Privacidad (U1):** Datos 100% anonimizados (`SOL-001` a `SOL-150`) sin direcciones ni medidores reales.")

# ==========================================================
# 5. KPIs PRINCIPALES
# ==========================================================
if df_filtrado.empty:
    st.warning("⚠️ Ninguna vivienda cumple con los filtros seleccionados. Ajusta los controles de la barra lateral.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("🏠 Viviendas Filtradas", f"{len(df_filtrado)} / 150")
k2.metric("⚡ Generación Promedio", f"{df_filtrado['kwh_generados_dia'].mean():.2f} kWh/día")
k3.metric("📊 Mediana Generación", f"{df_filtrado['kwh_generados_dia'].median():.2f} kWh/día")
k4.metric("💰 Ahorro Mensual Prom.", f"${df_filtrado['ahorro_mensual_mxn'].mean():,.0f} MXN")

st.write("")

# ==========================================================
# 6. PESTAÑAS DE STORYTELLING
# ==========================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 1. Exploración y Limpieza (U2-U3)",
    "📈 2. Análisis Inferencial (U4)",
    "🎯 3. Segmentación K-Means (U5)",
    "📋 4. Conclusiones y 150 Registros (U6)"
])

# ----------------------------------------------------------
# PESTAÑA 1: DESCRIPTIVA Y LIMPIEZA (U2-U3)
# ----------------------------------------------------------
with tab1:
    st.markdown('<div class="section-header">Diagnóstico de Calidad, Limpieza y Distribución</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="glass-card" style="border-left-color: #38bdf8;">
        <b>Resumen técnico:</b> Se detectaron <b>8 datos faltantes</b> y <b>3 anomalías extremas</b> con la
        <b>Regla de Tukey (IQR)</b> (-12.0, 85.0 y 92.5 kWh). Se aplicó <b>imputación por mediana</b> (robusta ante extremos),
        <b>capping</b> para contener los fallos de sensor sin eliminar viviendas y <b>estandarización Z-score</b> para el modelado.
    </div>
    """, unsafe_allow_html=True)

    comp_df = pd.DataFrame({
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
    }, index=['Datos Faltantes (NaN)', 'Media (kWh/día)', 'Mediana (kWh/día)', 'Desviación Estándar', 'Mínimo (kWh)', 'Máximo (kWh)'])

    c_tab, c_hist = st.columns([1, 1.45])
    with c_tab:
        st.markdown("**📋 Comparativa Numérica (Antes vs. Después)**")
        st.dataframe(comp_df, use_container_width=True, height=255)

    with c_hist:
        fig_h, ax_h = plt.subplots(figsize=(7, 3.6))
        sns.histplot(df_filtrado['kwh_generados_dia'], kde=True, color='#f59e0b', edgecolor='#060a14', alpha=0.85,
                     line_kws={'linewidth': 2.5}, ax=ax_h)
        m_f = df_filtrado['kwh_generados_dia'].mean()
        med_f = df_filtrado['kwh_generados_dia'].median()
        ax_h.axvline(m_f, color='#fb7185', linestyle='--', linewidth=2.3, label=f'Media ({m_f:.1f})')
        ax_h.axvline(med_f, color='#22d3ee', linestyle='-', linewidth=2.3, label=f'Mediana ({med_f:.1f})')
        estilizar_grafica(fig_h, ax_h, "Histograma de Generación Limpia (Filtrado)", "kWh por día", "Frecuencia", accent="#fbbf24")
        ax_h.legend(facecolor='#0f172a', edgecolor='#334155', labelcolor='#f8fafc')
        plt.tight_layout()
        st.pyplot(fig_h)
        plt.close(fig_h)

    st.write("")
    col_a, col_b = st.columns(2)
    with col_a:
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        sns.boxplot(y=df_crudo['kwh_generados_dia'], color='#fb7185', width=0.38,
                    boxprops=dict(edgecolor='#fecdd3', linewidth=1.3),
                    medianprops=dict(color='#fef08a', linewidth=2.2),
                    whiskerprops=dict(color='#fda4af'),
                    capprops=dict(color='#fda4af'),
                    flierprops=dict(marker='o', markerfacecolor='#fde047', markeredgecolor='#f43f5e', markersize=8), ax=ax1)
        estilizar_grafica(fig1, ax1, "ANTES: Datos Crudos (Outliers Visibles)", "", "kWh por día", accent="#fb7185")
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with col_b:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df_filtrado, x='temporada', y='kwh_generados_dia',
                    palette={'Seca': '#fbbf24', 'Lluvias': '#22d3ee'}, width=0.42,
                    medianprops=dict(color='#ffffff', linewidth=2.2), ax=ax2)
        estilizar_grafica(fig2, ax2, "DESPUÉS: Comparación por Temporada", "Temporada", "kWh por día", accent="#22d3ee")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

# ----------------------------------------------------------
# PESTAÑA 2: ANÁLISIS INFERENCIAL (U4)
# ----------------------------------------------------------
with tab2:
    st.markdown('<div class="section-header">Prueba t de Student y Regresión Lineal Simple</div>', unsafe_allow_html=True)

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
    i1.metric("Ganancia por Mantenimiento", f"+{dif:.2f} kWh/día")
    i2.metric("Valor p (Prueba t)", f"{p_val:.5f}")
    i3.metric("Correlación Pearson (r)", f"{reg_global.rvalue:.3f}")
    i4.metric("Explicación del Modelo (R²)", f"{reg_global.rvalue**2 * 100:.1f}%")

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.success(
            f"✅ **Prueba t confirmada:** Los paneles limpios generan entre **{ic_inf:.2f} y {ic_sup:.2f} kWh/día** "
            f"extra (IC 95%). Supuestos: Shapiro-Wilk p={p_norm_si:.3f} / {p_norm_no:.3f} | Levene p={p_levene:.3f}."
        )
        fig3, ax3 = plt.subplots(figsize=(6, 4.2))
        sns.boxplot(data=df_limpio, x='mantenimiento_reciente', y='kwh_generados_dia',
                    palette={'Si': '#34d399', 'No': '#fb7185'}, width=0.42,
                    medianprops=dict(color='#ffffff', linewidth=2.2), ax=ax3)
        estilizar_grafica(fig3, ax3, "Impacto del Mantenimiento Preventivo", "¿Mantenimiento reciente?", "kWh por día", accent="#34d399")
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

    with c2:
        st.info(
            f"📐 **Ecuación:** `kWh = {reg_global.intercept:.2f} + {reg_global.slope:.2f} × Horas_Sol`  \n"
            f"⭐ **Tu Simulación ({horas_sim:.2f} hrs → {kwh_est:.2f} kWh)** marcada con la estrella dorada."
        )
        fig4, ax4 = plt.subplots(figsize=(6, 4.2))
        sns.regplot(data=df_filtrado, x='horas_sol_dia', y='kwh_generados_dia',
                    scatter_kws={'color': '#22d3ee', 'alpha': 0.78, 's': 52, 'edgecolor': '#060a14', 'linewidth': 0.6},
                    line_kws={'color': '#f97316', 'linewidth': 2.6}, ax=ax4)
        ax4.scatter([horas_sim], [kwh_est], color='#fde047', edgecolor='#030712', s=340, marker='*', zorder=6,
                    label=f'⭐ Simulación ({horas_sim:.2f}h → {kwh_est:.1f} kWh)')
        estilizar_grafica(fig4, ax4, "Regresión Lineal + Proyección en Vivo", "Horas de sol al día", "kWh por día", accent="#f97316")
        ax4.legend(facecolor='#0f172a', edgecolor='#334155', labelcolor='#f8fafc', loc='upper left')
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)

    st.markdown("""
    <div class="glass-card" style="border-left-color: #fbbf24; margin-top: 14px;">
        ⚠️ <b>Limitación estadística:</b> Aunque existe una correlación positiva fuerte, <b>correlación no implica causalidad absoluta</b>.
        Factores externos no incluidos en este dataset (inclinación del techo, sombras de árboles, temperatura ambiente o antigüedad del panel) también influyen.
    </div>
    """, unsafe_allow_html=True)

# ----------------------------------------------------------
# PESTAÑA 3: SEGMENTACIÓN K-MEANS (U5)
# ----------------------------------------------------------
with tab3:
    st.markdown(f'<div class="section-header">Segmentación de Viviendas con K-Means (k = {mejor_k})</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="glass-card" style="border-left-color: #c084fc;">
        <b>Selección óptima de grupos:</b> Se evaluaron valores de <b>k = 2 hasta 6</b> sobre las variables estandarizadas (Z-score).
        El <b>Coeficiente de Silueta máximo ({max(siluetas):.3f})</b> se obtuvo en <b>k = {mejor_k}</b>. La <b>estrella dorada ⭐</b> muestra dónde cae tu vivienda simulada.
    </div>
    """, unsafe_allow_html=True)

    k_col1, k_col2 = st.columns(2)
    with k_col1:
        fig5, ax5 = plt.subplots(figsize=(6, 4.2))
        ax5.plot(rango_k, siluetas, marker='o', color='#22d3ee', linewidth=2.8, markersize=9,
                 markerfacecolor='#fde047', markeredgecolor='#22d3ee', markeredgewidth=2)
        ax5.fill_between(rango_k, siluetas, min(siluetas) * 0.92, color='#22d3ee', alpha=0.14)
        ax5.axvline(mejor_k, color='#f472b6', linestyle='--', linewidth=2.2, label=f'Óptimo: k = {mejor_k}')
        estilizar_grafica(fig5, ax5, "Evaluación de k (Coeficiente de Silueta)", "Número de clústeres (k)", "Coeficiente de Silueta", accent="#c084fc")
        ax5.legend(facecolor='#0f172a', edgecolor='#334155', labelcolor='#f8fafc')
        plt.tight_layout()
        st.pyplot(fig5)
        plt.close(fig5)

    with k_col2:
        fig6, ax6 = plt.subplots(figsize=(6, 4.2))
        colores_neon = ['#fb7185', '#34d399', '#fbbf24', '#38bdf8', '#c084fc']
        mapa_colores = dict(zip(mapa_nombres.values(), colores_neon[:mejor_k]))
        sns.scatterplot(data=df_filtrado, x='horas_sol_dia', y='kwh_generados_dia',
                        hue='segmento', palette=mapa_colores, s=90, alpha=0.92, edgecolor='#060a14', linewidth=0.8, ax=ax6)
        ax6.scatter([horas_sim], [kwh_est], color='#fde047', edgecolor='#030712', s=350, marker='*', zorder=6,
                    label='⭐ Tu Simulación')
        estilizar_grafica(fig6, ax6, f"Mapa de Segmentos (K-Means, k={mejor_k})", "Horas de sol al día", "kWh por día", accent="#34d399")
        ax6.legend(title="Perfil", facecolor='#0f172a', edgecolor='#334155', labelcolor='#f8fafc', title_fontsize=9, fontsize=8)
        plt.tight_layout()
        st.pyplot(fig6)
        plt.close(fig6)

    st.write("")
    st.markdown("**📊 Perfil Promedio Real por Segmento**")
    resumen = df_limpio.groupby('segmento').agg(
        Viviendas=('id_vivienda', 'count'),
        Horas_Sol_Prom=('horas_sol_dia', 'mean'),
        kWh_Prom=('kwh_generados_dia', 'mean'),
        Ahorro_Mensual_MXN=('ahorro_mensual_mxn', 'mean')
    ).round(2).reset_index()

    st.dataframe(
        resumen,
        use_container_width=True,
        hide_index=True,
        column_config={
            "segmento": st.column_config.TextColumn("Segmento"),
            "Viviendas": st.column_config.NumberColumn("Viviendas", format="%d casas"),
            "Horas_Sol_Prom": st.column_config.NumberColumn("Sol Promedio", format="%.2f hrs"),
            "kWh_Prom": st.column_config.NumberColumn("Generación Prom.", format="%.2f kWh"),
            "Ahorro_Mensual_MXN": st.column_config.NumberColumn("Ahorro Mensual", format="$%,.2f MXN")
        }
    )

# ----------------------------------------------------------
# PESTAÑA 4: CONCLUSIONES Y 150 REGISTROS + SIMULACIÓN EN VIVO
# ----------------------------------------------------------
with tab4:
    st.markdown('<div class="section-header">Plan de Acción Estratégico para la Empresa</div>', unsafe_allow_html=True)

    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown("""
        <div class="rec-card" style="border-top: 4px solid #fb7185; background: linear-gradient(160deg, rgba(159, 18, 57, 0.25) 0%, rgba(9, 14, 28, 0.96) 100%); box-shadow: 0 0 24px rgba(244,63,94,0.18);">
            <h4 style="color: #fda4af;">🚨 1. Prioridad Alta (Bajo Rendimiento)</h4>
            <p>Enviar cuadrilla técnica de <b>mantenimiento preventivo urgente</b> para lavado de paneles, poda de sombras y revisión de inversores en este segmento.</p>
        </div>
        """, unsafe_allow_html=True)
    with r2:
        st.markdown("""
        <div class="rec-card" style="border-top: 4px solid #fbbf24; background: linear-gradient(160deg, rgba(180, 83, 9, 0.25) 0%, rgba(9, 14, 28, 0.96) 100%); box-shadow: 0 0 24px rgba(251,191,36,0.18);">
            <h4 style="color: #fde047;">🛠️ 2. Campaña Pre-Temporada Seca</h4>
            <p>La prueba <i>t</i> confirmó un incremento significativo por limpieza. Agendar mantenimientos masivos justo antes de la <b>temporada Seca</b> maximiza el ahorro.</p>
        </div>
        """, unsafe_allow_html=True)
    with r3:
        st.markdown("""
        <div class="rec-card" style="border-top: 4px solid #34d399; background: linear-gradient(160deg, rgba(6, 95, 70, 0.28) 0%, rgba(9, 14, 28, 0.96) 100%); box-shadow: 0 0 24px rgba(16,185,129,0.18);">
            <h4 style="color: #6ee7b7;">🔋 3. Retención (Alto Rendimiento)</h4>
            <p>No requieren visita inmediata. Ofrecer <b>programas de referidos o expansión de baterías</b> para almacenar excedentes y alertas automáticas vía Tukey.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown(f'<div class="section-header">📂 Base de Datos Completa ({len(df_filtrado)} viviendas + ⭐ 1 Simulación en Vivo)</div>', unsafe_allow_html=True)

    # Fila dinámica de la vivienda simulada al principio de la tabla
    fila_sim = pd.DataFrame([{
        'id_vivienda': '⭐ SIMULACIÓN',
        'temporada': 'Proyección',
        'mantenimiento_reciente': 'Modelo U4',
        'horas_sol_dia': horas_sim,
        'kwh_generados_dia': kwh_est,
        'ahorro_mensual_mxn': ahorro_est,
        'segmento': sim_segmento
    }])

    df_vista = pd.concat([
        fila_sim,
        df_filtrado[[
            'id_vivienda', 'temporada', 'mantenimiento_reciente',
            'horas_sol_dia', 'kwh_generados_dia', 'ahorro_mensual_mxn', 'segmento'
        ]]
    ], ignore_index=True)

    st.dataframe(
        df_vista,
        use_container_width=True,
        height=550,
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
        label="📥 Descargar Dataset Completo (150 viviendas en CSV)",
        data=csv_data,
        file_name="paneles_solares_limpio_150.csv",
        mime="text/csv"
    )
