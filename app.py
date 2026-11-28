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
# 1. CONFIGURACIÓN Y DISEÑO CSS LLAMATIVO (SOLAR NEON)
# ==========================================================
st.set_page_config(
    page_title="Solar Analytics · Eficiencia y Ahorro",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Fondo principal profundo con brillo solar sutil */
    .stApp {
        background: radial-gradient(circle at 15% 10%, #172554 0%, #090e1a 45%, #050811 100%);
        color: #f8fafc;
    }

    /* Barra lateral */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0c1428 0%, #060a14 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.25);
    }

    /* Encabezado Hero con brillo neón */
    .hero-container {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(30, 41, 59, 0.78) 100%);
        border: 1px solid rgba(251, 191, 36, 0.45);
        border-left: 6px solid #fbbf24;
        border-radius: 20px;
        padding: 28px 34px;
        margin-bottom: 24px;
        box-shadow: 0 0 30px rgba(245, 158, 11, 0.14), 0 12px 32px rgba(0, 0, 0, 0.5);
    }
    .hero-top-row {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 14px;
    }
    .pill {
        background: rgba(251, 191, 36, 0.16);
        color: #fde047;
        border: 1px solid rgba(251, 191, 36, 0.5);
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.5px;
    }
    .pill-blue {
        background: rgba(56, 189, 248, 0.16);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.5);
    }
    .pill-green {
        background: rgba(16, 185, 129, 0.16);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.5);
    }
    .hero-title {
        background: linear-gradient(90deg, #fef08a 0%, #f59e0b 45%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 900;
        margin: 0 0 10px 0;
        line-height: 1.15;
    }
    .hero-desc {
        color: #cbd5e1;
        font-size: 1.03rem;
        margin: 0;
        line-height: 1.55;
    }

    /* Tarjetas KPI con borde luminoso */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.96));
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-top: 3px solid #fbbf24;
        padding: 18px 20px;
        border-radius: 16px;
        box-shadow: 0 0 18px rgba(56, 189, 248, 0.08), 0 8px 20px rgba(0, 0, 0, 0.35);
    }
    div[data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-size: 0.78rem !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }
    div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-size: 1.9rem !important;
        font-weight: 900 !important;
    }

    /* Pestañas estilo barra brillante */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: rgba(15, 23, 42, 0.9);
        padding: 8px;
        border-radius: 14px;
        border: 1px solid rgba(56, 189, 248, 0.25);
        margin-bottom: 18px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: #94a3b8;
        border-radius: 10px;
        padding: 11px 20px;
        font-weight: 700;
        border: 1px solid transparent;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: rgba(30, 41, 59, 0.9);
        color: #f8fafc;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #fbbf24 0%, #f59e0b 100%) !important;
        color: #090e1a !important;
        font-weight: 900 !important;
        box-shadow: 0 0 18px rgba(245, 158, 11, 0.45);
    }

    /* Tarjetas de narrativa */
    .glass-card {
        background: linear-gradient(135deg, rgba(17, 24, 39, 0.9), rgba(15, 23, 42, 0.85));
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-left: 5px solid #38bdf8;
        border-radius: 14px;
        padding: 16px 22px;
        margin-bottom: 18px;
        color: #e2e8f0;
        font-size: 0.96rem;
        line-height: 1.6;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    }

    /* Caja del simulador */
    .sim-box {
        background: linear-gradient(145deg, rgba(251, 191, 36, 0.16), rgba(15, 23, 42, 0.96));
        border: 1px solid rgba(251, 191, 36, 0.55);
        border-radius: 14px;
        padding: 16px;
        margin-top: 8px;
        margin-bottom: 14px;
        box-shadow: 0 0 20px rgba(251, 191, 36, 0.12);
    }

    /* Tarjetas de recomendación con glow */
    .rec-card {
        background: linear-gradient(160deg, #172033 0%, #0b1120 100%);
        border: 1px solid #263449;
        border-radius: 16px;
        padding: 22px;
        height: 100%;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.35);
    }
    .rec-card h4 {
        margin: 0 0 10px 0;
        font-size: 1.08rem;
        font-weight: 800;
    }
    .rec-card p {
        color: #cbd5e1;
        font-size: 0.92rem;
        line-height: 1.55;
        margin: 0;
    }

    /* Encabezados de sección */
    .section-header {
        color: #f8fafc;
        font-size: 1.35rem;
        font-weight: 800;
        border-bottom: 2px solid rgba(251, 191, 36, 0.35);
        padding-bottom: 8px;
        margin: 8px 0 18px 0;
    }

    /* Botón de descarga degradado dorado */
    div.stDownloadButton > button {
        background: linear-gradient(90deg, #f59e0b 0%, #d97706 100%) !important;
        color: #090e1a !important;
        font-weight: 800 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 10px 22px !important;
        box-shadow: 0 0 16px rgba(245, 158, 11, 0.35) !important;
    }
    div.stDownloadButton > button:hover {
        background: linear-gradient(90deg, #fbbf24 0%, #f59e0b 100%) !important;
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

def estilizar_grafica(fig, ax, titulo, xlabel="", ylabel=""):
    fig.patch.set_facecolor('#0d1526')
    ax.set_facecolor('#070c17')
    ax.set_title(titulo, color='#fef08a', fontsize=11.5, fontweight='bold', pad=12)
    ax.set_xlabel(xlabel, color='#cbd5e1', fontsize=9.5)
    ax.set_ylabel(ylabel, color='#cbd5e1', fontsize=9.5)
    ax.tick_params(colors='#94a3b8', labelsize=9)
    ax.grid(color='#1e293b', linestyle='--', linewidth=0.75, alpha=0.85)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['bottom', 'left']:
        ax.spines[spine].set_color('#334155')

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
        <span class="pill pill-green">● Dashboard Interactivo Activo</span>
    </div>
    <h1 class="hero-title">☀️ Eficiencia de Paneles Solares y Ahorro Eléctrico</h1>
    <p class="hero-desc">
        <b>Pregunta de decisión:</b> <i>¿Qué factores determinan la generación eléctrica diaria y cómo debemos
        segmentar a las viviendas para priorizar las rutas de mantenimiento preventivo?</i>
        <b>Yair Gustavo Tapia Vazquez 23680100</b>
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================================
# 4. BARRA LATERAL INTERACTIVA (FILTROS + SIMULADOR)
# ==========================================================
st.sidebar.markdown("## 🎛️ Filtros de Base de Datos")
st.sidebar.caption("Modifican KPIs, gráficas y los 150 registros.")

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
    <div style="font-size:0.76rem; color:#fde047; font-weight:800; text-transform:uppercase; letter-spacing:0.5px;">⭐ Vivienda Simulada</div>
    <div style="font-size:1.6rem; font-weight:900; color:#f8fafc; margin:4px 0;">{kwh_est:.2f} kWh/día</div>
    <div style="font-size:0.98rem; color:#34d399; font-weight:800;">💰 ${ahorro_est:,.2f} MXN / mes</div>
    <hr style="border-color:rgba(255,255,255,0.12); margin:10px 0;">
    <div style="font-size:0.76rem; color:#94a3b8;">Perfil K-Means asignado:</div>
    <div style="font-size:0.86rem; color:#38bdf8; font-weight:800;">{sim_segmento}</div>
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
    <div class="glass-card">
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
        sns.histplot(df_filtrado['kwh_generados_dia'], kde=True, color='#fbbf24', edgecolor='#070c17', alpha=0.82, ax=ax_h)
        m_f = df_filtrado['kwh_generados_dia'].mean()
        med_f = df_filtrado['kwh_generados_dia'].median()
        ax_h.axvline(m_f, color='#f43f5e', linestyle='--', linewidth=2.2, label=f'Media ({m_f:.1f})')
        ax_h.axvline(med_f, color='#38bdf8', linestyle='-', linewidth=2.2, label=f'Mediana ({med_f:.1f})')
        estilizar_grafica(fig_h, ax_h, "Histograma de Generación Limpia (Filtrado)", "kWh por día", "Frecuencia")
        ax_h.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#f8fafc')
        plt.tight_layout()
        st.pyplot(fig_h)

    st.write("")
    col_a, col_b = st.columns(2)
    with col_a:
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        sns.boxplot(y=df_crudo['kwh_generados_dia'], color='#f43f5e', width=0.38,
                    flierprops=dict(marker='o', markerfacecolor='#fde047', markeredgecolor='#f43f5e', markersize=7), ax=ax1)
        estilizar_grafica(fig1, ax1, "ANTES: Datos Crudos (Outliers Visibles)", "", "kWh por día")
        plt.tight_layout()
        st.pyplot(fig1)

    with col_b:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df_filtrado, x='temporada', y='kwh_generados_dia',
                    palette={'Seca': '#fbbf24', 'Lluvias': '#38bdf8'}, width=0.42, ax=ax2)
        estilizar_grafica(fig2, ax2, "DESPUÉS: Comparación por Temporada", "Temporada", "kWh por día")
        plt.tight_layout()
        st.pyplot(fig2)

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
                    palette={'Si': '#10b981', 'No': '#f43f5e'}, width=0.42, ax=ax3)
        estilizar_grafica(fig3, ax3, "Impacto del Mantenimiento Preventivo", "¿Mantenimiento reciente?", "kWh por día")
        plt.tight_layout()
        st.pyplot(fig3)

    with c2:
        st.info(
            f"📐 **Ecuación:** `kWh = {reg_global.intercept:.2f} + {reg_global.slope:.2f} × Horas_Sol`  \n"
            f"⭐ **Tu Simulación ({horas_sim:.2f} hrs → {kwh_est:.2f} kWh)** marcada con la estrella dorada."
        )
        fig4, ax4 = plt.subplots(figsize=(6, 4.2))
        sns.regplot(data=df_filtrado, x='horas_sol_dia', y='kwh_generados_dia',
                    scatter_kws={'color': '#38bdf8', 'alpha': 0.72, 's': 48},
                    line_kws={'color': '#fbbf24', 'linewidth': 2.5}, ax=ax4)
        ax4.scatter([horas_sim], [kwh_est], color='#fde047', edgecolor='#090e1a', s=290, marker='*', zorder=5,
                    label=f'⭐ Simulación ({horas_sim:.2f}h → {kwh_est:.1f} kWh)')
        estilizar_grafica(fig4, ax4, "Regresión Lineal + Proyección en Vivo", "Horas de sol al día", "kWh por día")
        ax4.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#f8fafc', loc='upper left')
        plt.tight_layout()
        st.pyplot(fig4)

    st.markdown("""
    <div class="glass-card" style="border-left-color: #fbbf24; margin-top: 12px;">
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
    <div class="glass-card">
        <b>Selección óptima de grupos:</b> Se evaluaron valores de <b>k = 2 hasta 6</b> sobre las variables estandarizadas (Z-score).
        El <b>Coeficiente de Silueta máximo ({max(siluetas):.3f})</b> se obtuvo en <b>k = {mejor_k}</b>. La <b>estrella dorada ⭐</b> muestra dónde cae tu vivienda simulada.
    </div>
    """, unsafe_allow_html=True)

    k_col1, k_col2 = st.columns(2)
    with k_col1:
        fig5, ax5 = plt.subplots(figsize=(6, 4.2))
        ax5.plot(rango_k, siluetas, marker='o', color='#38bdf8', linewidth=2.5, markersize=8)
        ax5.axvline(mejor_k, color='#fbbf24', linestyle='--', linewidth=2.2, label=f'Óptimo: k = {mejor_k}')
        estilizar_grafica(fig5, ax5, "Evaluación de k (Coeficiente de Silueta)", "Número de clústeres (k)", "Coeficiente de Silueta")
        ax5.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#f8fafc')
        plt.tight_layout()
        st.pyplot(fig5)

    with k_col2:
        fig6, ax6 = plt.subplots(figsize=(6, 4.2))
        paleta_seg = ['#f43f5e', '#fbbf24', '#10b981', '#38bdf8', '#a855f7'][:mejor_k]
        sns.scatterplot(data=df_filtrado, x='horas_sol_dia', y='kwh_generados_dia',
                        hue='segmento', palette=paleta_seg, s=82, alpha=0.9, edgecolor='#070c17', ax=ax6)
        ax6.scatter([horas_sim], [kwh_est], color='#fde047', edgecolor='#090e1a', s=300, marker='*', zorder=6,
                    label='⭐ Tu Simulación')
        estilizar_grafica(fig6, ax6, f"Mapa de Segmentos (K-Means, k={mejor_k})", "Horas de sol al día", "kWh por día")
        ax6.legend(title="Perfil", facecolor='#1e293b', edgecolor='#334155', labelcolor='#f8fafc', title_fontsize=9, fontsize=8)
        plt.tight_layout()
        st.pyplot(fig6)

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
        <div class="rec-card" style="border-top: 4px solid #f43f5e; box-shadow: 0 0 18px rgba(244,63,94,0.12);">
            <h4 style="color: #fb7185;">🚨 1. Prioridad Alta (Bajo Rendimiento)</h4>
            <p>Enviar cuadrilla técnica de <b>mantenimiento preventivo urgente</b> para lavado de paneles, poda de sombras y revisión de inversores en este segmento.</p>
        </div>
        """, unsafe_allow_html=True)
    with r2:
        st.markdown("""
        <div class="rec-card" style="border-top: 4px solid #fbbf24; box-shadow: 0 0 18px rgba(251,191,36,0.12);">
            <h4 style="color: #fde047;">🛠️ 2. Campaña Pre-Temporada Seca</h4>
            <p>La prueba <i>t</i> confirmó un incremento significativo por limpieza. Agendar mantenimientos masivos justo antes de la <b>temporada Seca</b> maximiza el ahorro.</p>
        </div>
        """, unsafe_allow_html=True)
    with r3:
        st.markdown("""
        <div class="rec-card" style="border-top: 4px solid #10b981; box-shadow: 0 0 18px rgba(16,185,129,0.12);">
            <h4 style="color: #34d399;">🔋 3. Retención (Alto Rendimiento)</h4>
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
