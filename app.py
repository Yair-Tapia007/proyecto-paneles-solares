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
# 1. CONFIGURACIÓN Y DISEÑO CSS AVANZADO (SOLAR EXECUTIVE)
# ==========================================================
st.set_page_config(
    page_title="Solar Analytics · Eficiencia y Ahorro",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Fondo principal con degradado sutil */
    .stApp {
        background: radial-gradient(circle at top right, #111c33 0%, #090e1a 55%, #060a13 100%);
        color: #f8fafc;
    }

    /* Barra lateral estilizada */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1526 0%, #090e1a 100%);
        border-right: 1px solid #1e293b;
    }

    /* Encabezado Hero */
    .hero-container {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.85) 0%, rgba(15, 23, 42, 0.95) 100%);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-left: 6px solid #f59e0b;
        border-radius: 18px;
        padding: 26px 32px;
        margin-bottom: 24px;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
    }
    .hero-top-row {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 12px;
    }
    .pill {
        background: rgba(245, 158, 11, 0.14);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.4);
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.4px;
    }
    .pill-blue {
        background: rgba(56, 189, 248, 0.14);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.4);
    }
    .pill-green {
        background: rgba(16, 185, 129, 0.14);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .hero-title {
        background: linear-gradient(90deg, #fde68a 0%, #f59e0b 45%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.4rem;
        font-weight: 900;
        margin: 0 0 10px 0;
        line-height: 1.15;
    }
    .hero-desc {
        color: #cbd5e1;
        font-size: 1.02rem;
        margin: 0;
        line-height: 1.5;
    }

    /* Tarjetas KPI */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.75), rgba(15, 23, 42, 0.92));
        border: 1px solid #263449;
        border-top: 3px solid #f59e0b;
        padding: 18px 20px;
        border-radius: 14px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.3);
    }
    div[data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-size: 0.80rem !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.7px;
    }
    div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-size: 1.85rem !important;
        font-weight: 800 !important;
    }

    /* Pestañas tipo barra de navegación */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: rgba(15, 23, 42, 0.85);
        padding: 8px;
        border-radius: 14px;
        border: 1px solid #1e293b;
        margin-bottom: 16px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: #94a3b8;
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: 600;
        border: 1px solid transparent;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: rgba(30, 41, 59, 0.8);
        color: #f8fafc;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #f59e0b 0%, #d97706 100%) !important;
        color: #090e1a !important;
        font-weight: 800 !important;
        box-shadow: 0 4px 12px rgba(245, 158, 11, 0.35);
    }

    /* Tarjetas de narrativa */
    .glass-card {
        background: rgba(17, 24, 39, 0.8);
        border: 1px solid #1e293b;
        border-left: 4px solid #38bdf8;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 18px;
        color: #e2e8f0;
        font-size: 0.95rem;
        line-height: 1.6;
    }
    .sim-box {
        background: linear-gradient(145deg, rgba(245, 158, 11, 0.12), rgba(15, 23, 42, 0.95));
        border: 1px solid rgba(245, 158, 11, 0.4);
        border-radius: 12px;
        padding: 14px;
        margin-top: 8px;
        margin-bottom: 12px;
    }
    .rec-card {
        background: linear-gradient(160deg, #172033 0%, #0f172a 100%);
        border: 1px solid #263449;
        border-radius: 14px;
        padding: 20px;
        height: 100%;
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.25);
    }
    .rec-card h4 {
        margin: 0 0 10px 0;
        font-size: 1.05rem;
        font-weight: 700;
    }
    .rec-card p {
        color: #cbd5e1;
        font-size: 0.91rem;
        line-height: 1.55;
        margin: 0;
    }
    .section-header {
        color: #f8fafc;
        font-size: 1.3rem;
        font-weight: 800;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 8px;
        margin: 8px 0 16px 0;
    }
</style>
""", unsafe_allow_html=True)

def estilizar_grafica(fig, ax, titulo, xlabel="", ylabel=""):
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#0b1120')
    ax.set_title(titulo, color='#f8fafc', fontsize=11.5, fontweight='bold', pad=12)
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
        <span class="pill">INC-2505 · Análisis y Exploración de Datos</span>
        <span class="pill pill-blue">150 Viviendas Monitoreadas</span>
        <span class="pill pill-green">● Sistema Activo</span>
    </div>
    <h1 class="hero-title">☀️ Eficiencia de Paneles Solares y Ahorro Eléctrico</h1>
    <p class="hero-desc">
        <b>Pregunta de decisión:</b> <i>¿Qué factores determinan la generación eléctrica diaria y cómo debemos
        segmentar a las viviendas para priorizar las rutas de mantenimiento preventivo?</i>
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================================
# 4. BARRA LATERAL INTERACTIVA (FILTROS + SIMULADOR CONECTADO)
# ==========================================================
st.sidebar.markdown("## 🎛️ Panel de Control")
st.sidebar.caption("Filtra los datos para actualizar KPIs y gráficas.")

filtro_temp = st.sidebar.multiselect("🌦️ Temporada:", options=['Seca', 'Lluvias'], default=['Seca', 'Lluvias'])
filtro_mant = st.sidebar.multiselect("🛠️ ¿Mantenimiento Reciente?:", options=['Si', 'No'], default=['Si', 'No'])

df_filtrado = df_limpio[
    (df_limpio['temporada'].isin(filtro_temp)) &
    (df_limpio['mantenimiento_reciente'].isin(filtro_mant))
]

st.sidebar.divider()
st.sidebar.markdown("## ⚡ Simulador Predictivo")
st.sidebar.caption("Proyecta una vivienda hipotética en los modelos de U4 y U5 (sin alterar los 150 datos históricos).")

reg_global = stats.linregress(df_limpio['horas_sol_dia'], df_limpio['kwh_generados_dia'])
horas_sim = st.sidebar.slider("Horas de radiación solar al día:", min_value=2.0, max_value=10.0, value=7.5, step=0.25)

kwh_est = reg_global.intercept + reg_global.slope * horas_sim
ahorro_est = kwh_est * 30 * 3.5

# Clasificar la vivienda simulada en K-Means (U5)
sim_scaled = scaler.transform(pd.DataFrame(
    [[horas_sim, kwh_est, ahorro_est]],
    columns=['horas_sol_dia', 'kwh_generados_dia', 'ahorro_mensual_mxn']
))
sim_cluster = km_final.predict(sim_scaled[:, :2])[0]
sim_segmento = mapa_nombres[sim_cluster]

st.sidebar.markdown(f"""
<div class="sim-box">
    <div style="font-size:0.78rem; color:#fbbf24; font-weight:700; text-transform:uppercase;">⭐ Resultado Simulado</div>
    <div style="font-size:1.5rem; font-weight:800; color:#f8fafc; margin:4px 0;">{kwh_est:.2f} kWh/día</div>
    <div style="font-size:0.95rem; color:#34d399; font-weight:700;">💰 ${ahorro_est:,.0f} MXN / mes</div>
    <hr style="border-color:rgba(255,255,255,0.1); margin:8px 0;">
    <div style="font-size:0.78rem; color:#94a3b8;">Perfil K-Means asignado:</div>
    <div style="font-size:0.86rem; color:#38bdf8; font-weight:700;">{sim_segmento}</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.info("🔒 **Ética y Privacidad (U1):** Registros anonimizados (`SOL-001` a `SOL-150`) sin direcciones ni medidores reales.")

# ==========================================================
# 5. KPIs PRINCIPALES
# ==========================================================
if df_filtrado.empty:
    st.warning("⚠️ Selecciona al menos una opción en los filtros de la barra lateral.")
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
        sns.histplot(df_filtrado['kwh_generados_dia'], kde=True, color='#f59e0b', edgecolor='#0b1120', alpha=0.78, ax=ax_h)
        m_f = df_filtrado['kwh_generados_dia'].mean()
        med_f = df_filtrado['kwh_generados_dia'].median()
        ax_h.axvline(m_f, color='#f43f5e', linestyle='--', linewidth=2, label=f'Media ({m_f:.1f})')
        ax_h.axvline(med_f, color='#38bdf8', linestyle='-', linewidth=2, label=f'Mediana ({med_f:.1f})')
        estilizar_grafica(fig_h, ax_h, "Histograma de Generación Limpia (Filtrado)", "kWh por día", "Frecuencia")
        ax_h.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#f8fafc')
        plt.tight_layout()
        st.pyplot(fig_h)

    st.write("")
    col_a, col_b = st.columns(2)
    with col_a:
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        sns.boxplot(y=df_crudo['kwh_generados_dia'], color='#f43f5e', width=0.38,
                    flierprops=dict(marker='o', markerfacecolor='#fbbf24', markeredgecolor='#f43f5e', markersize=7), ax=ax1)
        estilizar_grafica(fig1, ax1, "ANTES: Datos Crudos (Outliers Visibles)", "", "kWh por día")
        plt.tight_layout()
        st.pyplot(fig1)

    with col_b:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df_filtrado, x='temporada', y='kwh_generados_dia',
                    palette={'Seca': '#f59e0b', 'Lluvias': '#38bdf8'}, width=0.42, ax=ax2)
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
            f"⭐ **Tu Simulación ({horas_sim:.2f} hrs)** está marcada con la estrella dorada en la gráfica."
        )
        fig4, ax4 = plt.subplots(figsize=(6, 4.2))
        sns.regplot(data=df_filtrado, x='horas_sol_dia', y='kwh_generados_dia',
                    scatter_kws={'color': '#38bdf8', 'alpha': 0.7, 's': 45},
                    line_kws={'color': '#f59e0b', 'linewidth': 2.5}, ax=ax4)
        # Punto en vivo del Simulador Predictivo
        ax4.scatter([horas_sim], [kwh_est], color='#fde047', edgecolor='#090e1a', s=260, marker='*', zorder=5,
                    label=f'Simulación ({horas_sim:.2f}h → {kwh_est:.1f} kWh)')
        estilizar_grafica(fig4, ax4, "Regresión Lineal + Proyección en Vivo", "Horas de sol al día", "kWh por día")
        ax4.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#f8fafc', loc='upper left')
        plt.tight_layout()
        st.pyplot(fig4)

    st.markdown("""
    <div class="glass-card" style="border-left-color: #f59e0b; margin-top: 12px;">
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
        ax5.axvline(mejor_k, color='#f59e0b', linestyle='--', linewidth=2, label=f'Óptimo: k = {mejor_k}')
        estilizar_grafica(fig5, ax5, "Evaluación de k (Coeficiente de Silueta)", "Número de clústeres (k)", "Coeficiente de Silueta")
        ax5.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#f8fafc')
        plt.tight_layout()
        st.pyplot(fig5)

    with k_col2:
        fig6, ax6 = plt.subplots(figsize=(6, 4.2))
        paleta_seg = ['#f43f5e', '#f59e0b', '#10b981', '#38bdf8', '#a855f7'][:mejor_k]
        sns.scatterplot(data=df_filtrado, x='horas_sol_dia', y='kwh_generados_dia',
                        hue='segmento', palette=paleta_seg, s=80, alpha=0.88, edgecolor='#0b1120', ax=ax6)
        # Punto en vivo del Simulador Predictivo en K-Means
        ax6.scatter([horas_sim], [kwh_est], color='#fde047', edgecolor='#090e1a', s=280, marker='*', zorder=6,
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
# PESTAÑA 4: CONCLUSIONES Y 150 REGISTROS COMPLETOS (U6)
# ----------------------------------------------------------
with tab4:
    st.markdown('<div class="section-header">Plan de Acción Estratégico para la Empresa</div>', unsafe_allow_html=True)

    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown("""
        <div class="rec-card" style="border-top: 4px solid #f43f5e;">
            <h4 style="color: #fb7185;">🚨 1. Prioridad Alta (Bajo Rendimiento)</h4>
            <p>Enviar cuadrilla técnica de <b>mantenimiento preventivo urgente</b> para lavado de paneles, poda de sombras y revisión de inversores en este segmento.</p>
        </div>
        """, unsafe_allow_html=True)
    with r2:
        st.markdown("""
        <div class="rec-card" style="border-top: 4px solid #f59e0b;">
            <h4 style="color: #fbbf24;">🛠️ 2. Campaña Pre-Temporada Seca</h4>
            <p>La prueba <i>t</i> confirmó un incremento significativo por limpieza. Agendar mantenimientos masivos justo antes de la <b>temporada Seca</b> maximiza el ahorro.</p>
        </div>
        """, unsafe_allow_html=True)
    with r3:
        st.markdown("""
        <div class="rec-card" style="border-top: 4px solid #10b981;">
            <h4 style="color: #34d399;">🔋 3. Retención (Alto Rendimiento)</h4>
            <p>No requieren visita inmediata. Ofrecer <b>programas de referidos o expansión de baterías</b> para almacenar excedentes y alertas automáticas vía Tukey.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown(f'<div class="section-header">📂 Base de Datos Completa ({len(df_filtrado)} registros mostrados)</div>', unsafe_allow_html=True)

    df_vista = df_filtrado[[
        'id_vivienda', 'temporada', 'mantenimiento_reciente',
        'horas_sol_dia', 'kwh_generados_dia', 'ahorro_mensual_mxn', 'segmento'
    ]]

    st.dataframe(
        df_vista,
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
                max_value=float(df_limpio['kwh_generados_dia'].max())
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
        mime="text/csv",
        type="primary"
    )
