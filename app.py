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
# CONFIGURACIÓN DE PÁGINA Y DISEÑO
# ==========================================================
st.set_page_config(
    page_title="Eficiencia de Paneles Solares",
    page_icon="☀️",
    layout="wide"
)

st.title("☀️ Eficiencia de Paneles Solares Domésticos y Ahorro Eléctrico")
st.markdown(
    "**Pregunta de decisión:** *¿Qué factores determinan la generación eléctrica diaria y cómo "
    "debemos segmentar a las 150 viviendas para priorizar las rutas de mantenimiento preventivo?*"
)

# ==========================================================
# CARGA Y PROCESAMIENTO DE DATOS (U1, U3, U5)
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

    # Problemas de calidad intencionales (U3)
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

    df_limpio['segmento'] = df_limpio['cluster'].map(dict(zip(orden, nombres)))
    return df_crudo, df_limpio, rango_k, siluetas, mejor_k

df_crudo, df_limpio, rango_k, siluetas, mejor_k = cargar_y_procesar_datos()

# ==========================================================
# BARRA LATERAL INTERACTIVA (FILTROS + SIMULADOR)
# ==========================================================
st.sidebar.header("🎛️ Panel Interactivo")

filtro_temp = st.sidebar.multiselect(
    "Filtrar por Temporada:",
    options=['Seca', 'Lluvias'],
    default=['Seca', 'Lluvias']
)

filtro_mant = st.sidebar.multiselect(
    "¿Mantenimiento Reciente?:",
    options=['Si', 'No'],
    default=['Si', 'No']
)

df_filtrado = df_limpio[
    (df_limpio['temporada'].isin(filtro_temp)) &
    (df_limpio['mantenimiento_reciente'].isin(filtro_mant))
]

st.sidebar.divider()
st.sidebar.subheader("⚡ Simulador de Generación")
reg_global = stats.linregress(df_limpio['horas_sol_dia'], df_limpio['kwh_generados_dia'])
horas_sim = st.sidebar.slider("Horas de sol al día:", min_value=2.0, max_value=10.0, value=6.0, step=0.5)
kwh_est = reg_global.intercept + reg_global.slope * horas_sim
ahorro_est = kwh_est * 30 * 3.5
st.sidebar.metric("Generación Estimada", f"{kwh_est:.2f} kWh/día")
st.sidebar.metric("Ahorro Mensual Estimado", f"${ahorro_est:,.0f} MXN")

st.sidebar.divider()
st.sidebar.caption("🔒 **Ética y Privacidad (U1):** Datos 100% anonimizados (`SOL-001` a `SOL-150`) sin direcciones ni medidores reales.")

# ==========================================================
# KPIs PRINCIPALES (REACCIONAN A LOS FILTROS)
# ==========================================================
if df_filtrado.empty:
    st.warning("Selecciona al menos una opción en los filtros de la barra lateral.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Viviendas Filtradas", f"{len(df_filtrado)}")
k2.metric("Generación Promedio", f"{df_filtrado['kwh_generados_dia'].mean():.2f} kWh/día")
k3.metric("Mediana de Generación", f"{df_filtrado['kwh_generados_dia'].median():.2f} kWh/día")
k4.metric("Ahorro Mensual Promedio", f"${df_filtrado['ahorro_mensual_mxn'].mean():,.0f} MXN")

st.divider()

# ==========================================================
# PESTAÑAS DE STORYTELLING (U2, U3, U4, U5, U6)
# ==========================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Exploración y Limpieza (U2-U3)",
    "2️⃣ Análisis Inferencial (U4)",
    "3️⃣ Segmentación K-Means (U5)",
    "4️⃣ Conclusiones y Datos (U6)"
])

# --- PESTAÑA 1: DESCRIPTIVA Y LIMPIEZA ---
with tab1:
    st.subheader("Impacto de la Limpieza de Datos (Antes vs. Después)")
    st.markdown(
        "Se detectaron **8 datos faltantes** y **3 anomalías extremas** mediante la Regla de Tukey "
        "(-12.0, 85.0 y 92.5 kWh). Se aplicó **imputación por mediana** (inmune a extremos) y "
        "**capping** para contener los errores de sensor sin perder viviendas de la muestra."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        sns.boxplot(y=df_crudo['kwh_generados_dia'], color='salmon', ax=ax1)
        ax1.set_title("ANTES: Datos Crudos (con Outliers)")
        ax1.set_ylabel("kWh por día")
        st.pyplot(fig1)

    with col_b:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df_filtrado, x='temporada', y='kwh_generados_dia', palette='Set2', ax=ax2)
        ax2.set_title("DESPUÉS: Limpios por Temporada (Filtrado)")
        ax2.set_ylabel("kWh por día")
        st.pyplot(fig2)

# --- PESTAÑA 2: INFERENCIAL ---
with tab2:
    st.subheader("Prueba t de Student y Regresión Lineal Simple")

    g_si = df_limpio[df_limpio['mantenimiento_reciente'] == 'Si']['kwh_generados_dia']
    g_no = df_limpio[df_limpio['mantenimiento_reciente'] == 'No']['kwh_generados_dia']
    t_stat, p_val = stats.ttest_ind(g_si, g_no)
    dif = g_si.mean() - g_no.mean()
    se = np.sqrt(g_si.var(ddof=1)/len(g_si) + g_no.var(ddof=1)/len(g_no))
    ic_inf, ic_sup = stats.t.interval(0.95, df=len(g_si)+len(g_no)-2, loc=dif, scale=se)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**1. Impacto del Mantenimiento (Prueba t)**")
        st.success(
            f"Los paneles **con mantenimiento** generan en promedio **{dif:.2f} kWh/día más** "
            f"(p = {p_val:.5f}, IC 95%: [{ic_inf:.2f}, {ic_sup:.2f}] kWh)."
        )
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df_limpio, x='mantenimiento_reciente', y='kwh_generados_dia',
                    palette={'Si': 'mediumseagreen', 'No': 'coral'}, ax=ax3)
        ax3.set_title("Generación: Con vs. Sin Mantenimiento")
        st.pyplot(fig3)

    with c2:
        st.markdown("**2. Radiación Solar vs. Generación (Regresión Lineal)**")
        st.info(
            f"**Ecuación:** kWh = {reg_global.intercept:.2f} + {reg_global.slope:.2f} × (Horas de sol) | "
            f"**Pearson (r):** {reg_global.rvalue:.3f} | **R²:** {reg_global.rvalue**2*100:.1f}%"
        )
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        sns.regplot(data=df_filtrado, x='horas_sol_dia', y='kwh_generados_dia',
                    color='steelblue', line_kws={'color': 'red'}, ax=ax4)
        ax4.set_title("Regresión Lineal Simple (Datos Filtrados)")
        st.pyplot(fig4)

    st.caption("⚠️ **Limitación:** Correlación no implica causalidad absoluta; factores externos como inclinación del techo o sombras también influyen.")

# --- PESTAÑA 3: K-MEANS ---
with tab3:
    st.subheader(f"Segmentación de Viviendas (K-Means con k = {mejor_k})")
    st.markdown(
        f"Se evaluaron valores de $k$ de 2 a 6 sobre las variables estandarizadas (Z-score). "
        f"El **Coeficiente de Silueta más alto ({max(siluetas):.3f})** se obtuvo en **k = {mejor_k}**."
    )

    k_col1, k_col2 = st.columns(2)
    with k_col1:
        fig5, ax5 = plt.subplots(figsize=(6, 4))
        ax5.plot(rango_k, siluetas, marker='o', color='navy', linewidth=2)
        ax5.axvline(mejor_k, color='red', linestyle='--', label=f'Óptimo: k={mejor_k}')
        ax5.set_title("Selección de k mediante Silueta")
        ax5.set_xlabel("Número de grupos (k)")
        ax5.set_ylabel("Coeficiente de Silueta")
        ax5.legend()
        st.pyplot(fig5)

    with k_col2:
        fig6, ax6 = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=df_filtrado, x='horas_sol_dia', y='kwh_generados_dia',
                        hue='segmento', palette='viridis', s=80, ax=ax6)
        ax6.set_title("Mapa de Segmentos de Viviendas")
        st.pyplot(fig6)

    st.markdown("**Resumen por Segmento:**")
    resumen = df_limpio.groupby('segmento').agg(
        Viviendas=('id_vivienda', 'count'),
        Horas_Sol_Prom=('horas_sol_dia', 'mean'),
        kWh_Prom=('kwh_generados_dia', 'mean'),
        Ahorro_Mensual_MXN=('ahorro_mensual_mxn', 'mean')
    ).round(2)
    st.dataframe(resumen, use_container_width=True)

# --- PESTAÑA 4: CONCLUSIONES Y DESCARGA ---
with tab4:
    st.subheader("Recomendaciones Accionables para la Empresa")
    st.markdown("""
    1. **Priorizar el mantenimiento preventivo:** La prueba *t* demostró que limpiar los paneles aumenta significativamente la generación diaria. Se recomienda agendar campañas de limpieza justo antes de la temporada **Seca**.
    2. **Atención diferenciada por segmento (K-Means):**
       * **Bajo Rendimiento:** Enviar cuadrilla técnica urgente para lavado y revisión de sombras o inversores.
       * **Rendimiento Moderado (si aplica):** Mantener limpieza semestral estándar y monitoreo de alertas.
       * **Alto Rendimiento:** Ofrecer plan de referidos o expansión de baterías para almacenar excedentes.
    3. **Monitoreo de sensores:** Configurar alertas automáticas usando los límites de Tukey para detectar inversores dañados en tiempo real.
    """)

    st.divider()
    st.subheader("Explorar y Descargar Dataset Limpio")
    st.dataframe(df_filtrado.head(10), use_container_width=True)

    csv_data = df_limpio.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Descargar Dataset Completo (150 viviendas en CSV)",
        data=csv_data,
        file_name="paneles_solares_limpio.csv",
        mime="text/csv"
    )
