import streamlit as st
import pandas as pd
import plotly.express as px
import json
from google import genai
from optimizador import obtener_datos_iniciales, resolver_modelos

st.set_page_config(page_title="ERP MOBILTEC S.A.", layout="wide", page_icon="🏭")

# Inicializar estado
if 'datos_cargados' not in st.session_state:
    dem, lin, tc, inv, bom, mat, cap_alm = obtener_datos_iniciales()
    st.session_state.df_demanda = dem
    st.session_state.df_lineas = lin
    st.session_state.df_tc = tc
    st.session_state.df_inv_pt = inv
    st.session_state.df_bom = bom
    st.session_state.df_materiales = mat
    st.session_state.cap_almacen = cap_alm
    st.session_state.reglas_ia = []
    st.session_state.datos_cargados = True

def traducir_regla_con_ia(api_key, instruccion_usuario):
    client = genai.Client(api_key=api_key)
    prompt = f"""
    Eres un experto en Investigación de Operaciones y Python con PuLP.
    Convierte la siguiente regla de negocio escrita por un gerente de producción en código Python válido para PuLP,
    y genera una explicación clara en español para personas que no saben programar.

    CONTEXTO DEL MODELO EN PYTHON:
    - modelo_pmp: objeto pulp.LpProblem
    - productos = ['P1', 'P2', 'P3'] (P1: Mesa industrial, P2: Estantería metálica, P3: Gabinete industrial)
    - lineas = ['L1', 'L2', 'L3']
    - semanas = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6']
    - X[p][l][s]: unidades producidas del producto p en la línea l en la semana s.
    - N[p][l][s]: lotes enteros producidos del producto p en la línea l en la semana s.
    - I[p][s]: inventario final del producto p al cierre de la semana s.
    - Y[l][s]: variable binaria (1 si la línea l trabaja en la semana s, 0 si no).
    - tp[(p, l)]: tiempo en horas por unidad del producto p en la línea l.
    - cap_l[l]: capacidad máxima en horas de la línea l por semana (L1=84, L2=88, L3=90).
    - Nota sobre porcentajes de capacidad de una línea l en una semana s:
      Las horas trabajadas en la línea l en la semana s son: pulp.lpSum(tp[(p, l)] * X[p][l][s] for p in productos).
      El porcentaje de uso es (horas trabajadas / cap_l[l]).

    REGLA DEL USUARIO: "{instruccion_usuario}"

    Responde ÚNICAMENTE con un objeto JSON válido (sin bloques de markdown ```json) con exactamente estas 3 claves:
    {{
        "explicacion_humana": "Explicación sencilla de qué exige la regla en palabras de negocio.",
        "variables_afectadas": "Lista clara de productos, líneas, semanas e inventarios que afecta (ej. Inventario final de P1 en S2).",
        "codigo_python": "Una o varias líneas de código Python válidas que agreguen la restricción a modelo_pmp usando += (usa \\n si son varias líneas, por ejemplo un bucle for)."
    }}
    """
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )
    texto_limpio = response.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(texto_limpio)

st.title("🏭 ERP Básico de Planificación y Control — MOBILTEC S.A.")
st.markdown("Sistema integrado de optimización secuencial **PMP → MRP** con asistente de reglas IA")

modulo = st.sidebar.radio(
    "Módulos del Sistema",
    [
        "📊 Dashboard General",
        "🤖 Restricciones con IA",
        "⚙️ Datos Maestros (Editable)",
        "🏗️ Producción (PMP)",
        "📦 Inventarios",
        "🧩 Planificación MRP",
        "🛒 Órdenes de Compra"
    ]
)

reglas_activas_count = sum(1 for r in st.session_state.reglas_ia if r['activa'])
if reglas_activas_count > 0:
    st.sidebar.success(f"🤖 {reglas_activas_count} regla(s) IA activa(s)")

if st.sidebar.button("🔄 Restaurar Datos Originales"):
    dem, lin, tc, inv, bom, mat, cap_alm = obtener_datos_iniciales()
    st.session_state.df_demanda = dem
    st.session_state.df_lineas = lin
    st.session_state.df_tc = tc
    st.session_state.df_inv_pt = inv
    st.session_state.df_bom = bom
    st.session_state.df_materiales = mat
    st.session_state.cap_almacen = cap_alm
    st.session_state.reglas_ia = []
    st.rerun()

# Ejecutar optimizador con las reglas de IA activas
resultado = resolver_modelos(
    st.session_state.df_demanda,
    st.session_state.df_lineas,
    st.session_state.df_tc,
    st.session_state.df_inv_pt,
    st.session_state.df_bom,
    st.session_state.df_materiales,
    st.session_state.cap_almacen,
    st.session_state.reglas_ia
)

# --- MÓDULO: RESTRICCIONES CON IA ---
if modulo == "🤖 Restricciones con IA":
    st.header("🤖 Asistente Inteligente de Restricciones de Producción")
    st.write("Escribe una condición operativa en lenguaje natural. La IA identificará las variables involucradas y actualizará el modelo matemático automáticamente.")

    api_key = st.text_input("🔑 Pega tu Google Gemini API Key (gratuita en aistudio.google.com):", type="password")

    with st.expander("💡 Ver ejemplos de instrucciones que puedes escribir"):
        st.markdown("""
        - *"En la semana 2, el inventario final de P1 (Mesa industrial) debe ser exactamente 20 unidades."*
        - *"En todas las semanas, si la línea 1 trabaja al menos al 50% de su capacidad, la línea 2 debe trabajar al 100% de su capacidad."*
        - *"No activar la línea 2 durante la semana 2 y semana 3."*
        - *"La producción total de P2 en la semana 4 no puede superar las 100 unidades."*
        """)

    nueva_regla = st.text_area("✍️ Describe la nueva restricción para la planta:", placeholder="Ej: La línea 2 no puede trabajar en la semana 2 ni 3...")

    if st.button("✨ Traducir y Aplicar al Modelo", type="primary"):
        if not api_key:
            st.warning("Por favor ingresa tu API Key de Gemini arriba primero.")
        elif not nueva_regla.strip():
            st.warning("Escribe una restricción antes de presionar el botón.")
        else:
            with st.spinner("Analizando variables e integrando ecuación al modelo matemático..."):
                try:
                    datos_ia = traducir_regla_con_ia(api_key, nueva_regla)
                    st.session_state.reglas_ia.append({
                        'texto_usuario': nueva_regla,
                        'explicacion_humana': datos_ia['explicacion_humana'],
                        'variables_afectadas': datos_ia['variables_afectadas'],
                        'codigo_python': datos_ia['codigo_python'],
                        'activa': True
                    })
                    st.rerun()
                except Exception as e:
                    st.error(f"No se pudo interpretar la regla: {e}")

    st.divider()
    st.subheader("📋 Reglas Operativas Agregadas al Modelo")

    if not st.session_state.reglas_ia:
        st.info("Aún no has agregado restricciones personalizadas. El modelo está corriendo con las reglas base del caso.")
    else:
        for idx, regla in enumerate(st.session_state.reglas_ia):
            with st.container(border=True):
                col1, col2, col3 = st.columns([6, 2, 1])
                with col1:
                    st.markdown(f"**Orden ingresada:** *\"{regla['texto_usuario']}\"*")
                    st.markdown(f"**¿Qué hace en el plan?:** {regla['explicacion_humana']}")
                    st.markdown(f"**Variables afectadas:** `{regla['variables_afectadas']}`")
                    with st.expander("Ver ecuación matemática generada (Python/PuLP)"):
                        st.code(regla['codigo_python'], language="python")
                with col2:
                    estado = st.toggle("Activa", value=regla['activa'], key=f"toggle_{idx}")
                    if estado != regla['activa']:
                        st.session_state.reglas_ia[idx]['activa'] = estado
                        st.rerun()
                with col3:
                    if st.button("🗑️", key=f"del_{idx}", help="Eliminar regla"):
                        st.session_state.reglas_ia.pop(idx)
                        st.rerun()

# --- MÓDULO: DATOS MAESTROS ---
elif modulo == "⚙️ Datos Maestros (Editable)":
    st.header("⚙️ Parámetros y Datos Maestros")
    st.info("Haz doble clic sobre cualquier celda para modificar valores. Los modelos PMP y MRP se recalcularán automáticamente.")
    tab1, tab2, tab3, tab4 = st.tabs(["Demanda Semanal", "Líneas y Capacidad", "Tiempos, Costos y PT", "Materiales y BOM"])
    with tab1:
        st.session_state.df_demanda = st.data_editor(st.session_state.df_demanda, use_container_width=True, hide_index=True)
        st.session_state.cap_almacen = st.number_input("Capacidad máxima de almacén PT (unidades/semana)", value=st.session_state.cap_almacen, step=10)
    with tab2:
        st.session_state.df_lineas = st.data_editor(st.session_state.df_lineas, use_container_width=True, hide_index=True)
    with tab3:
        st.subheader("Tiempos y Costos por Línea")
        st.session_state.df_tc = st.data_editor(st.session_state.df_tc, use_container_width=True, hide_index=True)
        st.subheader("Inventarios Iniciales y Lotes PT")
        st.session_state.df_inv_pt = st.data_editor(st.session_state.df_inv_pt, use_container_width=True, hide_index=True)
    with tab4:
        st.subheader("Matriz BOM")
        st.session_state.df_bom = st.data_editor(st.session_state.df_bom, use_container_width=True, hide_index=True)
        st.subheader("Parámetros de Componentes y Materias Primas")
        st.session_state.df_materiales = st.data_editor(st.session_state.df_materiales, use_container_width=True, hide_index=True)

# Verificar factibilidad antes de mostrar resultados
if not resultado['factible']:
    st.error(f"🚨 ALERTA DE INFACTIBILIDAD: {resultado['mensaje']}")
    st.warning("Desactiva o elimina la última regla en **🤖 Restricciones con IA**, o ajusta las capacidades en **⚙️ Datos Maestros**.")
    st.stop()

kpis = resultado['kpis']
df_prod = resultado['produccion']
df_inv = resultado['inventarios']
df_mrp = resultado['mrp']

# --- MÓDULO: DASHBOARD GENERAL ---
if modulo == "📊 Dashboard General":
    st.header("📊 Dashboard Ejecutivo Consolidado")
    inv_inicial_total = int(st.session_state.df_inv_pt['Inv_inicial'].sum())
    disponible_total = kpis['produccion_total'] + inv_inicial_total

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Costo Total PMP", f"${kpis['costo_total_pmp']:,.2f}")
    c2.metric("Costo Inv. MRP (Mat.)", f"${kpis['costo_inv_mrp']:,.2f}")
    c3.metric("Costo Total Integrado", f"${kpis['costo_total_pmp'] + kpis['costo_inv_mrp']:,.2f}")
    c4.metric("Demanda / Oferta Disp.", f"{kpis['demanda_total']} / {disponible_total} u.", delta=f"{kpis['produccion_total']} prod. + {inv_inicial_total} inv.")
    c5.metric("Cumplimiento Demanda", "100.0%" if disponible_total >= kpis['demanda_total'] else "0.0%", delta=f"+{disponible_total - kpis['demanda_total']} u. stock final")

    st.divider()
    col_izq, col_der = st.columns(2)
    with col_izq:
        st.subheader("Desglose de Costos del PMP")
        df_costos = pd.DataFrame({
            'Concepto': ['Producción (Transformación)', 'Activación de Líneas', 'Inventario PT'],
            'Monto ($)': [kpis['costo_produccion'], kpis['costo_activacion'], kpis['costo_inv_pt']]
        })
        fig_pie = px.pie(df_costos, values='Monto ($)', names='Concepto', hole=0.45, color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig_pie, use_container_width=True)
    with col_der:
        st.subheader("Utilización de Capacidad por Línea (%)")
        horas_linea = df_prod.groupby('Linea')['Horas_usadas'].sum().reset_index()
        horas_linea['Cap_6_semanas'] = horas_linea['Linea'].map(lambda l: kpis['cap_lineas'][l] * 6)
        horas_linea['Utilizacion_%'] = (horas_linea['Horas_usadas'] / horas_linea['Cap_6_semanas']) * 100
        fig_bar = px.bar(horas_linea, x='Linea', y='Utilizacion_%', text_auto='.1f', color='Linea', range_y=[0, 110])
        st.plotly_chart(fig_bar, use_container_width=True)

# --- MÓDULO: PRODUCCIÓN (PMP) ---
elif modulo == "🏗️ Producción (PMP)":
    st.header("🏗️ Plan Maestro de Producción (PMP)")
    f_prod = st.multiselect("Filtrar Producto", ['P1', 'P2', 'P3'], default=['P1', 'P2', 'P3'])
    f_sem = st.multiselect("Filtrar Semana", ['S1', 'S2', 'S3', 'S4', 'S5', 'S6'], default=['S1', 'S2', 'S3', 'S4', 'S5', 'S6'])
    df_filtrado = df_prod[(df_prod['Producto'].isin(f_prod)) & (df_prod['Semana'].isin(f_sem))]
    fig_pmp = px.bar(df_filtrado, x='Semana', y='Unidades', color='Producto', facet_col='Linea', title="Unidades Fabricadas por Semana, Producto y Línea", barmode='stack')
    st.plotly_chart(fig_pmp, use_container_width=True)
    st.subheader("Detalle Tabular del Plan de Producción")
    st.dataframe(df_filtrado[df_filtrado['Unidades'] > 0], use_container_width=True, hide_index=True)

# --- MÓDULO: INVENTARIOS ---
elif modulo == "📦 Inventarios":
    st.header("📦 Evolución de Inventarios Finales")
    tipo_sel = st.selectbox("Categoría de Elemento", df_inv['Tipo'].unique())
    df_inv_f = df_inv[df_inv['Tipo'] == tipo_sel]
    fig_inv = px.line(df_inv_f, x='Semana', y='Inventario_Final', color='Codigo', markers=True, title=f"Inventario Final al Cierre de Semana — {tipo_sel}")
    st.plotly_chart(fig_inv, use_container_width=True)
    st.dataframe(df_inv_f.pivot(index='Codigo', columns='Semana', values='Inventario_Final'), use_container_width=True)

# --- MÓDULO: MRP ---
elif modulo == "🧩 Planificación MRP":
    st.header("🧩 Explosión de Materiales (MRP)")
    elem_sel = st.selectbox("Seleccionar Componente o Materia Prima", df_mrp['Codigo'].unique())
    st.dataframe(df_mrp[df_mrp['Codigo'] == elem_sel], use_container_width=True, hide_index=True)

# --- MÓDULO: COMPRAS ---
elif modulo == "🛒 Órdenes de Compra":
    st.header("🛒 Programa de Órdenes de Compra (Materias Primas)")
    df_compras = df_mrp[(df_mrp['Tipo'] == 'Compra') & (df_mrp['Orden_Lanzada'] > 0)].copy()
    if df_compras.empty:
        st.success("Con el inventario inicial y recepciones programadas actuales, no se requieren compras nuevas en el horizonte.")
    else:
        semanas_lista = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6']
        df_compras['Semana_Recepcion'] = df_compras.apply(lambda r: semanas_lista[semanas_lista.index(r['Semana']) + int(r['Lead_Time'])], axis=1)
        st.dataframe(df_compras[['Codigo', 'Descripcion', 'Semana', 'Orden_Lanzada', 'Lead_Time', 'Semana_Recepcion']].rename(columns={'Semana': 'Semana_Emision', 'Orden_Lanzada': 'Cantidad_Pedida'}), use_container_width=True, hide_index=True)
