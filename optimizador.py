import pandas as pd
import pulp

def obtener_datos_iniciales():
    df_demanda = pd.DataFrame({
        'Producto': ['P1', 'P2', 'P3'],
        'Descripcion': ['Mesa industrial', 'Estantería metálica', 'Gabinete industrial'],
        'S1': [120, 100, 80], 'S2': [150, 130, 100], 'S3': [180, 110, 120],
        'S4': [130, 170, 90], 'S5': [200, 140, 150], 'S6': [160, 190, 130]
    })
    df_lineas = pd.DataFrame({
        'Linea': ['L1', 'L2', 'L3'],
        'Dias_sem': [6, 6, 6], 'Turnos_dia': [2, 2, 2], 'Horas_turno': [8, 8, 8],
        'Paradas_h': [12, 8, 6], 'Costo_activacion': [180.0, 240.0, 320.0]
    })
    df_tiempos_costos = pd.DataFrame({
        'Producto': ['P1', 'P2', 'P3'],
        'Tiempo_L1_min': [30, 40, 0], 'Tiempo_L2_min': [25, 30, 45], 'Tiempo_L3_min': [20, 25, 35],
        'Costo_L1': [24.0, 30.0, 0.0], 'Costo_L2': [28.0, 34.0, 43.0], 'Costo_L3': [34.0, 39.0, 51.0],
        'Compat_L1': [1, 1, 0], 'Compat_L2': [1, 1, 1], 'Compat_L3': [1, 1, 1]
    })
    df_inv_pt = pd.DataFrame({
        'Producto': ['P1', 'P2', 'P3'],
        'Inv_inicial': [40, 30, 20], 'Costo_inv': [1.50, 2.00, 2.50],
        'Tamano_lote': [10, 10, 10], 'Stock_seguridad': [20, 20, 10]
    })
    df_bom = pd.DataFrame({
        'Componente': ['C1', 'C2', 'C3'],
        'P1': [1, 1, 0], 'P2': [2, 0, 3], 'P3': [1, 0, 4]
    })
    df_materiales = pd.DataFrame({
        'Codigo': ['C1', 'C2', 'C3', 'M1', 'M2'],
        'Descripcion': ['Estructura metálica', 'Panel de madera', 'Panel metálico', 'Perfil de acero', 'Lámina de acero'],
        'Tipo': ['Fabricación interna', 'Fabricación interna', 'Fabricación interna', 'Compra', 'Compra'],
        'Inv_inicial': [650, 250, 850, 1500, 1500], 'Tamano_lote': [50, 20, 50, 100, 100],
        'Lead_time': [1, 1, 1, 1, 2], 'Costo_inv': [0.50, 0.30, 0.25, 0.10, 0.15],
        'RP_S1': [0, 0, 0, 500, 600], 'RP_S2': [0, 0, 0, 0, 400],
        'RP_S3': [0, 0, 0, 0, 0], 'RP_S4': [0, 0, 0, 0, 0],
        'RP_S5': [0, 0, 0, 0, 0], 'RP_S6': [0, 0, 0, 0, 0]
    })
    return df_demanda, df_lineas, df_tiempos_costos, df_inv_pt, df_bom, df_materiales, 300


def resolver_modelos(df_demanda, df_lineas, df_tiempos_costos, df_inv_pt, df_bom, df_materiales, cap_almacen, reglas_ia=None):
    if reglas_ia is None:
        reglas_ia = []

    productos = ['P1', 'P2', 'P3']
    lineas = ['L1', 'L2', 'L3']
    semanas = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6']

    # --- 1. MODELO PMP ---
    modelo_pmp = pulp.LpProblem("PMP_MOBILTEC", pulp.LpMinimize)

    X = pulp.LpVariable.dicts("X", (productos, lineas, semanas), lowBound=0, cat='Continuous')
    N = pulp.LpVariable.dicts("N", (productos, lineas, semanas), lowBound=0, cat='Integer')
    I = pulp.LpVariable.dicts("I", (productos, semanas), lowBound=0, cat='Continuous')
    Y = pulp.LpVariable.dicts("Y", (lineas, semanas), cat='Binary')

    dem = {(row['Producto'], s): row[s] for _, row in df_demanda.iterrows() for s in semanas}
    cap_l = {row['Linea']: (row['Dias_sem'] * row['Turnos_dia'] * row['Horas_turno']) - row['Paradas_h'] for _, row in df_lineas.iterrows()}
    ca_l = {row['Linea']: row['Costo_activacion'] for _, row in df_lineas.iterrows()}
    
    tp, cp, comp = {}, {}, {}
    for _, row in df_tiempos_costos.iterrows():
        p = row['Producto']
        for l in lineas:
            tp[(p, l)] = row[f'Tiempo_{l}_min'] / 60.0
            cp[(p, l)] = row[f'Costo_{l}']
            comp[(p, l)] = row[f'Compat_{l}']

    inv0 = {row['Producto']: row['Inv_inicial'] for _, row in df_inv_pt.iterrows()}
    ci_pt = {row['Producto']: row['Costo_inv'] for _, row in df_inv_pt.iterrows()}
    q_pt = {row['Producto']: row['Tamano_lote'] for _, row in df_inv_pt.iterrows()}
    ss_pt = {row['Producto']: row['Stock_seguridad'] for _, row in df_inv_pt.iterrows()}

    # Función Objetivo PMP
    costo_prod = pulp.lpSum(cp[(p, l)] * X[p][l][s] for p in productos for l in lineas for s in semanas)
    costo_act = pulp.lpSum(ca_l[l] * Y[l][s] for l in lineas for s in semanas)
    costo_inv_pt = pulp.lpSum(ci_pt[p] * I[p][s] for p in productos for s in semanas)
    modelo_pmp += costo_prod + costo_act + costo_inv_pt

    # Restricciones Base PMP
    for p in productos:
        for idx, s in enumerate(semanas):
            inv_prev = inv0[p] if idx == 0 else I[p][semanas[idx - 1]]
            modelo_pmp += inv_prev + pulp.lpSum(X[p][l][s] for l in lineas) - I[p][s] == dem[(p, s)]
            modelo_pmp += I[p][s] >= ss_pt[p]

    for l in lineas:
        for s in semanas:
            modelo_pmp += pulp.lpSum(tp[(p, l)] * X[p][l][s] for p in productos) <= cap_l[l] * Y[l][s]

    for p in productos:
        for l in lineas:
            for s in semanas:
                modelo_pmp += X[p][l][s] == q_pt[p] * N[p][l][s]
                if comp[(p, l)] == 0:
                    modelo_pmp += X[p][l][s] == 0
                    modelo_pmp += N[p][l][s] == 0

    for s in semanas:
        modelo_pmp += pulp.lpSum(I[p][s] for p in productos) <= cap_almacen

    # --- INYECCIÓN DE RESTRICCIONES GENERADAS POR IA ---
    entorno_pulp = {
        'modelo_pmp': modelo_pmp, 'pulp': pulp,
        'X': X, 'N': N, 'I': I, 'Y': Y,
        'tp': tp, 'cap_l': cap_l,
        'productos': productos, 'lineas': lineas, 'semanas': semanas
    }
    for regla in reglas_ia:
        if regla.get('activa', True):
            try:
                exec(regla['codigo_python'], {"__builtins__": {}}, entorno_pulp)
            except Exception as e:
                return {'factible': False, 'mensaje': f"Error de sintaxis en la regla '{regla['texto_usuario']}': {e}"}

    modelo_pmp.solve(pulp.PULP_CBC_CMD(msg=False))

    if pulp.LpStatus[modelo_pmp.status] != 'Optimal':
        return {'factible': False, 'mensaje': 'El modelo PMP se volvió INFACTIBLE al aplicar las restricciones actuales.'}

    # Extraer resultados PMP
    res_prod = []
    pmp_fijo = {(p, s): 0.0 for p in productos for s in semanas}
    for s in semanas:
        for l in lineas:
            for p in productos:
                val_x = pulp.value(X[p][l][s])
                val_n = pulp.value(N[p][l][s])
                pmp_fijo[(p, s)] += val_x
                res_prod.append({
                    'Semana': s, 'Linea': l, 'Producto': p,
                    'Unidades': round(val_x, 2), 'Lotes': int(round(val_n)),
                    'Horas_usadas': round(val_x * tp[(p, l)], 2),
                    'Linea_activa': int(round(pulp.value(Y[l][s])))
                })
    df_res_prod = pd.DataFrame(res_prod)

    res_inv_pt = []
    for s in semanas:
        for p in productos:
            res_inv_pt.append({
                'Semana': s, 'Codigo': p, 'Tipo': 'Producto Terminado',
                'Inventario_Final': round(pulp.value(I[p][s]), 2),
                'Stock_Seguridad': ss_pt[p]
            })
    df_res_inv_pt = pd.DataFrame(res_inv_pt)

    # --- 2. MODELO MRP ---
    modelo_mrp = pulp.LpProblem("MRP_MOBILTEC", pulp.LpMinimize)
    materiales = ['C1', 'C2', 'C3', 'M1', 'M2']

    RB = pulp.LpVariable.dicts("RB", (materiales, semanas), lowBound=0, cat='Continuous')
    IM = pulp.LpVariable.dicts("IM", (materiales, semanas), lowBound=0, cat='Continuous')
    RPL = pulp.LpVariable.dicts("RPL", (materiales, semanas), lowBound=0, cat='Continuous')
    OL = pulp.LpVariable.dicts("OL", (materiales, semanas), lowBound=0, cat='Continuous')
    K = pulp.LpVariable.dicts("K", (materiales, semanas), lowBound=0, cat='Integer')

    mat_info = df_materiales.set_index('Codigo').to_dict('index')
    bom_dict = df_bom.set_index('Componente').to_dict('index')

    modelo_mrp += pulp.lpSum(mat_info[m]['Costo_inv'] * IM[m][s] for m in materiales for s in semanas)

    for c in ['C1', 'C2', 'C3']:
        for s in semanas:
            modelo_mrp += RB[c][s] == pulp.lpSum(bom_dict[c][p] * pmp_fijo[(p, s)] for p in productos)

    for s in semanas:
        modelo_mrp += RB['M1'][s] == 2 * OL['C1'][s]
        modelo_mrp += RB['M2'][s] == 1 * OL['C3'][s]

    for m in materiales:
        lt = int(mat_info[m]['Lead_time'])
        q_m = mat_info[m]['Tamano_lote']
        for idx, s in enumerate(semanas):
            inv_prev = mat_info[m]['Inv_inicial'] if idx == 0 else IM[m][semanas[idx - 1]]
            rp = mat_info[m][f'RP_{s}']
            modelo_mrp += inv_prev + rp + RPL[m][s] - IM[m][s] == RB[m][s]
            modelo_mrp += RPL[m][s] == q_m * K[m][s]

            if idx + 1 > lt:
                s_lanzamiento = semanas[idx - lt]
                modelo_mrp += RPL[m][s] == OL[m][s_lanzamiento]
            else:
                modelo_mrp += RPL[m][s] == 0

            if idx + 1 > 6 - lt:
                modelo_mrp += OL[m][s] == 0

    modelo_mrp.solve(pulp.PULP_CBC_CMD(msg=False))

    if pulp.LpStatus[modelo_mrp.status] != 'Optimal':
        return {'factible': False, 'mensaje': 'El modelo MRP no tiene solución factible con el nuevo plan de producción.'}

    res_mrp, res_inv_mat = [], []
    for m in materiales:
        for s in semanas:
            res_mrp.append({
                'Codigo': m, 'Descripcion': mat_info[m]['Descripcion'], 'Tipo': mat_info[m]['Tipo'],
                'Semana': s, 'Req_Bruto': round(pulp.value(RB[m][s]), 2),
                'Rec_Programada': mat_info[m][f'RP_{s}'],
                'Rec_Planificada': round(pulp.value(RPL[m][s]), 2),
                'Inv_Final': round(pulp.value(IM[m][s]), 2),
                'Orden_Lanzada': round(pulp.value(OL[m][s]), 2),
                'Lead_Time': int(mat_info[m]['Lead_time'])
            })
            res_inv_mat.append({
                'Semana': s, 'Codigo': m, 'Tipo': mat_info[m]['Tipo'],
                'Inventario_Final': round(pulp.value(IM[m][s]), 2),
                'Stock_Seguridad': 0
            })

    return {
        'factible': True,
        'kpis': {
            'costo_total_pmp': round(pulp.value(modelo_pmp.objective), 2),
            'costo_produccion': round(pulp.value(costo_prod), 2),
            'costo_activacion': round(pulp.value(costo_act), 2),
            'costo_inv_pt': round(pulp.value(costo_inv_pt), 2),
            'costo_inv_mrp': round(pulp.value(modelo_mrp.objective), 2),
            'demanda_total': int(sum(dem.values())),
            'produccion_total': int(sum(pmp_fijo.values())),
            'cap_lineas': cap_l
        },
        'produccion': df_res_prod,
        'inventarios': pd.concat([df_res_inv_pt, pd.DataFrame(res_inv_mat)], ignore_index=True),
        'mrp': pd.DataFrame(res_mrp)
    }