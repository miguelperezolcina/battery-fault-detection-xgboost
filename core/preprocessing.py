"""
Preprocessing Module
====================
Funciones de preprocesamiento del dataset.
Implementadas UNA SOLA VEZ y reutilizadas en todo el pipeline.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional


def label_dataset(
    df: pd.DataFrame,
    discharge_range: Tuple[int, int] = (1, 16),
    charge_range: Tuple[int, int] = (17, 32),
    fault_time_threshold: float = 55.0,
    vt_jump_threshold: float = 0.05,
    temp_slope_threshold: float = 0.00015
) -> pd.DataFrame:
    """
    Etiquetado del dataset considerando dos regímenes:
    - Descarga (discharge_range, I > 0): el caso sano es el primer valor del rango
    - Carga (charge_range, I < 0): el caso sano es el primer valor del rango

    Cada simulación con falta empieza en el estado sano de su régimen; a partir
    del instante en que se detecta la falla, las filas pasan a la clase TEST_CASE.
    
    Args:
        df: DataFrame con columnas TEST_CASE, time, Vt_*, T_*
        discharge_range: Rango de TEST_CASE para descarga (inclusive)
        charge_range: Rango de TEST_CASE para carga (inclusive)
        fault_time_threshold: Tiempo mínimo para detectar falla
        vt_jump_threshold: Umbral para saltos en Vt
        temp_slope_threshold: Umbral para cambios térmicos
    
    Returns:
        DataFrame con columnas Label y Attempt_ID añadidas
    """
    print("Etiquetando dataset...")
    
    df = df.copy()
    df['Label'] = df['TEST_CASE']
    df['Attempt_ID'] = (df['time'] == 0).cumsum()
    
    vt_cols = [c for c in df.columns if c.startswith('Vt_')]
    temp_cols = [c for c in df.columns if c.startswith('T_')]
    
    labeled_chunks = []
    
    for (test_case, attempt_id), group in df.groupby(['TEST_CASE', 'Attempt_ID']):
        group = group.copy()
        
        # Determinar el estado "Normal" base para este grupo
        if discharge_range[0] <= test_case <= discharge_range[1]:
            base_normal = discharge_range[0]
        elif charge_range[0] <= test_case <= charge_range[1]:
            base_normal = charge_range[0]
        else:
            base_normal = discharge_range[0]  # Fallback
            
        is_normal_case = (test_case == base_normal)
        
        if is_normal_case:
            group['Label'] = base_normal
        else:
            # Es un caso de falla, buscamos dónde empieza
            group['Label'] = base_normal
            
            fault_idx = None
            if (group['time'] > fault_time_threshold).any():
                # Detección por saltos en la variación de temperatura (Vt, mK/s)
                vt_diffs = group[vt_cols].diff().abs().max(axis=1)
                vt_jumps = vt_diffs[
                    (group['time'] > fault_time_threshold) & 
                    (vt_diffs > vt_jump_threshold)
                ]
                
                # Detección por cambios térmicos (T)
                t_mean = group[temp_cols].mean(axis=1)
                t_slope = t_mean.diff()
                t_slope_change = t_slope.diff().abs()
                temp_events = t_slope_change[
                    (group['time'] > fault_time_threshold) & 
                    (t_slope_change > temp_slope_threshold)
                ]
                
                candidates = []
                if not vt_jumps.empty:
                    candidates.append(vt_jumps.index[0])
                if not temp_events.empty:
                    candidates.append(temp_events.index[0])
                
                if candidates:
                    fault_idx = min(candidates)
                else:
                    # Fallback para casos difíciles
                    active = group[group['time'] > 51]
                    if not active.empty and active[vt_cols].max().max() < 5.0:
                        st = group[group['time'] == 51]
                        if not st.empty:
                            fault_idx = st.index[0]
            
            if fault_idx is not None and fault_idx in group.index:
                group.loc[fault_idx:, 'Label'] = test_case
                
        labeled_chunks.append(group)
        
    return pd.concat(labeled_chunks, ignore_index=False)


def filter_undetected(
    df: pd.DataFrame,
    discharge_range: Tuple[int, int] = (1, 16),
    charge_range: Tuple[int, int] = (17, 32)
) -> pd.DataFrame:
    """
    Filtra casos donde la falla no fue detectada correctamente.
    
    Args:
        df: DataFrame etiquetado con Label
        discharge_range: Rango de TEST_CASE para descarga
        charge_range: Rango de TEST_CASE para carga
    
    Returns:
        DataFrame filtrado
    """
    print("Filtrando casos no detectados...")
    
    max_lbl = df.groupby(['TEST_CASE', 'Attempt_ID'])['Label'].max()
    
    # Casos de descarga (2-16) en los que nunca se detectó la falla (quedaron en 1, caso sano)
    discharge_fault_cases = range(discharge_range[0] + 1, discharge_range[1] + 1)
    missed_discharge = max_lbl[
        (max_lbl.index.get_level_values('TEST_CASE').isin(discharge_fault_cases)) & 
        (max_lbl == discharge_range[0])
    ]
    
    # Casos de carga (18-32) en los que nunca se detectó la falla (quedaron en 17, caso sano)
    charge_fault_cases = range(charge_range[0] + 1, charge_range[1] + 1)
    missed_charge = max_lbl[
        (max_lbl.index.get_level_values('TEST_CASE').isin(charge_fault_cases)) & 
        (max_lbl == charge_range[0])
    ]
    
    missed_indices = missed_charge.index.union(missed_discharge.index)
    
    if not missed_indices.empty:
        print(f"  -> Eliminando {len(missed_indices)} intentos con falla no detectada.")
        valid = max_lbl[~max_lbl.index.isin(missed_indices)].index
        df = df.set_index(['TEST_CASE', 'Attempt_ID']).loc[valid].reset_index()
    
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Añadir características derivadas al dataset:
    - T_avg: Temperatura media
    - T_*_dev: Desviación de cada sensor respecto a la media
    - T_avg_slope: Pendiente de la temperatura media
    
    Args:
        df: DataFrame con columnas T_*
    
    Returns:
        DataFrame con features añadidas
    """
    print("Calculando features adicionales...")
    
    df = df.copy()
    temp_cols = [c for c in df.columns if c.startswith('T_') and not c.endswith('_dev')]
    
    # Temperatura media
    df['T_avg'] = df[temp_cols].mean(axis=1)
    
    # Desviaciones respecto a la media
    for col in temp_cols:
        df[f'{col}_dev'] = df[col] - df['T_avg']
    
    # Pendiente de temperatura media (por intento)
    df['T_avg_slope'] = df.groupby('Attempt_ID')['T_avg'].diff().fillna(0)
    
    return df


def preprocess_pipeline(
    df: pd.DataFrame,
    discharge_range: Tuple[int, int] = (1, 16),
    charge_range: Tuple[int, int] = (17, 32),
    **kwargs
) -> pd.DataFrame:
    """
    Pipeline completo de preprocesamiento.
    
    Args:
        df: DataFrame crudo
        discharge_range: Rango de TEST_CASE para descarga
        charge_range: Rango de TEST_CASE para carga
        **kwargs: Parámetros adicionales para label_dataset
    
    Returns:
        DataFrame preprocesado
    """
    df = label_dataset(df, discharge_range=discharge_range, charge_range=charge_range, **kwargs)
    df = filter_undetected(df, discharge_range=discharge_range, charge_range=charge_range)
    df = add_features(df)
    return df


def preprocess_inference_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocesa datos para inferencia (sin etiquetado).
    Calcula las mismas features derivadas que en entrenamiento.
    
    Args:
        df: DataFrame con columnas T_*, Vt_*, SOC, Vsoc, I, time
    
    Returns:
        DataFrame con features calculadas
    """
    df = df.copy()
    
    # Verificar columnas requeridas
    temp_cols = [f'T_{i}' for i in range(1, 10)]
    vt_cols = [f'Vt_{i}' for i in range(1, 10)]
    required = temp_cols + vt_cols + ['SOC', 'Vsoc', 'I', 'time']
    
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")
    
    # Temperatura media y desviaciones
    df['T_avg'] = df[temp_cols].mean(axis=1)
    for col in temp_cols:
        df[f'{col}_dev'] = df[col] - df['T_avg']
    
    # Pendiente (asumimos serie temporal continua)
    df['T_avg_slope'] = df['T_avg'].diff().fillna(0)
    
    return df


def preprocess_raw_data(df: pd.DataFrame, cell_capacity: float = 3.5) -> pd.DataFrame:
    """
    Preprocesa datos crudos del simulador/experimento.
    Convierte formato raw (T_1, I_1, SOC_1, etc.) al formato del modelo.
    
    Args:
        df: DataFrame crudo con columnas como T_1, I_1, SOC_1, time, etc.
        cell_capacity: Capacidad de las celdas en Ah (default 3.5)
    
    Returns:
        DataFrame con formato: time, T_*, Vt_*, SOC, Vsoc, I
    """
    print("Preprocesando datos crudos...")
    
    result = pd.DataFrame()
    result['time'] = df['time'].values
    
    # ---------- TEMPERATURAS Y VARIACIONES ----------
    for i in range(1, 10):
        t_col = f'T_{i}'
        if t_col not in df.columns:
            raise ValueError(f"Columna {t_col} no encontrada en datos crudos")
        
        result[t_col] = df[t_col].values
        # Variación de temperatura (Vt) = diff * 1000
        result[f'Vt_{i}'] = (df[t_col] - df[t_col].shift(1)) * 1000.0
    
    # Rellenar NaN en primera fila de Vt
    vt_cols = [f'Vt_{i}' for i in range(1, 10)]
    result.loc[0, vt_cols] = 0.0
    
    # ---------- CORRIENTE TOTAL ----------
    i_cols = [c for c in df.columns if c.startswith('I_')]
    if i_cols:
        result['I'] = df[i_cols].sum(axis=1).astype(float)
    else:
        # Fallback si solo hay columna I
        if 'I' in df.columns:
            result['I'] = df['I'].astype(float)
        else:
            raise ValueError("No se encontraron columnas de corriente (I_* o I)")
    
    # Umbral de ruido (corrientes muy pequeñas = 0)
    result.loc[(result['I'] >= -0.5) & (result['I'] <= 0.5), 'I'] = 0.0
    
    # ---------- SOC ----------
    Cn = cell_capacity  # Capacidad de celdas (Ah)
    
    # Vsoc = variación de SOC por segundo (negativo si I>0 descarga)
    result['Vsoc'] = - (1.0 / (3.0 * Cn * 3600.0)) * result['I']
    
    # SOC base según signo de corriente en t=50
    idx_50 = (result['time'] - 50).abs().idxmin()
    I_50 = float(result.loc[idx_50, 'I'])
    
    # Si I > 0 en t=50 → descarga (SOC inicial = 1.0)
    # Si I <= 0 en t=50 → carga (SOC inicial = 0.0)
    SOC0 = 1.0 if I_50 > 0 else 0.0
    
    result['SOC'] = np.nan
    
    # SOC fijo hasta t=50
    mask_base = (result['time'] >= 1) & (result['time'] <= 50)
    result.loc[mask_base, 'SOC'] = SOC0
    
    # SOC integrado después de t=50 (sumar Vsoc, que ya tiene el signo correcto)
    mask_after = result['time'] > 50
    result.loc[mask_after, 'SOC'] = SOC0 + result.loc[mask_after, 'Vsoc'].cumsum()
    
    # SOC en t=0
    result.loc[result['time'] == 0, 'SOC'] = SOC0
    
    # ---------- ORDEN FINAL ----------
    t_cols = [f'T_{i}' for i in range(1, 10)]
    final_cols = ['time'] + t_cols + vt_cols + ['SOC', 'Vsoc', 'I']
    result = result[final_cols]
    
    print(f"  -> Datos preprocesados: {len(result)} filas, {len(result.columns)} columnas")
    print(f"  -> SOC inicial: {SOC0} ({'descarga' if SOC0 == 1.0 else 'carga'})")
    
    return result

