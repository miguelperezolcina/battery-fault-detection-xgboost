"""
Features Module
===============
Ingeniería de características: ventaneo temporal y extracción de estadísticas.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Obtiene la lista de columnas de features para el modelo.
    
    Args:
        df: DataFrame con columnas procesadas
    
    Returns:
        Lista de nombres de columnas
    """
    feature_cols = (
        [c for c in df.columns if c.startswith('Vt_')] +
        [c for c in df.columns if c.endswith('_dev')] +
        ['T_avg_slope', 'SOC', 'Vsoc', 'I']
    )
    return feature_cols


def create_windows(
    df: pd.DataFrame,
    window_size: int,
    stride: int = 1,
    feature_cols: Optional[List[str]] = None,
    include_labels: bool = True
) -> Tuple[np.ndarray, ...]:
    """
    Genera ventanas deslizantes sobre el dataset.
    
    Args:
        df: DataFrame preprocesado
        window_size: Tamaño de la ventana temporal
        stride: es el paso entre ventanas
        feature_cols: Columnas de features (si None, se detectan automáticamente)
        include_labels: Si True, incluye etiquetas y grupos
    
    Returns:
        Si include_labels=True: (X_windows, y_labels, groups)
        Si include_labels=False: (X_windows, timestamps)
    """
    if feature_cols is None:
        feature_cols = get_feature_columns(df)
    
    print(f"Generando ventanas (size={window_size}, stride={stride})...")
    print(f"  Features ({len(feature_cols)}): {feature_cols[:5]}...")
    
    windows = []
    
    if include_labels:
        labels = []
        groups = []
        
        for (tc, att_id), group in df.groupby(['TEST_CASE', 'Attempt_ID']):
            data = group[feature_cols].values
            group_labels = group['Label'].values
            n = len(data)
            
            if n < window_size:
                continue
            
            for i in range(0, n - window_size + 1, stride):
                windows.append(data[i:i + window_size])
                labels.append(group_labels[i + window_size - 1])
                groups.append(att_id)
        
        return np.array(windows), np.array(labels), np.array(groups)
    
    else:
        timestamps = []
        data = df[feature_cols].values
        times = df['time'].values
        n = len(data)
        
        if n < window_size:
            return None, None
        
        for i in range(0, n - window_size + 1, stride):
            windows.append(data[i:i + window_size])
            timestamps.append(times[i + window_size - 1])
        
        return np.array(windows), np.array(timestamps)


def extract_statistics(X: np.ndarray) -> np.ndarray:
    """
    Extrae estadísticas sobre las ventanas temporales.
    
    Para cada ventana, calcula:
    - Mean: Media de cada feature
    - Std: Desviación estándar
    - Slope: Diferencia entre último y primer valor
    - Last: Último valor
    - Min: Mínimo
    - Max: Máximo
    
    Args:
        X: Array de ventanas (n_samples, window_size, n_features)
    
    Returns:
        Array de features (n_samples, n_features * 6)
    """
    mean_f = np.mean(X, axis=1)
    std_f = np.std(X, axis=1)
    slope_f = X[:, -1, :] - X[:, 0, :]
    last_f = X[:, -1, :]
    min_f = np.min(X, axis=1)
    max_f = np.max(X, axis=1)
    
    return np.concatenate([mean_f, std_f, slope_f, last_f, min_f, max_f], axis=1)


def get_feature_names(base_cols: Optional[List[str]] = None) -> List[str]:
    """
    Genera los nombres de las features para el modelo entrenado.
    
    Args:
        base_cols: Columnas base (si None, usa las por defecto)
    
    Returns:
        Lista de nombres de features
    """
    if base_cols is None:
        base_cols = []
        base_cols.extend([f'Vt_{i}' for i in range(1, 10)])
        base_cols.extend([f'T_{i}_dev' for i in range(1, 10)])
        base_cols.append('T_avg_slope')
        base_cols.append('SOC')
        base_cols.append('Vsoc')
        base_cols.append('I')
    
    stats = ['Mean', 'Std', 'Slope', 'Last', 'Min', 'Max']
    feature_names = []
    
    for stat in stats:
        for col in base_cols:
            feature_names.append(f"{stat}_{col}")
    
    return feature_names
