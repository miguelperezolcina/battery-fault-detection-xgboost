#!/usr/bin/env python3
"""
Inference Script - XGBoost Pipeline v5
=======================================
Script de inferencia para nuevos experimentos.

Acepta un ensayo completo en formato crudo (CSV exportado de Simulink Test
Manager, columnas T_i, I_i, SOC_i, ...) o ya preprocesado (CSV/Parquet con
T_*, Vt_*, SOC, Vsoc, I) y predice la clase en cada instante.

Uso:
    python inference.py <archivo_datos> [--output OUTPUT_DIR]

Ejemplo:
    python inference.py data/examples/raw_example_1.csv
    python inference.py datos_nuevos.csv --output results/
"""

import os
import sys
import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from core import (
    create_windows,
    extract_statistics,
    get_feature_names,
    load_config,
    load_model,
    preprocess_raw_data,
    preprocess_inference_data,
)
from core.utils import ensure_dir, resolve_path

# Tiempo donde empieza la fase activa (corriente)
ACTIVE_PHASE_START = 50

# Descripción de los 32 Test Cases (1-16 descarga, 17-32 carga)
TEST_CASE_DESC = {
    1:  "Descarga, sin faltas",
    2:  "Descarga, falta en 1er string",
    3:  "Descarga, falta en 1er y 2º string",
    4:  "Descarga, falta en 1er, 2º y 3er string",
    5:  "Descarga, falta en 1er y 3er string",
    6:  "Descarga, falta en 2º string",
    7:  "Descarga, falta en 2º y 3er string",
    8:  "Descarga, falta en 3er string",
    9:  "Descarga, falta en bornes",
    10: "Descarga, falta en 1er string y en bornes",
    11: "Descarga, falta en 1er, 2º string y en bornes",
    12: "Descarga, falta en 1er, 2º y 3er string y en bornes",
    13: "Descarga, falta en 1er y 3er string y en bornes",
    14: "Descarga, falta en 2º string y en bornes",
    15: "Descarga, falta en 2º y 3er string y en bornes",
    16: "Descarga, falta en 3er string y en bornes",
    17: "Carga, sin faltas",
    18: "Carga, falta en 1er string",
    19: "Carga, falta en 1er y 2º string",
    20: "Carga, falta en 1er, 2º y 3er string",
    21: "Carga, falta en 1er y 3er string",
    22: "Carga, falta en 2º string",
    23: "Carga, falta en 2º y 3er string",
    24: "Carga, falta en 3er string",
    25: "Carga, falta en bornes",
    26: "Carga, falta en 1er string y en bornes",
    27: "Carga, falta en 1er, 2º string y en bornes",
    28: "Carga, falta en 1er, 2º y 3er string y en bornes",
    29: "Carga, falta en 1er y 3er string y en bornes",
    30: "Carga, falta en 2º string y en bornes",
    31: "Carga, falta en 2º y 3er string y en bornes",
    32: "Carga, falta en 3er string y en bornes",
}

def describe_case(tc: int) -> str:
    return TEST_CASE_DESC.get(int(tc), f"Clase {int(tc)} (desconocida)")



def load_data(path: str) -> pd.DataFrame:
    """Carga datos desde CSV o Parquet."""
    print(f"Cargando datos: {path}")
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"Archivo no encontrado: {path}")
    
    if path.endswith('.parquet'):
        return pd.read_parquet(path)
    elif path.endswith('.csv'):
        try:
            df = pd.read_csv(path, sep=';')
            if len(df.columns) < 5:
                df = pd.read_csv(path, sep=',')
        except Exception:
            df = pd.read_csv(path)
        return df
    else:
        raise ValueError(f"Formato no soportado: {path}")


def detect_data_format(df: pd.DataFrame) -> str:
    """Detecta si los datos son crudos o ya preprocesados."""
    has_vt = any(c.startswith('Vt_') for c in df.columns)
    has_soc = 'SOC' in df.columns
    has_i_cols = any(c.startswith('I_') for c in df.columns)
    
    if has_vt and has_soc and not has_i_cols:
        return 'processed'
    else:
        return 'raw'


def run_inference(
    df: pd.DataFrame,
    model: xgb.Booster,
    window_size: int,
    feature_names: list
) -> tuple:
    """Ejecuta inferencia sobre los datos."""
    print(f"Ejecutando inferencia (window_size={window_size})...")
    
    X_win, timestamps = create_windows(df, window_size, stride=1, include_labels=False)
    
    if X_win is None:
        raise ValueError(f"Datos insuficientes para ventana de tamaño {window_size}")
    
    X = extract_statistics(X_win)
    
    print(f"  -> Ventanas generadas: {X_win.shape}")
    print(f"  -> Features extraídas: {X.shape}")
    
    dtest = xgb.DMatrix(X)
    dtest.feature_names = feature_names
    
    preds_raw = model.predict(dtest)
    
    if len(preds_raw.shape) > 1 and preds_raw.shape[1] > 1:
        y_pred = np.argmax(preds_raw, axis=1)
    else:
        y_pred = preds_raw.astype(int)
    
    y_pred_adjusted = y_pred + 1
    
    return timestamps, y_pred_adjusted


def plot_predictions(
    timestamps: np.ndarray,
    predictions: np.ndarray,
    title: str,
    save_path: str,
    active_start: float = ACTIVE_PHASE_START
) -> None:
    """
    Genera la gráfica de la predicción a lo largo del ensayo.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Máscara para fase activa
    valid_mask = timestamps > active_start
    
    # Predicción en fase activa
    if valid_mask.any():
        ax.plot(timestamps[valid_mask], predictions[valid_mask], 'b-', 
                label='Predicción del modelo', linewidth=1.5, alpha=0.8)
    
    # Fase Baseline (opcional, en gris punteado para contexto)
    baseline_mask = timestamps <= active_start
    if baseline_mask.any():
        ax.plot(timestamps[baseline_mask], predictions[baseline_mask], 'k:', 
                label='Baseline', alpha=0.3)
    
    # Configuración de ejes
    ax.set_xlabel('Tiempo (s)', fontsize=12)
    ax.set_ylabel('Clase (1-32)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylim(0, 33)
    ax.set_xlim(timestamps.min(), timestamps.max())
    ax.grid(True, alpha=0.3)
    
    # Anotaciones
    if valid_mask.any():
        active_preds = predictions[valid_mask]
        active_times = timestamps[valid_mask]
        
        # Detectar régimen y falla
        final_class = int(active_preds[-1])
        is_discharge = final_class <= 16
        normal_class = 1 if is_discharge else 17

        
        # Detectar punto de falla (cambio estable respecto a normal)
        fault_detected = False
        for i in range(len(active_preds) - 3):
            pred = active_preds[i]
            if pred != normal_class:
                if np.mean(active_preds[i:i+4] != normal_class) > 0.75:
                    fault_time = active_times[i]
                    fault_class = pred
                    
                    # Línea vertical roja en falla
                    ax.axvline(x=fault_time, color='red', linestyle='--', alpha=0.8)
                    
                    # Texto simple sin emojis (para evitar warnings)
                    ax.annotate(f'Falta: Clase {int(fault_class)}',
                               xy=(fault_time, fault_class),
                               xytext=(fault_time + 10, fault_class + 5),
                               color='red', fontweight='bold',
                               arrowprops=dict(arrowstyle='->', color='red'))
                    fault_detected = True
                    break
        
        # Línea de referencia (lo que debería ser si fuera normal)
        # ax.axhline(y=normal_class, color='green', linestyle='--', alpha=0.3, label='Normal Esperado')

    ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"📊 Gráfica guardada: {save_path}")
    plt.close()


def print_summary(predictions: np.ndarray, timestamps: np.ndarray,
                  active_start: float = ACTIVE_PHASE_START) -> dict:
    """
    Resumen de la predicción:
    - Solo fase activa (t > active_start)
    - Clase final = última ventana
    - Régimen y clase normal esperada:
        Descarga: 1..16 (normal=1)
        Carga:    17..32 (normal=17)
    """
    active_mask = timestamps > active_start
    active_preds = predictions[active_mask]
    active_times = timestamps[active_mask]

    print("\n" + "=" * 60)
    print("RESUMEN DE DETECCIÓN (Fase Activa: t > 50s)")
    print("=" * 60)

    if len(active_preds) == 0:
        print("No hay datos en la fase activa.")
        return {}

    # Clase final = última ventana
    final_class = int(active_preds[-1])
    final_time = float(active_times[-1])

    # Régimen según clase final
    is_discharge = final_class <= 16
    regime_name = "DESCARGA" if is_discharge else "CARGA"
    normal_class = 1 if is_discharge else 17

    print(f"\nRégimen detectado: {regime_name}")
    print(f"Clase normal esperada: {normal_class}")

    # Estadísticas en fase activa
    total_active = len(active_preds)
    normal_count = int(np.sum(active_preds == normal_class))
    fault_count = total_active - normal_count

    print(f"\nEstadísticas (fase activa):")
    print(f"  Total predicciones: {total_active}")
    print(f"  Normal (clase {normal_class}): {normal_count} ({100*normal_count/total_active:.1f}%)")
    print(f"  Falta: {fault_count} ({100*fault_count/total_active:.1f}%)")

    # Resultado final (última ventana)
    print(f"\nClase final (última ventana): {final_class}  -> {describe_case(final_class)}")
    print(f"Tiempo final: t = {final_time:.1f}s")

    # Primer instante de falla "estable" (>75% de las 4 ventanas siguientes)
    fault_detected = False
    fault_time = None
    fault_class = None

    if fault_count > 0:
        for i in range(len(active_preds) - 3):
            pred = int(active_preds[i])
            if pred != normal_class:
                next_preds = active_preds[i:i+4]
                if np.mean(next_preds != normal_class) > 0.75:
                    fault_detected = True
                    fault_time = float(active_times[i])
                    fault_class = pred
                    print(f"\nFalta detectada (primera estable):")
                    print(f"  Tiempo: t = {fault_time:.1f}s")
                    print(f"  Clase:  {fault_class} -> {describe_case(fault_class)}")
                    break

    if not fault_detected and final_class == normal_class:
        print("\nSin falta detectada en fase activa.")

    baseline_count = int(np.sum(timestamps <= active_start))
    print(f"\nNota: {baseline_count} predicciones en baseline (t ≤ {active_start}s) ignoradas")

    return {
        "regime": regime_name,
        "normal_class": normal_class,
        "total_predictions": total_active,
        "normal_count": normal_count,
        "fault_count": fault_count,
        "final_time": final_time,
        "final_class": final_class,
        "final_desc": describe_case(final_class),
        "fault_detected": fault_detected,
        "fault_time": fault_time,
        "fault_class": fault_class,
        "fault_desc": (describe_case(fault_class) if fault_class is not None else None),
    }



def main():
    parser = argparse.ArgumentParser(description="Inferencia XGBoost v5")
    parser.add_argument('file', help='Ruta al archivo de datos (CSV o Parquet)')
    parser.add_argument(
        '--config',
        default=str(PROJECT_ROOT / 'config.yaml'),
        help='Ruta al archivo de configuración'
    )
    parser.add_argument(
        '--model',
        default=None,
        help='Ruta al modelo (por defecto usa la del config)'
    )
    parser.add_argument(
        '--output',
        default='results',
        help='Directorio de salida para resultados (por defecto: results/)'
    )
    args = parser.parse_args()
    
    # Cargar configuración
    config = load_config(args.config)
    paths = config['paths']
    windowing = config['windowing']
    
    print("=" * 60)
    print(" XGBoost Pipeline v5 - Inferencia")
    print("=" * 60)
    
    # 1. Cargar datos
    df_input = load_data(args.file)
    
    # 2. Detectar formato y preprocesar
    data_format = detect_data_format(df_input)
    print(f"Formato detectado: {data_format}")
    
    if data_format == 'raw':
        df_processed = preprocess_raw_data(df_input)
    else:
        df_processed = df_input
    
    # 3. Añadir features derivadas
    df = preprocess_inference_data(df_processed)
    
    print(f"Datos preparados: {len(df)} filas")
    
    # 4. Cargar modelo
    model_path = args.model or os.path.join(resolve_path(paths['output_dir']), paths['model_file'])
    print(f"Cargando modelo: {model_path}")
    model = load_model(model_path)
    
    # 5. Configuración
    window_size = windowing.get('window_size', 20)
    feature_names = get_feature_names()
    
    # 6. Ejecutar inferencia
    timestamps, predictions = run_inference(df, model, window_size, feature_names)
    
    # 7. Mostrar resumen (solo fase activa)
    result = print_summary(predictions, timestamps)
    
    # 8. Guardar gráfica
    output_dir = args.output
    ensure_dir(output_dir)
    
    base_name = Path(args.file).stem
    # Eliminar espacios para evitar problemas
    clean_base_name = base_name.replace(" ", "_")
    plot_path = os.path.join(output_dir, f'{clean_base_name}_prediccion.png')
    
    plot_predictions(
        timestamps, 
        predictions,
        f'Predicción: {base_name}',
        plot_path
    )
    
    # 9. Guardar predicciones en CSV
    results_df = pd.DataFrame({
        'time': timestamps,
        'prediction': predictions,
        'fase': ['baseline' if t <= ACTIVE_PHASE_START else 'activa' for t in timestamps],
        'valido': timestamps > ACTIVE_PHASE_START
    })
    results_path = os.path.join(output_dir, f'{clean_base_name}_resultados.csv')
    results_df.to_csv(results_path, index=False)
    print(f"💾 Resultados guardados: {results_path}")
    
    print("\n" + "=" * 60)
    print("✅ ¡Inferencia completada!")
    print("=" * 60)


if __name__ == "__main__":
    main()
