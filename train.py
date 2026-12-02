#!/usr/bin/env python3
"""
Train Script - XGBoost Pipeline v5
===================================
Entrena el modelo final y lo evalúa sobre simulaciones NO vistas.

El split train/test se hace a nivel de SIMULACIÓN (Attempt_ID), estratificado
por TEST_CASE. Así ninguna ventana de una simulación de test aparece en
entrenamiento: con ventanas solapadas (stride < window_size), un split
aleatorio por ventana filtraría información y sobreestimaría las métricas.

Uso:
    python train.py [--config CONFIG] [--params PARAMS]

Ejemplos:
    # Parámetros por defecto de config.yaml
    python train.py

    # Parámetros optimizados por Optuna
    python train.py --params models/optimized_params.yaml
"""

import os
import sys
import argparse
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from core import (
    preprocess_pipeline,
    create_windows,
    extract_statistics,
    get_feature_names,
    create_model,
    train_model,
    evaluate_model,
    load_config,
    save_model,
    get_device,
)
from core.model import plot_confusion_matrix, plot_feature_importance
from core.utils import ensure_dir, save_config, resolve_path


def load_dataset(path: str) -> pd.DataFrame:
    """Carga el dataset desde parquet."""
    print(f"Cargando dataset: {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset no encontrado: {path}\n"
            "Descárgalo de la Release del repositorio y colócalo en data/ (ver README)."
        )
    return pd.read_parquet(path)


def merge_configs(base_config: dict, params_config: dict) -> dict:
    """Fusiona la configuración base con los parámetros optimizados."""
    merged = base_config.copy()
    if 'model' in params_config:
        merged['model'].update(params_config['model'])
    if 'windowing' in params_config:
        merged['windowing'].update(params_config['windowing'])
    return merged


def split_by_simulation(df: pd.DataFrame, test_size: float, random_state: int):
    """
    Reparte las simulaciones (Attempt_ID) entre train y test, estratificando
    por TEST_CASE para que todas las clases estén representadas en test.

    Returns:
        (ids_train, ids_test): conjuntos de Attempt_ID
    """
    sims = df[['Attempt_ID', 'TEST_CASE']].drop_duplicates('Attempt_ID')
    ids_train, ids_test = train_test_split(
        sims['Attempt_ID'],
        test_size=test_size,
        stratify=sims['TEST_CASE'],
        random_state=random_state,
    )
    return set(ids_train), set(ids_test)


def main():
    parser = argparse.ArgumentParser(description="Entrenar modelo XGBoost v5")
    parser.add_argument('--config', default=str(PROJECT_ROOT / 'config.yaml'),
                        help='Ruta al archivo de configuración base')
    parser.add_argument('--params', default=None,
                        help='Ruta a parámetros optimizados (opcional)')
    args = parser.parse_args()

    config = load_config(args.config)
    if args.params and os.path.exists(args.params):
        print(f"📥 Cargando parámetros optimizados: {args.params}")
        config = merge_configs(config, load_config(args.params))

    paths = config['paths']
    model_config = config['model']
    training_config = config.get('training', {})
    windowing_config = config['windowing']
    prep = config.get('preprocessing', {})
    fault = prep.get('fault_detection', {})

    print("=" * 60)
    print("XGBoost Pipeline v5 - Entrenamiento")
    print("=" * 60)

    # 1. Cargar y preprocesar datos
    df = load_dataset(resolve_path(paths['dataset']))
    df = preprocess_pipeline(
        df,
        discharge_range=tuple(prep.get('discharge_range', [1, 16])),
        charge_range=tuple(prep.get('charge_range', [17, 32])),
        fault_time_threshold=fault.get('time_threshold', 55),
        vt_jump_threshold=fault.get('vt_jump_threshold', 0.05),
        temp_slope_threshold=fault.get('temp_slope_threshold', 0.00015),
    )
    print(f"Dataset preprocesado: {len(df)} filas, {df['Attempt_ID'].nunique()} simulaciones")

    # 2. Split por simulación (antes de generar ventanas)
    test_size = training_config.get('test_size', 0.15)
    random_state = training_config.get('random_state', 42)
    ids_train, ids_test = split_by_simulation(df, test_size, random_state)
    df_train = df[df['Attempt_ID'].isin(ids_train)]
    df_test = df[df['Attempt_ID'].isin(ids_test)]
    print(f"   - Simulaciones train: {len(ids_train)} | test: {len(ids_test)}")

    # 3. Ventanas y features
    window_size = windowing_config['window_size']
    stride = windowing_config.get('stride_train', 5)

    print(f"\n📊 Configuración de entrenamiento:")
    print(f"   - Window size: {window_size}")
    print(f"   - Stride: {stride}")
    print(f"   - n_estimators: {model_config.get('n_estimators', 300)}")
    print(f"   - learning_rate: {model_config.get('learning_rate', 0.1)}")
    print(f"   - max_depth: {model_config.get('max_depth', 6)}")

    Xw_train, y_train_raw, _ = create_windows(df_train, window_size, stride)
    Xw_test, y_test_raw, _ = create_windows(df_test, window_size, stride)
    X_train, X_test = extract_statistics(Xw_train), extract_statistics(Xw_test)
    del Xw_train, Xw_test
    y_train, y_test = y_train_raw - 1, y_test_raw - 1  # 1-32 -> 0-31

    print(f"\n📦 Ventanas -> train: {X_train.shape} | test: {X_test.shape}")

    # 4. Entrenar (el set de test NO se usa durante el entrenamiento)
    print("\n🚀 Entrenando modelo...")
    device = get_device()
    model = create_model(model_config, device=device)
    model = train_model(model, X_train, y_train)

    # 5. Evaluar sobre simulaciones no vistas
    print("\n" + "=" * 60)
    print("📈 MÉTRICAS EN TEST (simulaciones no vistas)")
    print("=" * 60)
    results = evaluate_model(model, X_test, y_test)
    accuracy = accuracy_score(y_test, results['predictions'])
    print(f"\n✅ Accuracy:    {accuracy:.4f}")
    print(f"✅ F1 Weighted: {results['f1_weighted']:.4f}")
    print(f"✅ F1 Macro:    {results['f1_macro']:.4f}")
    print("\n" + results['classification_report'])

    # 6. Guardar artefactos
    output_dir = ensure_dir(resolve_path(paths['output_dir']))
    figures_dir = ensure_dir(resolve_path(paths.get('figures_dir', paths['output_dir'])))

    save_model(model, os.path.join(output_dir, paths['model_file']), get_feature_names())
    plot_confusion_matrix(results['confusion_matrix'],
                          os.path.join(figures_dir, 'confusion_matrix.png'))
    try:
        plot_feature_importance(model, 'gain',
                                save_path=os.path.join(figures_dir, 'feature_importance_gain.png'))
        plot_feature_importance(model, 'weight',
                                save_path=os.path.join(figures_dir, 'feature_importance_weight.png'))
    except Exception as e:
        print(f"⚠️  No se pudo generar gráfica de importancia: {e}")

    with open(os.path.join(output_dir, 'classification_report.txt'), 'w') as f:
        f.write("Test set: simulaciones no vistas (split por Attempt_ID)\n")
        f.write("Clases mostradas 0-31 = TEST_CASE 1-32\n\n")
        f.write(results['classification_report'])

    summary = {
        'model': model_config,
        'windowing': windowing_config,
        'split': {
            'level': 'simulation (Attempt_ID), stratified by TEST_CASE',
            'test_size': test_size,
            'random_state': random_state,
            'n_sim_train': len(ids_train),
            'n_sim_test': len(ids_test),
            'n_windows_train': int(len(y_train)),
            'n_windows_test': int(len(y_test)),
        },
        'metrics_test': {
            'accuracy': float(accuracy),
            'f1_weighted': float(results['f1_weighted']),
            'f1_macro': float(results['f1_macro']),
        },
    }
    save_config(summary, os.path.join(output_dir, paths.get('config_file', 'training_summary.yaml')))

    print("\n" + "=" * 60)
    print("✅ ¡Entrenamiento completado!")
    print(f"📁 Artefactos en: {output_dir} y {figures_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
