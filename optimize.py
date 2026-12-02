#!/usr/bin/env python3
"""
Optimize Script - XGBoost Pipeline v5
======================================
Script de optimización de hiperparámetros con Optuna.
Validación cruzada agrupada por simulación (StratifiedGroupKFold): ninguna
simulación aparece a la vez en entrenamiento y validación.
Métrica objetivo: precisión ponderada (reducir falsas alarmas).

Uso:
    python optimize.py [--config CONFIG_PATH] [--n-trials N]

Ejemplo:
    python optimize.py --n-trials 50
"""

import os
import sys
import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import optuna
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import precision_score

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from core import (
    preprocess_pipeline,
    create_windows,
    extract_statistics,
    create_model,
    train_model,
    load_config,
    get_device,
)
from core.utils import ensure_dir, save_config, resolve_path


def load_dataset(path: str) -> pd.DataFrame:
    """Carga el dataset desde parquet."""
    print(f"Cargando dataset: {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset no encontrado: {path}")
    return pd.read_parquet(path)


def create_objective(df: pd.DataFrame, n_folds: int, device: str, stride: int):
    """
    Crea la función objetivo para Optuna.
    
    Args:
        df: DataFrame preprocesado
        n_folds: Número de folds para CV
        device: Dispositivo a usar (cuda/cpu)
        stride: Stride para generación de ventanas
    
    Returns:
        Función objetivo
    """
    def objective(trial):
        # Hiperparámetros a optimizar
        window_size = trial.suggest_int('window_size', 20, 80, step=10)
        
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 200, 500, step=100),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
            'max_depth': trial.suggest_int('max_depth', 3, 8),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
            'objective': 'multi:softmax',
            'num_class': 32,
            'tree_method': 'hist',
        }
        
        # Generar ventanas con stride configurado
        X_win, y_raw, groups = create_windows(df, window_size, stride=stride)
        
        if len(y_raw) < 500:
            raise optuna.exceptions.TrialPruned()
        
        X = extract_statistics(X_win)
        y = y_raw - 1  # 1-32 -> 0-31
        
        if len(np.unique(y)) < 2:
            raise optuna.exceptions.TrialPruned()
        
        # Validación cruzada
        sgkf = StratifiedGroupKFold(n_splits=n_folds)
        scores = []
        
        for train_idx, val_idx in sgkf.split(X, y, groups=groups):
            model = create_model(params, device=device)
            model = train_model(model, X[train_idx], y[train_idx])
            preds = model.predict(X[val_idx])
            # Optimizamos PRECISION para reducir falsos positivos
            scores.append(precision_score(y[val_idx], preds, average='weighted', zero_division=0))
        
        return np.mean(scores)
    
    return objective


def main():
    parser = argparse.ArgumentParser(description="Optimizar hiperparámetros XGBoost v5")
    parser.add_argument(
        '--config', 
        default=str(PROJECT_ROOT / 'config.yaml'),
        help='Ruta al archivo de configuración'
    )
    parser.add_argument(
        '--n-trials',
        type=int,
        default=30,
        help='Número de trials de Optuna'
    )
    parser.add_argument(
        '--n-folds',
        type=int,
        default=3,
        help='Número de folds para validación cruzada'
    )
    args = parser.parse_args()
    
    # Cargar configuración
    config = load_config(args.config)
    paths = config['paths']
    preprocessing_config = config.get('preprocessing', {})
    stride_train = config['windowing']['stride_train']
    
    print("=" * 60)
    print("XGBoost Pipeline v5 - Optimización con Optuna")
    print("=" * 60)
    
    # 1. Detectar dispositivo
    device = get_device()
    print(f"Dispositivo detectado: {device}")
    
    if device == 'cpu':
        print("\n⚠️  ADVERTENCIA: Ejecutando en CPU. Considere usar GPU para mayor velocidad.")
    
    # 2. Cargar y preprocesar datos
    df = load_dataset(resolve_path(paths['dataset']))
    
    df = preprocess_pipeline(
        df,
        discharge_range=tuple(preprocessing_config.get('discharge_range', [1, 16])),
        charge_range=tuple(preprocessing_config.get('charge_range', [17, 32])),
        fault_time_threshold=preprocessing_config.get('fault_detection', {}).get('time_threshold', 55),
        vt_jump_threshold=preprocessing_config.get('fault_detection', {}).get('vt_jump_threshold', 0.05),
        temp_slope_threshold=preprocessing_config.get('fault_detection', {}).get('temp_slope_threshold', 0.00015),
    )
    
    print(f"Dataset preprocesado: {len(df)} filas")
    
    # 3. Crear estudio de Optuna
    print(f"\n🔍 Iniciando optimización ({args.n_trials} trials)...")
    print(f"   - Dispositivo: {device}")
    print(f"   - Folds CV: {args.n_folds}")
    print(f"   - Stride: {stride_train} (desde config)")
    
    study = optuna.create_study(
        direction='maximize',
        study_name='xgboost_v5_optimization'
    )
    
    objective = create_objective(df, args.n_folds, device, stride_train)
    
    try:
        study.optimize(
            objective, 
            n_trials=args.n_trials,
            show_progress_bar=True,
            gc_after_trial=True
        )
    except KeyboardInterrupt:
        print("\n⚠️  Optimización interrumpida por el usuario")
    
    # 4. Resultados
    if len(study.trials) > 0:
        print("\n" + "=" * 60)
        print("📊 RESULTADOS DE OPTIMIZACIÓN")
        print("=" * 60)
        
        print(f"\n✅ Mejor precisión ponderada (CV): {study.best_value:.4f}")
        print(f"\n🎯 Mejores hiperparámetros:")
        
        best_params = study.best_params
        for key, value in best_params.items():
            print(f"   - {key}: {value}")
        
        # 5. Guardar mejores parámetros
        output_dir = ensure_dir(resolve_path(paths['output_dir']))
        
        # Formato para config.yaml
        optimized_config = {
            'model': {
                'n_estimators': best_params['n_estimators'],
                'learning_rate': best_params['learning_rate'],
                'max_depth': best_params['max_depth'],
                'subsample': best_params['subsample'],
                'colsample_bytree': best_params['colsample_bytree'],
                'reg_alpha': best_params['reg_alpha'],
                'reg_lambda': best_params['reg_lambda'],
                'objective': 'multi:softmax',
                'num_class': 32,
                'tree_method': 'hist',
            },
            'windowing': {
                'window_size': best_params['window_size'],
                'stride_train': config['windowing']['stride_train'],
                'stride_inference': 1,
            },
            'optimization_results': {
                'best_cv_precision_weighted': float(study.best_value),
                'n_trials': len(study.trials),
            }
        }
        
        params_path = os.path.join(output_dir, 'optimized_params.yaml')
        save_config(optimized_config, params_path)
        
        print(f"\n💾 Parámetros guardados en: {params_path}")
        print("\n📌 Para entrenar con estos parámetros, ejecuta:")
        print("   python train.py --params models/optimized_params.yaml")
        
    else:
        print("❌ No se completaron trials.")
    
    print("\n" + "=" * 60)
    print("¡Optimización completada!")
    print("=" * 60)


if __name__ == "__main__":
    main()
