#!/usr/bin/env python3
"""
Evaluate Script - XGBoost Pipeline v5
======================================
Evaluación a nivel de ENSAYO COMPLETO sobre las simulaciones de test
(mismo split por simulación que train.py).

Para cada simulación de test se ejecuta la inferencia segundo a segundo
(stride 1), igual que inference.py, y se compara la clase final con el
TEST_CASE real. Es la métrica más cercana al uso real del modelo:
"al terminar el ensayo, ¿ha identificado bien el régimen y la falta?".

Uso:
    python evaluate.py
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from core import (
    preprocess_pipeline,
    create_windows,
    extract_statistics,
    get_feature_names,
    load_config,
    load_model,
)
from core.utils import resolve_path, save_config
from train import load_dataset, split_by_simulation


def main():
    config = load_config(str(PROJECT_ROOT / 'config.yaml'))
    paths, prep = config['paths'], config['preprocessing']
    fault = prep.get('fault_detection', {})
    training = config.get('training', {})

    df = load_dataset(resolve_path(paths['dataset']))
    df = preprocess_pipeline(
        df,
        discharge_range=tuple(prep['discharge_range']),
        charge_range=tuple(prep['charge_range']),
        fault_time_threshold=fault.get('time_threshold', 55),
        vt_jump_threshold=fault.get('vt_jump_threshold', 0.05),
        temp_slope_threshold=fault.get('temp_slope_threshold', 0.00015),
    )
    _, ids_test = split_by_simulation(
        df, training.get('test_size', 0.15), training.get('random_state', 42)
    )
    df_test = df[df['Attempt_ID'].isin(ids_test)]

    model = load_model(os.path.join(resolve_path(paths['output_dir']), paths['model_file']))
    feature_names = get_feature_names()
    window_size = load_config(resolve_path('models/optimized_params.yaml'))['windowing']['window_size']

    rows = []
    for attempt_id, g in df_test.groupby('Attempt_ID'):
        X_win, _ = create_windows(g.reset_index(drop=True), window_size, stride=1,
                                  include_labels=False)
        dmat = xgb.DMatrix(extract_statistics(X_win))
        dmat.feature_names = feature_names
        final_pred = int(model.predict(dmat)[-1]) + 1
        tc = int(g['TEST_CASE'].iloc[0])
        rows.append({'attempt_id': attempt_id, 'test_case': tc, 'final_pred': final_pred})

    r = pd.DataFrame(rows)
    r['normal'] = np.where(r['test_case'] <= prep['discharge_range'][1],
                           prep['discharge_range'][0], prep['charge_range'][0])
    r['is_fault'] = r['test_case'] != r['normal']
    r['correct'] = r['final_pred'] == r['test_case']
    r['regime_ok'] = (r['final_pred'] <= 16) == (r['test_case'] <= 16)

    faults, healthy = r[r['is_fault']], r[~r['is_fault']]
    summary = {
        'n_test_simulations': int(len(r)),
        'final_class_accuracy': round(float(r['correct'].mean()), 4),
        'regime_accuracy': round(float(r['regime_ok'].mean()), 4),
        'fault_simulations': int(len(faults)),
        'fault_detected_rate': round(float((faults['final_pred'] != faults['normal']).mean()), 4),
        'fault_location_accuracy': round(float(faults['correct'].mean()), 4),
        'healthy_simulations': int(len(healthy)),
        'healthy_false_alarms': int((healthy['final_pred'] != healthy['normal']).sum()),
    }

    print("\n" + "=" * 60)
    print("📈 EVALUACIÓN POR ENSAYO COMPLETO (simulaciones de test)")
    print("=" * 60)
    for k, v in summary.items():
        print(f"   - {k}: {v}")

    errors = faults[~faults['correct']].groupby(['test_case', 'final_pred']).size()
    print("\nConfusiones más frecuentes (real -> predicha):")
    print(errors.sort_values(ascending=False).head(10).to_string())

    out = resolve_path(paths['output_dir'])
    save_config(summary, os.path.join(out, 'simulation_level_metrics.yaml'))
    r.to_csv(os.path.join(out, 'simulation_level_predictions.csv'), index=False)


if __name__ == "__main__":
    main()
