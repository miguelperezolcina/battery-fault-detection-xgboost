"""
Utils Module
============
Utilidades comunes del pipeline.
"""

import os
import yaml
import xgboost as xgb
from typing import Dict, Any, Optional
from pathlib import Path


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Carga configuración desde archivo YAML.
    
    Args:
        config_path: Ruta al archivo de configuración
    
    Returns:
        Diccionario con la configuración
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_device() -> str:
    """
    Detecta automáticamente el dispositivo disponible para XGBoost.
    
    Returns:
        'cuda' si CUDA está disponible, 'cpu' en caso contrario
    """
    # Método 1: Verificar con PyTorch
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  🎮 CUDA detectado via PyTorch: {torch.cuda.get_device_name(0)}")
            return 'cuda'
    except ImportError:
        pass
    
    # Método 2: Verificar directamente con XGBoost.
    # Las versiones recientes no lanzan error si no hay GPU: emiten un warning
    # y pasan a CPU, así que también se revisan los warnings.
    try:
        import warnings
        import numpy as np
        test_data = np.random.rand(100, 10)
        test_labels = np.random.randint(0, 2, 100)
        dtrain = xgb.DMatrix(test_data, label=test_labels)

        params = {
            'device': 'cuda',
            'tree_method': 'hist',
            'objective': 'binary:logistic',
            'verbosity': 1
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            xgb.train(params, dtrain, num_boost_round=1)
        gpu_missing = any('GPU' in str(w.message) for w in caught)
        if not gpu_missing:
            print("  🎮 CUDA detectado via XGBoost")
            return 'cuda'
    except Exception:
        # Si falla, usar CPU
        pass
    
    print("  💻 Usando CPU")
    return 'cpu'


def save_model(
    model: xgb.XGBClassifier,
    path: str,
    feature_names: Optional[list] = None
) -> None:
    """
    Guarda el modelo en formato JSON.
    
    Args:
        model: Modelo XGBClassifier entrenado
        path: Ruta de destino
        feature_names: Nombres de features (opcional)
    """
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    
    booster = model.get_booster()
    if feature_names:
        booster.feature_names = feature_names
    
    booster.save_model(path)
    print(f"Modelo guardado: {path}")


def load_model(path: str) -> xgb.Booster:
    """
    Carga un modelo desde archivo JSON.
    
    Args:
        path: Ruta al archivo del modelo
    
    Returns:
        Booster cargado
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Modelo no encontrado: {path}")
    
    model = xgb.Booster()
    model.load_model(path)
    return model


def ensure_dir(path: str) -> str:
    """
    Asegura que el directorio existe.
    
    Args:
        path: Ruta del directorio
    
    Returns:
        La misma ruta
    """
    os.makedirs(path, exist_ok=True)
    return path


def get_project_root() -> Path:
    """
    Obtiene la raíz del repositorio.
    
    Returns:
        Path a la raíz del repositorio
    """
    return Path(__file__).resolve().parent.parent


def resolve_path(path: str) -> str:
    """
    Resuelve una ruta del config: si es relativa, se interpreta respecto a la
    raíz del repositorio (así los scripts funcionan desde cualquier carpeta).
    """
    p = Path(path)
    return str(p if p.is_absolute() else get_project_root() / p)


def save_config(config: Dict[str, Any], path: str) -> None:
    """
    Guarda configuración en archivo YAML.
    
    Args:
        config: Diccionario de configuración
        path: Ruta de destino
    """
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"Configuración guardada: {path}")
