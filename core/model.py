"""
Model Module
============
Wrapper para XGBoost con manejo automático de dispositivo.
"""

import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from typing import Dict, Any, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns

from .utils import get_device


def create_model(
    params: Dict[str, Any],
    device: Optional[str] = None
) -> xgb.XGBClassifier:
    """
    Crea un modelo XGBoost con los parámetros dados.
    
    Args:
        params: Diccionario de hiperparámetros
        device: 'cuda' o 'cpu' (si tenemos None, se detecta automáticamente)
    
    Returns:
        Modelo XGBClassifier configurado
    """
    if device is None:
        device = get_device()
    
    model_params = {
        'objective': params.get('objective', 'multi:softmax'),
        'num_class': params.get('num_class', 32),
        'tree_method': params.get('tree_method', 'hist'),
        'device': device,
        'n_estimators': params.get('n_estimators', 300),
        'learning_rate': params.get('learning_rate', 0.1),
        'max_depth': params.get('max_depth', 6),
        'subsample': params.get('subsample', 0.8),
        'colsample_bytree': params.get('colsample_bytree', 0.8),
        'reg_alpha': params.get('reg_alpha', 0),
        'reg_lambda': params.get('reg_lambda', 1),
        'verbosity': 0,
    }
    
    return xgb.XGBClassifier(**model_params)


def train_model(
    model: xgb.XGBClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    verbose: bool = False
) -> xgb.XGBClassifier:
    """
    Entrena el modelo con alternativa automática a CPU si CUDA falla.
    
    Args:
        model: Modelo XGBClassifier
        X_train: Features de entrenamiento
        y_train: Etiquetas de entrenamiento
        X_val: Features de validación (opcional)
        y_val: Etiquetas de validación (opcional)
        verbose: Si mostrar progreso
    
    Returns:
        Modelo entrenado
    """
    eval_set = [(X_val, y_val)] if X_val is not None else None
    
    try:
        model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=verbose
        )
    except xgb.core.XGBoostError as e:
        if "CUDA" in str(e):
            print("CUDA no disponible, cambiando a CPU...")
            model.set_params(device='cpu')
            model.fit(
                X_train, y_train,
                eval_set=eval_set,
                verbose=verbose
            )
        else:
            raise e
    
    return model


def evaluate_model(
    model: xgb.XGBClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """
    Evaluacion del modelo y generación de métricas.
    
    Args:
        model: Modelo entrenado
        X_test: Features de test
        y_test: Etiquetas de test
    
    Returns:
        Diccionario con predicciones, métricas y reporte
    """
    y_pred = model.predict(X_test)
    
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    f1_macro = f1_score(y_test, y_pred, average='macro')
    
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=np.arange(model.n_classes_))
    
    return {
        'predictions': y_pred,
        'f1_weighted': f1_weighted,
        'f1_macro': f1_macro,
        'classification_report': report,
        'confusion_matrix': cm,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (20, 16)
) -> None:
    """
    Generación gráfica de matriz de confusión.
    
    Args:
        cm: Matriz de confusión
        save_path: Ruta para guardar la imagen
        figsize: Tamaño de la figura
    """
    labels = list(range(1, cm.shape[0] + 1))  # TEST_CASE 1-32
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=labels, yticklabels=labels)
    plt.title('Matriz de confusión - test (simulaciones no vistas)')
    plt.xlabel('Clase predicha (TEST_CASE)')
    plt.ylabel('Clase real (TEST_CASE)')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Matriz de confusión guardada: {save_path}")
    
    plt.close()


def plot_feature_importance(
    model: xgb.XGBClassifier,
    importance_type: str = 'gain',
    max_features: int = 20,
    save_path: Optional[str] = None
) -> None:
    """
    Generar gráfica de importancia de features.
    
    Args:
        model: Modelo entrenado
        importance_type: 'gain', 'weight' o 'cover'
        max_features: Número máximo de features a mostrar
        save_path: Ruta para guardar la imagen
    """
    plt.figure(figsize=(12, 10))
    xgb.plot_importance(
        model, 
        importance_type=importance_type,
        max_num_features=max_features,
        height=0.5,
        title=f'Feature Importance ({importance_type.capitalize()})',
        show_values=False
    )
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Importancia de features guardada: {save_path}")
    
    plt.close()
