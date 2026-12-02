"""
Core module for XGBoost Pipeline v5
====================================
Módulos de preprocesamiento, features y modelo.
"""

from .preprocessing import (
    label_dataset, 
    filter_undetected, 
    add_features, 
    preprocess_pipeline,
    preprocess_inference_data,
    preprocess_raw_data,
)
from .features import create_windows, extract_statistics, get_feature_names, get_feature_columns
from .model import create_model, train_model, evaluate_model
from .utils import load_config, get_device, save_model, load_model

__all__ = [
    # Preprocessing
    "label_dataset",
    "filter_undetected", 
    "add_features",
    "preprocess_pipeline",
    "preprocess_inference_data",
    "preprocess_raw_data",
    # Features
    "create_windows",
    "extract_statistics",
    "get_feature_names",
    "get_feature_columns",
    # Model
    "create_model",
    "train_model",
    "evaluate_model",
    # Utils
    "load_config",
    "get_device",
    "save_model",
    "load_model",
]
