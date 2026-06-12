"""
ML Model Layer - DKA Risk Prediction.
Implementation lives in _model_impl.py (separate file to avoid FS size limits).
SHAP explanations live in model_explain.py.
"""
from app.services._model_impl import (       # noqa: F401
    train_model,
    load_pipeline,
    predict_patient,
    build_pipeline,
    _NaiveBayes,
    _SimplePipeline,
    SKLEARN_AVAILABLE,
    XGB_AVAILABLE,
)
from app.services.model_explain import explain_prediction  # noqa: F401

__all__ = [
    "train_model", "load_pipeline", "predict_patient",
    "build_pipeline", "explain_prediction",
    "_NaiveBayes", "_SimplePipeline",
    "SKLEARN_AVAILABLE", "XGB_AVAILABLE",
]
