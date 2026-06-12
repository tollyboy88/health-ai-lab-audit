"""
SHAP-based explanation for DKA risk predictions.
Imported by model_service; kept in a separate file to avoid Windows FS truncation.
"""
import numpy as np
import pandas as pd

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


def explain_prediction(patient_features, pipeline_obj, top_n=10):
    """
    Return SHAP feature attributions for a single patient prediction.
    Requires shap + XGBoost/sklearn pipeline (not the numpy fallback).
    """
    if not SHAP_AVAILABLE:
        return {"shap_available": False, "note": "Install shap to enable explanations"}

    pipeline     = pipeline_obj["pipeline"]
    feature_cols = pipeline_obj["feature_cols"]
    row = pd.DataFrame([{c: patient_features.get(c, np.nan) for c in feature_cols}])

    try:
        ns  = pipeline.named_steps
        Xi  = ns["imputer"].transform(row)
        Xs  = ns["scaler"].transform(Xi)
        clf = ns["clf"]
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(Xs)
        if isinstance(sv, list):
            sv = sv[1]
        shap_row = sv[0]
        ev   = explainer.expected_value
        base = float(ev if not isinstance(ev, (list, np.ndarray)) else ev[1])
    except Exception as exc:
        return {"shap_available": False, "note": f"SHAP error: {exc}"}

    pairs = sorted(
        zip(feature_cols, shap_row.tolist()),
        key=lambda x: abs(x[1]), reverse=True
    )[:top_n]

    explanations = [
        {
            "feature":    feat,
            "raw_value":  patient_features.get(feat, np.nan),
            "shap_value": round(sv_val, 5),
            "direction":  "increases risk" if sv_val > 0 else "decreases risk",
        }
        for feat, sv_val in pairs
    ]
    return {
        "shap_available": True,
        "top_features":   explanations,
        "base_value":     round(base, 4),
    }
