"""
POST /train  — train the DKA risk model on quality-gated features
POST /predict — predict risk for one or all patients
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
import pandas as pd

from app.config.settings import MODEL_PATH, FEATURES_DATA_DIR
from app.services.feature_engineering import build_feature_matrix, get_feature_columns
from app.services.model_service import train_model, load_pipeline, predict_patient, explain_prediction
from app.routes.audit import _session_data

router = APIRouter(tags=["model"])


# ──────────────────────────────────────────────────────────────
# Train
# ──────────────────────────────────────────────────────────────

@router.post("/train")
async def train():
    """
    Build feature matrix from quality-gated labs and train the XGBoost model.
    Returns training metrics and feature importances.
    """
    if "gated_labs" not in _session_data:
        raise HTTPException(400, "Run POST /audit/run first.")

    feature_df = build_feature_matrix(
        gated_labs=_session_data["gated_labs"],
        conditions=_session_data["conditions"],
        diabetic_patients=_session_data["diabetic_patients"],
    )

    # Save feature matrix
    FEATURES_DATA_DIR.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(FEATURES_DATA_DIR / "features.csv", index=False)

    # Cache
    _session_data["feature_df"] = feature_df

    # Train
    results = train_model(feature_df, save_path=MODEL_PATH)

    # Clean up for JSON serialisation
    results.pop("pipeline", None)

    return {
        "status":               "trained",
        "n_patients":           len(feature_df),
        "n_positive_label":     int(feature_df["dka_risk_label"].sum()),
        "metrics":              results,
    }


# ──────────────────────────────────────────────────────────────
# Predict
# ──────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    patient_id: Optional[str] = None


@router.post("/predict")
async def predict(req: PredictRequest):
    """
    Predict DKA risk.
    If patient_id is provided: predict for that patient.
    Otherwise: predict for all patients and return top risks.
    """
    if not MODEL_PATH.exists():
        raise HTTPException(400, "Model not trained. Run POST /train first.")
    if "feature_df" not in _session_data:
        raise HTTPException(400, "Feature matrix not found. Run POST /train first.")

    pipeline_obj = load_pipeline(MODEL_PATH)
    feature_df   = _session_data["feature_df"]
    feature_cols = get_feature_columns()
    available    = [c for c in feature_cols if c in feature_df.columns]

    if req.patient_id:
        row = feature_df[feature_df["patient_id"] == req.patient_id]
        if row.empty:
            raise HTTPException(404, f"Patient {req.patient_id} not found.")
        patient_feats = row[available].iloc[0].to_dict()
        pred = predict_patient(patient_feats, pipeline_obj)

        # SHAP explanation
        explanation = explain_prediction(patient_feats, pipeline_obj)

        return {
            "patient_id":   req.patient_id,
            "prediction":   pred,
            "explanation":  explanation,
            "true_label":   int(row["dka_risk_label"].iloc[0]),
        }
    else:
        # Batch predict
        results = []
        for _, row in feature_df.iterrows():
            feats = row[available].to_dict()
            pred  = predict_patient(feats, pipeline_obj)
            results.append({
                "patient_id":    row["patient_id"],
                "risk_score":    pred["risk_score"],
                "risk_label":    pred["risk_label"],
                "confidence_band": pred["confidence_band"],
                "true_label":    int(row["dka_risk_label"]),
            })

        results_df = pd.DataFrame(results).sort_values("risk_score", ascending=False)
        return {
            "total_patients": len(results_df),
            "high_risk":      int((results_df["confidence_band"] == "HIGH").sum()),
            "moderate_risk":  int((results_df["confidence_band"] == "MODERATE").sum()),
            "low_risk":       int((results_df["confidence_band"] == "LOW").sum()),
            "top_predictions": results_df.head(20).to_dict(orient="records"),
        }


@router.get("/patients")
async def list_patients():
    """List all patient IDs in the feature matrix."""
    if "feature_df" not in _session_data:
        raise HTTPException(400, "Run POST /train first.")
    df = _session_data["feature_df"]
    return {
        "patient_ids": df["patient_id"].tolist(),
        "total":       len(df),
    }
