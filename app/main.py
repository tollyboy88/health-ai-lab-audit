"""
FastAPI entrypoint for the Health AI Lab Audit system.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes import upload, audit, predict

app = FastAPI(
    title="Health AI Lab Audit — DKA Risk Prediction",
    description=(
        "Clinical data quality gate + DKA risk prediction system. "
        "Validates lab data before ML inference to reduce bias from pre-analytical errors."
    ),
    version="1.0.0",
)

# Allow Streamlit frontend to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router)
app.include_router(audit.router)
app.include_router(predict.router)


@app.get("/")
async def root():
    return {
        "name":        "Health AI Lab Audit",
        "version":     "1.0.0",
        "description": "DKA risk prediction with clinical data quality gate",
        "endpoints": {
            "upload_synthea": "POST /upload/use-synthea   — load bundled Synthea dataset",
            "upload_mimic":   "POST /upload/use-mimic     — validate MIMIC-IV demo data",
            "audit_synthea":  "POST /audit/run            — run quality gate on Synthea",
            "audit_mimic":    "POST /audit/run-mimic      — run quality gate on MIMIC-IV",
            "train":          "POST /train                — train DKA risk model",
            "predict":        "POST /predict              — predict DKA risk per patient",
            "docs":           "GET  /docs                 — interactive API docs",
        },
    }


@app.get("/health")
async def health():
    return {"status": "ok"}
