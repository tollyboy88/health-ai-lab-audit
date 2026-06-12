"""
POST /audit — Run ingestion + quality gate, return audit summary.
Supports both Synthea (/audit/run) and MIMIC-IV (/audit/run-mimic) sources.
"""
import math
from fastapi import APIRouter, HTTPException

from app.config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR, BASE_DIR
from app.services.ingestion_service import run_ingestion
from app.services.quality_gate_service import run_quality_gate, build_audit_summary

router = APIRouter(prefix="/audit", tags=["audit"])

# In-memory cache for this session
_session_data: dict = {}


def _sanitise(records: list) -> list:
    """Replace NaN / Inf float values with None so JSON serialisation never fails."""
    clean = []
    for row in records:
        clean_row = {}
        for k, v in row.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                clean_row[k] = None
            else:
                clean_row[k] = v
        clean.append(clean_row)
    return clean


@router.post("/run")
async def run_audit():
    """
    Run the full Synthea ingestion + quality gate pipeline.
    Returns the audit summary and caches processed data for training/prediction.
    """
    required = ["patients.csv", "encounters.csv", "observations.csv",
                "conditions.csv", "medications.csv"]
    for f in required:
        if not (RAW_DATA_DIR / f).exists():
            raise HTTPException(
                400,
                f"Missing required file: {f}. Call POST /upload/use-synthea first."
            )

    ingested  = run_ingestion(RAW_DATA_DIR)
    gated_labs = run_quality_gate(
        labs=ingested["labs_standardised"],
        encounters=ingested["encounters"],
        interfering_meds=ingested["interfering_meds"],
    )

    gated_labs.to_csv(PROCESSED_DATA_DIR / "gated_labs.csv", index=False)
    summary = build_audit_summary(gated_labs)

    _session_data["ingested"]          = ingested
    _session_data["gated_labs"]        = gated_labs
    _session_data["diabetic_patients"] = ingested["diabetic_patients"]
    _session_data["conditions"]        = ingested["conditions"]

    rejected_records = (
        gated_labs[~gated_labs["is_valid"]][
            ["patient_id", "lab_name", "value_std", "rejection_reason"]
        ].head(20).to_dict(orient="records")
    )

    return {
        "status":          "success",
        "audit_summary":   summary,
        "sample_rejected": _sanitise(rejected_records),
    }


@router.post("/run-mimic")
async def run_mimic_audit(mimic_dir: str = None):
    """
    Run the full MIMIC-IV ingestion + extended quality gate pipeline (9 rule families).
    Results are cached into the same session store as /audit/run so /train and
    /predict work unchanged after calling this endpoint.

    mimic_dir: override path to MIMIC .csv.gz files
               (default: <project_root>/data/mimic_raw)
    """
    from app.services.mimic_ingestion import run_mimic_ingestion
    from pathlib import Path

    src = Path(mimic_dir) if mimic_dir else BASE_DIR / "data" / "mimic_raw"
    if not src.exists():
        raise HTTPException(
            404,
            f"MIMIC-IV directory not found: {src}. "
            "Run POST /upload/use-mimic first."
        )

    ingested = run_mimic_ingestion(src)

    gated_labs = run_quality_gate(
        labs=ingested["labs_standardised"],
        encounters=ingested["encounters"],
        interfering_meds=ingested["interfering_meds"],
    )

    gated_labs.to_csv(PROCESSED_DATA_DIR / "gated_labs_mimic.csv", index=False)
    summary = build_audit_summary(gated_labs)

    _session_data["ingested"]          = ingested
    _session_data["gated_labs"]        = gated_labs
    _session_data["diabetic_patients"] = ingested["diabetic_patients"]
    _session_data["conditions"]        = ingested["conditions"]

    # Sample of rejected rows (NaN-safe)
    rejected_records = (
        gated_labs[~gated_labs["is_valid"]][
            ["patient_id", "lab_name", "value_std", "rejection_reason"]
        ].head(20).to_dict(orient="records")
    )

    # DKA pattern encounter count (from summary)
    dka_encounters = summary.get("encounters_with_dka_pattern", 0)

    return {
        "status":                      "success",
        "source":                      "mimic-iv",
        "audit_summary":               summary,
        "sample_rejected":             _sanitise(rejected_records),
        "encounters_with_dka_pattern": dka_encounters,
    }
