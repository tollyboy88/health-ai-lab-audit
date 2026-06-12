"""
POST /upload — Accept CSV files or use the bundled Synthea dataset.
"""
import shutil
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from app.config.settings import RAW_DATA_DIR

router = APIRouter(prefix="/upload", tags=["upload"])

REQUIRED_FILES = ["patients.csv", "encounters.csv", "observations.csv",
                  "conditions.csv", "medications.csv"]


@router.post("/files")
async def upload_files(files: list[UploadFile] = File(...)):
    """Upload one or more CSV files to the raw data directory."""
    saved = []
    for upload in files:
        if not upload.filename.endswith(".csv"):
            raise HTTPException(400, f"{upload.filename} is not a CSV file")
        dest = RAW_DATA_DIR / upload.filename
        with open(dest, "wb") as f:
            shutil.copyfileobj(upload.file, f)
        saved.append(upload.filename)
    return {"uploaded": saved, "data_dir": str(RAW_DATA_DIR)}


@router.post("/use-synthea")
async def use_synthea_dataset(synthea_dir: str = None):
    """
    Copy the bundled Synthea CSV files into the working raw data directory.
    synthea_dir: path to folder containing the CSVs (defaults to project csv file/)
    """
    from app.config.settings import BASE_DIR

    if synthea_dir:
        src_dir = Path(synthea_dir)
    else:
        # Default: look for csv file/ relative to project root
        src_dir = BASE_DIR.parent / "csv file"

    if not src_dir.exists():
        raise HTTPException(404, f"Synthea directory not found: {src_dir}")

    copied = []
    missing = []
    for fname in REQUIRED_FILES:
        src = src_dir / fname
        if src.exists():
            shutil.copy(src, RAW_DATA_DIR / fname)
            copied.append(fname)
        else:
            missing.append(fname)

    return {
        "copied":  copied,
        "missing": missing,
        "data_dir": str(RAW_DATA_DIR),
    }


@router.post("/use-mimic")
async def use_mimic_dataset(mimic_dir: str = None):
    """
    Validate that the MIMIC-IV demo data exists and is ready for processing.
    mimic_dir: path to folder containing MIMIC .csv.gz files
                (defaults to <project_root>/data/mimic_raw)
    """
    from app.config.settings import BASE_DIR

    if mimic_dir:
        src_dir = Path(mimic_dir)
    else:
        src_dir = BASE_DIR / "data" / "mimic_raw"

    if not src_dir.exists():
        raise HTTPException(
            404,
            f"MIMIC-IV directory not found: {src_dir}. "
            "Please place the demo .csv.gz files in data/mimic_raw/"
        )

    required_gz = [
        "patients.csv.gz", "admissions.csv.gz", "labevents.csv.gz",
        "d_labitems.csv.gz", "diagnoses_icd.csv.gz", "prescriptions.csv.gz",
    ]
    present  = [f for f in required_gz if (src_dir / f).exists()]
    missing  = [f for f in required_gz if f not in present]

    if missing:
        raise HTTPException(
            400,
            f"Missing MIMIC-IV files: {missing}. "
            "Download the MIMIC-IV demo dataset and place files in data/mimic_raw/"
        )

    sizes = {f: round((src_dir / f).stat().st_size / 1024, 1) for f in present}
    return {
        "status":    "ready",
        "mimic_dir": str(src_dir),
        "files":     sizes,
        "message":   "MIMIC-IV data validated. Call POST /audit/run-mimic to process.",
    }


@router.get("/status")
async def check_upload_status():
    """Check which required files are present in raw data directory."""
    status = {}
    for fname in REQUIRED_FILES:
        path = RAW_DATA_DIR / fname
        status[fname] = {"present": path.exists(), "size_kb": round(path.stat().st_size / 1024, 1) if path.exists() else 0}
    ready = all(v["present"] for v in status.values())
    return {"files": status, "ready_to_process": ready}
