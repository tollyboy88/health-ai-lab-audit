"""
MIMIC-IV Ingestion Layer.

Reads MIMIC-IV hosp tables and converts them into the same internal
standard format used by the Synthea pipeline, so the quality gate,
feature engineering, and model service work unchanged.

Internal standard columns produced:
  patient_id, encounter_id, specimen_id, lab_item_id, lab_name,
  specimen_fluid, lab_category, specimen_time, result_store_time,
  raw_value, value_std, unit, reference_low, reference_high,
  abnormal_flag, priority, lab_comment, age_at_test, gender

DKA-relevant MIMIC-IV item IDs (Blood fluid, serum/plasma):
  50931  Glucose
  50971  Potassium
  50983  Sodium
  50882  Bicarbonate
  50912  Creatinine
  50902  Chloride
  50868  Anion Gap
  50820  pH
  50813  Lactate
  51484  Ketone  (urine)
"""
import gzip
import pandas as pd
import numpy as np
from pathlib import Path

# ── Target item IDs ────────────────────────────────────────────────────────────
MIMIC_TARGET_ITEMIDS = {
    50931: "glucose",
    50971: "potassium",
    50983: "sodium",
    50882: "bicarbonate",
    50912: "creatinine",
    50902: "chloride",
    50868: "anion_gap",
    50820: "ph",
    50813: "lactate",
    51484: "ketone",
}

# ICD codes for diabetes (ICD-9 and ICD-10)
DIABETES_ICD9  = {"250", "2500", "2501", "2502", "2503", "2508", "2509",
                  "25000","25001","25002","25003","25010","25011","25012","25013",
                  "25020","25021","25022","25023","25030","25031","25032","25033",
                  "25040","25041","25042","25043","25050","25051","25052","25053",
                  "25060","25061","25062","25063","25070","25071","25072","25073",
                  "25080","25081","25082","25083","25090","25091","25092","25093"}
DIABETES_ICD10_PREFIX = {"E08","E09","E10","E11","E12","E13"}

# Interfering medication keywords (for glucose/potassium)
GLUCOSE_ELEVATING_DRUGS  = ["dextrose","glucose","glucagon","corticosteroid",
                             "prednisone","methylprednisolone","hydrocortisone",
                             "tacrolimus","cyclosporine","thiazide","furosemide"]
POTASSIUM_DEPLETING_DRUGS = ["furosemide","hydrochlorothiazide","bumetanide",
                              "torsemide","metolazone","amphotericin"]


def _read_gz(path: Path) -> pd.DataFrame:
    with gzip.open(path) as f:
        return pd.read_csv(f, low_memory=False)


def _parse_timestamps(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce", utc=False)
    return df


# ── Public API ─────────────────────────────────────────────────────────────────

def run_mimic_ingestion(mimic_raw_dir: Path) -> dict:
    """
    Load MIMIC-IV demo tables and return the same dict structure as
    run_ingestion() in ingestion_service.py.

    Returns
    -------
    dict with keys:
        labs_standardised   : DataFrame in internal standard format
        encounters          : DataFrame (admissions renamed)
        conditions          : DataFrame (diagnoses_icd)
        diabetic_patients   : set of subject_ids
        interfering_meds    : DataFrame
    """
    mimic_raw_dir = Path(mimic_raw_dir)

    # ── Load tables ────────────────────────────────────────────────────────────
    patients     = _read_gz(mimic_raw_dir / "patients.csv.gz")
    admissions   = _read_gz(mimic_raw_dir / "admissions.csv.gz")
    labevents    = _read_gz(mimic_raw_dir / "labevents.csv.gz")
    d_labitems   = _read_gz(mimic_raw_dir / "d_labitems.csv.gz")
    diagnoses    = _read_gz(mimic_raw_dir / "diagnoses_icd.csv.gz")
    prescriptions = _read_gz(mimic_raw_dir / "prescriptions.csv.gz")

    # ── Parse timestamps ───────────────────────────────────────────────────────
    admissions   = _parse_timestamps(admissions,  ["admittime","dischtime"])
    labevents    = _parse_timestamps(labevents,   ["charttime","storetime"])
    prescriptions = _parse_timestamps(prescriptions, ["starttime","stoptime"])

    # ── Filter to target labs only ─────────────────────────────────────────────
    labs = labevents[labevents["itemid"].isin(MIMIC_TARGET_ITEMIDS)].copy()
    labs = labs.merge(d_labitems[["itemid","label","fluid","category"]],
                      on="itemid", how="left")

    # ── Patient demographics ───────────────────────────────────────────────────
    # anchor_age is age in anchor_year; we approximate age at test using
    # admission year relative to anchor_year
    adm_years = (admissions
                 .assign(adm_year=admissions["admittime"].dt.year)
                 [["subject_id","hadm_id","adm_year","admittime","dischtime"]])
    labs = labs.merge(adm_years, on=["subject_id","hadm_id"], how="left")
    labs = labs.merge(patients[["subject_id","gender","anchor_age","anchor_year"]],
                      on="subject_id", how="left")

    labs["age_at_test"] = (
        labs["anchor_age"] + (labs["adm_year"] - labs["anchor_year"])
    ).clip(lower=0)

    # ── Build standard format ─────────────────────────────────────────────────
    std = pd.DataFrame()
    std["patient_id"]        = labs["subject_id"].astype(str)
    std["encounter_id"]      = labs["hadm_id"].astype(str)
    std["specimen_id"]       = labs["specimen_id"].astype(str)
    std["lab_item_id"]       = labs["itemid"].astype(str)
    std["lab_name"]          = labs["itemid"].map(MIMIC_TARGET_ITEMIDS)
    std["specimen_fluid"]    = labs["fluid"].fillna("Unknown")
    std["lab_category"]      = labs["category"].fillna("Unknown")
    std["specimen_time"]     = labs["charttime"]
    std["result_store_time"] = labs["storetime"]
    std["raw_value"]         = labs["value"].astype(str)
    std["value_std"]         = pd.to_numeric(labs["valuenum"], errors="coerce")
    std["unit"]              = labs["valueuom"].fillna("")
    std["reference_low"]     = pd.to_numeric(labs["ref_range_lower"], errors="coerce")
    std["reference_high"]    = pd.to_numeric(labs["ref_range_upper"], errors="coerce")
    std["abnormal_flag"]     = labs["flag"].fillna("").str.upper().str.strip()
    std["priority"]          = labs["priority"].fillna("ROUTINE")
    std["lab_comment"]       = labs["comments"].fillna("")
    std["age_at_test"]       = labs["age_at_test"]
    std["gender"]            = labs["gender"].fillna("")

    # Normalise flag to H/L/None (MIMIC uses "abnormal" not H/L)
    # We infer H/L from valuenum vs reference range where possible
    def _infer_hl_flag(row):
        if row["abnormal_flag"] != "ABNORMAL":
            return None
        lo = row["reference_low"]
        hi = row["reference_high"]
        v  = row["value_std"]
        if pd.isna(v):
            return "ABNORMAL"
        if not pd.isna(hi) and v > hi:
            return "H"
        if not pd.isna(lo) and v < lo:
            return "L"
        return "ABNORMAL"

    std["abnormal_flag"] = std.apply(_infer_hl_flag, axis=1)

    # Alias columns so quality_gate_service works unchanged
    # (it uses: patient_id, encounter_id, lab_name, specimen_time,
    #  value_std, ref_low, ref_high, abnormal_flag)
    std["ref_low"]  = std["reference_low"]
    std["ref_high"] = std["reference_high"]

    # ── Encounters table (for timestamp rule in quality gate) ──────────────────
    encounters = admissions.rename(columns={
        "hadm_id":   "encounter_id",
        "admittime": "START",
        "dischtime": "STOP",
    }).copy()
    encounters["encounter_id"] = encounters["encounter_id"].astype(str)

    # ── Diabetic patients ──────────────────────────────────────────────────────
    diabetic_patients = _get_diabetic_patients(diagnoses)

    # ── Interfering medications ────────────────────────────────────────────────
    interfering_meds = _get_interfering_meds(prescriptions)

    return {
        "labs_standardised":  std.reset_index(drop=True),
        "encounters":         encounters,
        "conditions":         diagnoses,
        "diabetic_patients":  diabetic_patients,
        "interfering_meds":   interfering_meds,
        "d_labitems":         d_labitems,
        "source":             "MIMIC-IV",
    }


def _get_diabetic_patients(diagnoses: pd.DataFrame) -> set:
    """Return set of subject_ids with a diabetes ICD code."""
    icd9  = diagnoses[
        (diagnoses["icd_version"] == 9) &
        (diagnoses["icd_code"].astype(str).isin(DIABETES_ICD9))
    ]["subject_id"]
    icd10 = diagnoses[
        (diagnoses["icd_version"] == 10) &
        (diagnoses["icd_code"].astype(str).str[:3].isin(DIABETES_ICD10_PREFIX))
    ]["subject_id"]
    return set(pd.concat([icd9, icd10]).astype(str).unique())


def _get_interfering_meds(prescriptions: pd.DataFrame) -> pd.DataFrame:
    """Flag prescriptions that may interfere with glucose or potassium."""
    rows = []
    drug_col = "drug" if "drug" in prescriptions.columns else "drug_name_generic"
    for _, rx in prescriptions.iterrows():
        drug = str(rx.get(drug_col, "")).lower()
        pid  = str(rx.get("subject_id", ""))
        start = rx.get("starttime", pd.NaT)
        stop  = rx.get("stoptime",  pd.NaT)
        for kw in GLUCOSE_ELEVATING_DRUGS:
            if kw in drug:
                rows.append({"patient_id": pid, "DESCRIPTION": rx[drug_col],
                             "START": start, "STOP": stop,
                             "interference_type": "glucose_elevating"})
                break
        for kw in POTASSIUM_DEPLETING_DRUGS:
            if kw in drug:
                rows.append({"patient_id": pid, "DESCRIPTION": rx[drug_col],
                             "START": start, "STOP": stop,
                             "interference_type": "potassium_depleting"})
                break
    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["patient_id","DESCRIPTION","START","STOP","interference_type"]
    )


def get_mimic_diabetic_patients(diagnoses: pd.DataFrame) -> set:
    """Public alias used by feature engineering."""
    return _get_diabetic_patients(diagnoses)
