"""
Data Ingestion & Standardisation Layer.

Loads Synthea CSV files, filters to target labs, standardises into
a canonical format:
  patient_id | encounter_id | specimen_time | lab_name | raw_value | unit |
  ref_low | ref_high | abnormal_flag | age_at_test | gender
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

from app.utils.constants import (
    TARGET_LABS, LAB_NAME_MAP, REFERENCE_RANGES,
    DKA_CONDITION_KEYWORDS, INTERFERING_MEDICATIONS
)
from app.utils.lab_mapping import map_lab_name, convert_units


# ─────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────

def load_csv(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False, **kwargs)


def load_patients(path: Path) -> pd.DataFrame:
    df = load_csv(path)
    df = df.rename(columns={"Id": "patient_id"})
    df["BIRTHDATE"] = pd.to_datetime(df["BIRTHDATE"], errors="coerce")
    df["DEATHDATE"] = pd.to_datetime(df["DEATHDATE"], errors="coerce")
    return df[["patient_id", "BIRTHDATE", "DEATHDATE", "GENDER", "RACE", "ETHNICITY"]]


def load_encounters(path: Path) -> pd.DataFrame:
    df = load_csv(path)
    df = df.rename(columns={"Id": "encounter_id", "PATIENT": "patient_id"})
    df["START"] = pd.to_datetime(df["START"], errors="coerce", utc=True)
    df["STOP"]  = pd.to_datetime(df["STOP"],  errors="coerce", utc=True)
    return df[["encounter_id", "patient_id", "START", "STOP", "ENCOUNTERCLASS", "REASONDESCRIPTION"]]


def load_observations(path: Path) -> pd.DataFrame:
    df = load_csv(path)
    df = df.rename(columns={"PATIENT": "patient_id", "ENCOUNTER": "encounter_id"})
    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce", utc=True)
    # Only numeric observations
    df = df[df["TYPE"] == "numeric"].copy()
    df["VALUE"] = pd.to_numeric(df["VALUE"], errors="coerce")
    return df[["DATE", "patient_id", "encounter_id", "CODE", "DESCRIPTION", "VALUE", "UNITS"]]


def load_conditions(path: Path) -> pd.DataFrame:
    df = load_csv(path)
    df = df.rename(columns={"PATIENT": "patient_id", "ENCOUNTER": "encounter_id"})
    df["START"] = pd.to_datetime(df["START"], errors="coerce")
    df["STOP"]  = pd.to_datetime(df["STOP"],  errors="coerce")
    return df[["START", "STOP", "patient_id", "encounter_id", "CODE", "DESCRIPTION"]]


def load_medications(path: Path) -> pd.DataFrame:
    df = load_csv(path)
    df = df.rename(columns={"PATIENT": "patient_id", "ENCOUNTER": "encounter_id"})
    df["START"] = pd.to_datetime(df["START"], errors="coerce", utc=True)
    df["STOP"]  = pd.to_datetime(df["STOP"],  errors="coerce", utc=True)
    return df[["START", "STOP", "patient_id", "encounter_id", "CODE", "DESCRIPTION", "REASONDESCRIPTION"]]


# ─────────────────────────────────────────────
# Standardisation
# ─────────────────────────────────────────────

def compute_age(birthdate: pd.Series, test_date: pd.Series) -> pd.Series:
    """Age in years at time of test."""
    delta = test_date.dt.tz_localize(None) - birthdate.dt.tz_localize(None)
    return (delta.dt.days / 365.25).round(1)


def standardise_labs(
    observations: pd.DataFrame,
    patients: pd.DataFrame,
) -> pd.DataFrame:
    """
    Filter observations to target labs and standardise into canonical format.
    Returns a DataFrame with one row per lab result.
    """
    # Filter to target lab tests
    obs = observations[observations["DESCRIPTION"].isin(TARGET_LABS)].copy()

    # Map to canonical lab name
    obs["lab_name"] = obs["DESCRIPTION"].map(LAB_NAME_MAP)

    # Drop rows where mapping failed or value is null
    obs = obs.dropna(subset=["lab_name", "VALUE"])

    # Merge with patient demographics
    obs = obs.merge(
        patients[["patient_id", "BIRTHDATE", "GENDER"]],
        on="patient_id", how="left"
    )

    # Age at time of test
    obs["age_at_test"] = compute_age(obs["BIRTHDATE"], obs["DATE"])

    # Unit conversion to standard units
    obs["value_std"] = obs.apply(
        lambda r: convert_units(r["lab_name"], r["VALUE"], str(r["UNITS"])),
        axis=1
    )

    # Reference ranges
    obs["ref_low"]  = obs["lab_name"].map(lambda n: REFERENCE_RANGES.get(n, (None, None))[0])
    obs["ref_high"] = obs["lab_name"].map(lambda n: REFERENCE_RANGES.get(n, (None, None))[1])

    # Abnormal flag: H = high, L = low, N = normal
    def _flag(row):
        if pd.isna(row["ref_low"]) or pd.isna(row["ref_high"]):
            return "U"   # unknown
        if row["value_std"] < row["ref_low"]:
            return "L"
        if row["value_std"] > row["ref_high"]:
            return "H"
        return "N"

    obs["abnormal_flag"] = obs.apply(_flag, axis=1)

    # Rename for canonical schema
    obs = obs.rename(columns={
        "DATE":  "specimen_time",
        "VALUE": "raw_value",
        "UNITS": "unit",
        "GENDER": "gender",
    })

    return obs[[
        "patient_id", "encounter_id", "specimen_time",
        "lab_name", "raw_value", "value_std", "unit",
        "ref_low", "ref_high", "abnormal_flag",
        "age_at_test", "gender"
    ]].sort_values(["patient_id", "encounter_id", "lab_name", "specimen_time"])


# ─────────────────────────────────────────────
# Diabetes / DKA patient labelling helpers
# ─────────────────────────────────────────────

def get_diabetic_patients(conditions: pd.DataFrame) -> set:
    """Return set of patient_ids with a diabetes-related condition."""
    mask = conditions["DESCRIPTION"].str.contains(
        "|".join(DKA_CONDITION_KEYWORDS), case=False, na=False
    )
    return set(conditions.loc[mask, "patient_id"].unique())


def get_interfering_medications(medications: pd.DataFrame) -> pd.DataFrame:
    """
    Tag each medication as glucose-elevating, potassium-depleting, or potassium-elevating.
    Returns a DataFrame with patient_id, encounter_id, START, STOP, interference_type.
    """
    rows = []
    for interference_type, keywords in INTERFERING_MEDICATIONS.items():
        mask = medications["DESCRIPTION"].str.contains(
            "|".join(keywords), case=False, na=False
        )
        subset = medications.loc[mask, ["patient_id", "encounter_id", "START", "STOP", "DESCRIPTION"]].copy()
        subset["interference_type"] = interference_type
        rows.append(subset)
    if rows:
        return pd.concat(rows, ignore_index=True)
    return pd.DataFrame(columns=["patient_id", "encounter_id", "START", "STOP", "DESCRIPTION", "interference_type"])


# ─────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────

def run_ingestion(data_dir: Path) -> dict:
    """
    Load all CSVs from data_dir and return standardised DataFrames.
    data_dir should contain: patients.csv, encounters.csv, observations.csv,
                             conditions.csv, medications.csv
    """
    patients     = load_patients(data_dir / "patients.csv")
    encounters   = load_encounters(data_dir / "encounters.csv")
    observations = load_observations(data_dir / "observations.csv")
    conditions   = load_conditions(data_dir / "conditions.csv")
    medications  = load_medications(data_dir / "medications.csv")

    labs_std = standardise_labs(observations, patients)
    diabetic_patients = get_diabetic_patients(conditions)
    interfering_meds  = get_interfering_medications(medications)

    return {
        "patients":             patients,
        "encounters":           encounters,
        "labs_standardised":    labs_std,
        "conditions":           conditions,
        "medications":          medications,
        "diabetic_patients":    diabetic_patients,
        "interfering_meds":     interfering_meds,
    }
