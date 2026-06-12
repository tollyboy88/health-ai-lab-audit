"""
Feature Engineering Layer.

Takes the quality-gated, valid labs and produces a per-patient feature
matrix suitable for ML. Features include:

For each target lab:
  - latest_<lab>           : most recent valid value
  - mean_<lab>             : mean over all valid results
  - min_<lab>              : minimum
  - max_<lab>              : maximum
  - std_<lab>              : std deviation
  - slope_<lab>            : linear trend slope (value/hour)
  - time_since_last_<lab>  : hours since last valid test
  - n_abnormal_<lab>       : count of abnormal results
  - pct_abnormal_<lab>     : % abnormal

Global features:
  - age                    : age at most recent test
  - gender_encoded         : 0/1
  - n_valid_labs           : total valid lab count
  - n_rejected_labs        : total rejected lab count
  - rejection_rate         : fraction rejected

Also computes the anion gap where possible:
  - anion_gap              : sodium - (chloride + bicarbonate)
"""
import pandas as pd
import numpy as np

from app.utils.constants import TARGET_LABS, LAB_NAME_MAP, DKA_THRESHOLDS


# Canonical names we work with
CANONICAL_LABS = list(LAB_NAME_MAP.values())  # after mapping
MODEL_LABS = [
    "glucose", "potassium", "sodium", "bicarbonate", "creatinine",
    # Extended: DKA acid-base markers -- present in MIMIC-IV, NaN-safe for Synthea
    "ph", "lactate", "ketone", "anion_gap",
]


# ---------------------------------------------
# Per-lab feature extraction
# ---------------------------------------------

def compute_lab_features(series: pd.Series, times: pd.Series, lab: str) -> dict:
    """
    Compute features for a single lab across multiple time points.
    series : value_std values (sorted ascending by time)
    times  : corresponding specimen_times
    """
    features = {}
    prefix = lab

    if len(series) == 0 or series.isna().all():
        # No data -- fill with NaN
        for suffix in ["latest", "mean", "min", "max", "std", "slope",
                        "time_since_last", "n_abnormal", "pct_abnormal"]:
            features[f"{prefix}_{suffix}"] = np.nan
        return features

    arr   = series.dropna().values
    t_arr = times[series.notna()].values

    features[f"{prefix}_latest"] = float(arr[-1])
    features[f"{prefix}_mean"]   = float(arr.mean())
    features[f"{prefix}_min"]    = float(arr.min())
    features[f"{prefix}_max"]    = float(arr.max())
    features[f"{prefix}_std"]    = float(arr.std()) if len(arr) > 1 else 0.0

    # Slope (units/hour) -- requires >= 2 points
    if len(arr) >= 2:
        t_hours = np.array([
            pd.Timestamp(t).timestamp() / 3600.0 for t in t_arr
        ])
        try:
            # Pure numpy linear regression (slope only)
            x = t_hours - t_hours.mean()
            y = arr - arr.mean()
            denom = (x * x).sum()
            slope = float((x * y).sum() / denom) if denom != 0 else 0.0
            features[f"{prefix}_slope"] = slope
        except Exception:
            features[f"{prefix}_slope"] = 0.0
    else:
        features[f"{prefix}_slope"] = 0.0

    # Time since last valid test (hours from most recent test to now)
    ref_now = pd.Timestamp.now(tz="UTC")
    try:
        last_t = pd.Timestamp(t_arr[-1])
        if last_t.tzinfo is None:
            last_t = last_t.tz_localize("UTC")
        delta_h = (ref_now - last_t).total_seconds() / 3600.0
        features[f"{prefix}_time_since_last"] = float(delta_h)
    except Exception:
        features[f"{prefix}_time_since_last"] = np.nan

    return features


def compute_abnormal_features(
    valid_labs: pd.DataFrame,
    patient_id: str,
    lab: str,
) -> dict:
    """Count and percentage of abnormal (H or L) results for a lab."""
    subset = valid_labs[
        (valid_labs["patient_id"] == patient_id) &
        (valid_labs["lab_name"] == lab)
    ]
    total   = len(subset)
    n_abnormal = int((subset["abnormal_flag"].isin(["H", "L"])).sum())
    pct = round(100 * n_abnormal / total, 1) if total > 0 else 0.0
    return {
        f"{lab}_n_abnormal":   n_abnormal,
        f"{lab}_pct_abnormal": pct,
    }


# ---------------------------------------------
# Anion gap
# ---------------------------------------------

def compute_anion_gap(
    sodium: float, chloride: float, bicarbonate: float
):
    """Anion gap = Na - (Cl + HCO3). Normal ~8-12 mmol/L."""
    if any(pd.isna(v) for v in [sodium, chloride, bicarbonate]):
        return None
    return sodium - (chloride + bicarbonate)


# ---------------------------------------------
# Label generation
# ---------------------------------------------

def build_dka_labels(
    valid_labs: pd.DataFrame,
    conditions: pd.DataFrame,
    diabetic_patients: set,
) -> pd.DataFrame:
    """
    Create a binary DKA-risk label per patient.

    Positive label (DKA risk) = patient has a diabetes diagnosis AND shows
    at least one indicator of poor glycaemic control:
      - Any glucose > 100 mg/dL  (above normal fasting reference range)
      - OR any bicarbonate < 22 mmol/L (low-end of normal = early acidosis risk)
      - OR any potassium outside normal range (< 3.5 or > 5.0 mmol/L)

    This is intentionally broad for the Synthea synthetic dataset where
    DKA-severity values (glucose > 250) are not generated. In a real clinical
    deployment (MIMIC-IV) the thresholds would be tightened.

    Returns DataFrame with columns: patient_id, dka_risk_label
    """
    def any_exceeds(lab_name, threshold, above=True):
        sub = valid_labs[valid_labs["lab_name"] == lab_name]
        if sub.empty:
            return set()
        if above:
            return set(sub.loc[sub["value_std"] > threshold, "patient_id"].unique())
        else:
            return set(sub.loc[sub["value_std"] < threshold, "patient_id"].unique())

    elevated_glucose   = any_exceeds("glucose",     100.0,  above=True)
    low_bicarb         = any_exceeds("bicarbonate",  22.0,  above=False)
    low_potassium      = any_exceeds("potassium",     3.5,  above=False)
    high_potassium     = any_exceeds("potassium",     5.0,  above=True)

    biochemical_signal = elevated_glucose | low_bicarb | low_potassium | high_potassium

    patients = valid_labs["patient_id"].unique()
    labels = []
    for pid in patients:
        has_diabetes = pid in diabetic_patients
        has_signal   = pid in biochemical_signal
        dka_label    = int(has_diabetes and has_signal)
        labels.append({"patient_id": pid, "dka_risk_label": dka_label})

    return pd.DataFrame(labels)


# ---------------------------------------------
# Main feature matrix builder
# ---------------------------------------------

def build_feature_matrix(
    gated_labs: pd.DataFrame,
    conditions: pd.DataFrame,
    diabetic_patients: set,
) -> pd.DataFrame:
    """
    Build the complete feature matrix for all patients.

    Parameters
    ----------
    gated_labs       : output of quality_gate_service.run_quality_gate
    conditions       : raw conditions DataFrame
    diabetic_patients: set of patient_ids with diabetes diagnosis

    Returns
    -------
    feature_df : DataFrame with patient_id, all features, dka_risk_label
    """
    # Only use valid labs for features
    valid_labs = gated_labs[gated_labs["is_valid"]].copy()

    # Rejection stats per patient
    total_per_patient    = gated_labs.groupby("patient_id").size()
    valid_per_patient    = valid_labs.groupby("patient_id").size()
    rejected_per_patient = total_per_patient.sub(valid_per_patient, fill_value=0)

    # Chloride needed for computed anion gap fallback; deduplicate if already in MODEL_LABS
    all_labs_needed = list(dict.fromkeys(MODEL_LABS + ["chloride"]))

    patients = valid_labs["patient_id"].unique()
    rows = []

    for pid in patients:
        pt_valid = valid_labs[valid_labs["patient_id"] == pid]
        feat = {"patient_id": pid}

        # -- Per-lab features ------------------------------------------
        for lab in all_labs_needed:
            lab_vals = pt_valid[pt_valid["lab_name"] == lab].sort_values("specimen_time")
            lab_feats = compute_lab_features(
                lab_vals["value_std"], lab_vals["specimen_time"], lab
            )
            feat.update(lab_feats)

            # Abnormal count (only for MODEL_LABS, not chloride helper)
            if lab in MODEL_LABS:
                feat.update(compute_abnormal_features(valid_labs, pid, lab))

        # -- Anion gap (computed fallback) --------------------------------
        # anion_gap is a MODEL_LAB so its features come from measured values
        # in MIMIC. For Synthea (where it is not measured), we compute it
        # from Na / Cl / HCO3 as a fallback.
        ag_latest = feat.get("anion_gap_latest")
        if ag_latest is None or (isinstance(ag_latest, float) and np.isnan(ag_latest)):
            ag = compute_anion_gap(
                feat.get("sodium_latest"),
                feat.get("chloride_latest"),
                feat.get("bicarbonate_latest"),
            )
            feat["anion_gap_latest"] = ag if ag is not None else np.nan

        # -- Demographics ------------------------------------------------
        age_vals = pt_valid["age_at_test"].dropna()
        feat["age"] = float(age_vals.iloc[-1]) if not age_vals.empty else np.nan

        gender = pt_valid["gender"].dropna()
        feat["gender_encoded"] = (
            1.0 if (not gender.empty and gender.iloc[-1] == "M") else 0.0
        )

        # -- Global quality stats ----------------------------------------
        feat["n_valid_labs"]    = int(valid_per_patient.get(pid, 0))
        feat["n_rejected_labs"] = int(rejected_per_patient.get(pid, 0))
        total = feat["n_valid_labs"] + feat["n_rejected_labs"]
        feat["rejection_rate"]  = (
            round(feat["n_rejected_labs"] / total, 4) if total > 0 else 0.0
        )

        rows.append(feat)

    feature_df = pd.DataFrame(rows)

    # -- Labels ----------------------------------------------------------
    labels_df = build_dka_labels(valid_labs, conditions, diabetic_patients)
    feature_df = feature_df.merge(labels_df, on="patient_id", how="left")
    feature_df["dka_risk_label"] = feature_df["dka_risk_label"].fillna(0).astype(int)

    return feature_df


# ---------------------------------------------
# Feature column list (used by model service)
# ---------------------------------------------

def get_feature_columns() -> list:
    """Return the ordered list of feature column names expected by the model."""
    cols = []
    for lab in MODEL_LABS:
        for suffix in ["latest", "mean", "min", "max", "std", "slope",
                        "time_since_last", "n_abnormal", "pct_abnormal"]:
            cols.append(f"{lab}_{suffix}")
    # Note: anion_gap is in MODEL_LABS so anion_gap_latest is already in cols above.
    # Do NOT append it again here -- that would create a duplicate (shape mismatch at inference).
    cols += ["age", "gender_encoded",
             "n_valid_labs", "n_rejected_labs", "rejection_rate"]
    return cols
