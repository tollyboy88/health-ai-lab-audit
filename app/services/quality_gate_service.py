"""
Clinical Data Quality Gate - core innovation.
All rules are fully vectorised (no Python row loops) for performance.

Rules:
  1. Missing values
  2. Impossible physiological values
  3. Reference range misconfiguration
  4. Duplicate rows                          (Synthea + MIMIC)
  4b. Duplicate specimen conflict            (MIMIC: same specimen_id, conflicting values)
  5. Timestamp ordering errors
  5b. Result delay                           (MIMIC: storetime - charttime > 24 h)
  6. Delta check (implausible change rate per hour)
  7. Medication interference                 (warning, not rejection)
  8. Comment-based quality warning           (MIMIC: lab_comment keywords)
  9. DKA biochemical pattern                 (encounter-level cross-lab annotation)
"""
import pandas as pd
import numpy as np
from app.utils.constants import IMPOSSIBLE_BOUNDS, DELTA_THRESHOLDS_PER_HOUR


def run_quality_gate(labs, encounters, interfering_meds):
    """
    Apply all quality rules to the standardised labs DataFrame.
    Returns labs with extra columns:
      is_valid, rejection_reason, quality_score,
      med_warning, comment_warning, dka_pattern_flag
    """
    df = labs.copy().reset_index(drop=True)
    n = len(df)

    # One list of issues per row
    issues = [[] for _ in range(n)]

    # -- Rule 1a: Missing value ------------------------------------------------
    miss = df["value_std"].isna()
    for pos in df.index[miss].tolist():
        issues[pos].append("MISSING_VALUE")

    # -- Rule 1b: Impossible values --------------------------------------------
    for lab_name, (lo, hi) in IMPOSSIBLE_BOUNDS.items():
        mask = (df["lab_name"] == lab_name) & (
            (df["value_std"] < lo) | (df["value_std"] > hi)
        )
        for pos in df.index[mask].tolist():
            v = df.at[pos, "value_std"]
            issues[pos].append(f"IMPOSSIBLE_VALUE:{lab_name}={v:.1f} outside [{lo},{hi}]")

    # -- Rule 2: Reference range misconfiguration ------------------------------
    bad_rng = df["ref_low"].notna() & df["ref_high"].notna() & (df["ref_low"] >= df["ref_high"])
    for pos in df.index[bad_rng].tolist():
        issues[pos].append("RANGE_MISCONFIGURATION")

    # -- Rule 3: Duplicate rows ------------------------------------------------
    dup_cols = ["patient_id", "encounter_id", "lab_name", "specimen_time", "value_std"]
    dup_mask = df.duplicated(subset=dup_cols, keep="first")
    for pos in df.index[dup_mask].tolist():
        issues[pos].append("DUPLICATE_ROW")

    # -- Rule 4b: Duplicate specimen conflict (MIMIC) --------------------------
    # Same specimen_id + lab_name but different numeric values = conflicting results
    if "specimen_id" in df.columns:
        sid_col = df["specimen_id"].astype(str)
        valid_spec = df[sid_col.notna() & ~sid_col.isin({"", "nan", "None"})].copy()
        if not valid_spec.empty:
            spec_grp = valid_spec.groupby(
                [sid_col.loc[valid_spec.index], "lab_name"]
            )
            conflict_keys = set(
                k for k, g in spec_grp["value_std"]
                if g.dropna().nunique() > 1
            )
            if conflict_keys:
                for pos in valid_spec.index:
                    k = (sid_col.at[pos], valid_spec.at[pos, "lab_name"])
                    if k in conflict_keys:
                        issues[pos].append("DUPLICATE_SPECIMEN_CONFLICT")

    # -- Rule 4: Timestamp errors (vectorised merge) ---------------------------
    enc_lu = encounters.set_index("encounter_id")[["START", "STOP"]]
    mg = df[["encounter_id", "specimen_time"]].merge(
        enc_lu, left_on="encounter_id", right_index=True, how="left"
    )
    early = mg["START"].notna() & (mg["specimen_time"] < mg["START"])
    for pos in early[early].index.tolist():
        issues[pos].append("TIMESTAMP_ERROR:specimen_before_encounter_start")

    late_cand = mg["STOP"].notna() & (~early)
    late_days = (mg["specimen_time"] - mg["STOP"]).dt.total_seconds() / 86400
    late = late_cand & (late_days > 30)
    for pos in late[late].index.tolist():
        issues[pos].append("TIMESTAMP_ERROR:specimen_over30d_after_encounter")

    # -- Rule 5b: Result delay (MIMIC charttime to storetime) ------------------
    # >24 h from collection to result entry = probable transcription delay / error
    if "result_store_time" in df.columns:
        both_known = df["result_store_time"].notna() & df["specimen_time"].notna()
        if both_known.any():
            delay_hrs = (
                (df["result_store_time"] - df["specimen_time"])
                .dt.total_seconds() / 3600.0
            )
            excessive = both_known & (delay_hrs > 24)
            negative  = both_known & (delay_hrs < -0.5)   # store before collect
            for pos in df.index[excessive].tolist():
                hrs = delay_hrs.at[pos]
                issues[pos].append(f"RESULT_DELAY:{hrs:.1f}h_store_after_collect")
            for pos in df.index[negative].tolist():
                issues[pos].append("RESULT_DELAY:store_before_collect")

    # -- Rule 5: Delta check (fully vectorised, pandas-version-safe) ----------
    # FIX: Use a single string group key instead of list-of-Series groupby,
    # which behaves inconsistently across pandas versions on Windows vs Linux.
    sorted_df = df.sort_values(
        ["patient_id", "encounter_id", "lab_name", "specimen_time"]
    )

    # Single composite key -- safe across all pandas versions
    group_key = (
        sorted_df["patient_id"].astype(str) + "||" +
        sorted_df["encounter_id"].astype(str) + "||" +
        sorted_df["lab_name"]
    )

    # Time difference in hours using timedelta arithmetic (no int64 cast needed)
    dt_hr = (
        sorted_df["specimen_time"]
        .groupby(group_key)
        .diff()
        .dt.total_seconds() / 3600.0
    )

    # Value difference
    dv_abs = sorted_df["value_std"].groupby(group_key).diff().abs()

    # Rate = |delta_value| / delta_hours (NaN where dt_hr <= 0)
    safe_dt = dt_hr.where(dt_hr > 0)
    rate = dv_abs / safe_dt

    thr_series = sorted_df["lab_name"].map(DELTA_THRESHOLDS_PER_HOUR)
    flagged = rate.notna() & thr_series.notna() & (rate > thr_series)

    for pos in sorted_df.index[flagged].tolist():
        lab = sorted_df.at[pos, "lab_name"]
        thr = DELTA_THRESHOLDS_PER_HOUR.get(lab, 0)
        r = rate.at[pos]
        issues[pos].append(f"DELTA_CHECK_FAIL:{lab}_rate={r:.1f}/hr_threshold={thr}/hr")

    # -- Rule 6: Medication interference (warning, not rejection) --------------
    med_warnings = _flag_med_interference(df, interfering_meds)

    # -- Rule 8: Comment-based quality warnings (MIMIC) ------------------------
    comment_warnings = _flag_comment_quality(df)

    # -- Rule 9: DKA biochemical pattern (encounter-level) ---------------------
    dka_flags = _flag_dka_pattern(df)

    # -- Assemble columns ------------------------------------------------------
    df["rejection_reason"] = ["; ".join(v) if v else None for v in issues]
    df["is_valid"]         = df["rejection_reason"].isna()
    df["quality_score"]    = [max(0.0, 1.0 - 0.25 * len(v)) if v else 1.0 for v in issues]
    df["med_warning"]      = med_warnings
    df["comment_warning"]  = comment_warnings
    df["dka_pattern_flag"] = dka_flags

    return df


def _flag_med_interference(df, interfering_meds):
    """Vectorised medication interference flagging. Returns list aligned to df."""
    warnings = [None] * len(df)
    if interfering_meds is None or len(interfering_meds) == 0:
        return warnings

    affected = set(interfering_meds["patient_id"].unique())
    for pid in affected:
        pt_idx = df.index[df["patient_id"] == pid].tolist()
        if not pt_idx:
            continue
        pt_labs = df.loc[pt_idx]
        pt_meds = interfering_meds[interfering_meds["patient_id"] == pid]

        for _, med in pt_meds.iterrows():
            itype = med["interference_type"]
            lab_target = "glucose" if itype == "glucose_elevating" else "potassium"
            action = "elevate" if "elevating" in itype else "deplete"

            m_start = med["START"]
            m_stop  = med["STOP"]

            cand = pt_labs[pt_labs["lab_name"] == lab_target]
            if cand.empty:
                continue

            for pos in cand.index.tolist():
                spec_t = df.at[pos, "specimen_time"]
                after_start = pd.isna(m_start) or spec_t >= m_start
                before_stop = pd.isna(m_stop)  or spec_t <= m_stop
                if after_start and before_stop:
                    warnings[pos] = (
                        f"MED_INTERFERENCE:{med['DESCRIPTION'][:40]}_may_{action}_{lab_target}"
                    )

    return warnings


_COMMENT_QUALITY_KEYWORDS = [
    "cancel", "corrected", "correction", "contaminated", "contamination",
    "qns", "quantity not sufficient", "hemolyzed", "haemolyzed",
    "icteric", "lipemic", "lipaemic", "clotted", "insufficient",
    "error", "wrong", "mislabeled", "unlabeled", "duplicate order",
    "in process", "not done", "see note",
]


def _flag_comment_quality(df: pd.DataFrame) -> list:
    """
    Scan lab_comment for quality-relevant keywords (MIMIC).
    Returns list aligned to df -- None or warning string.
    """
    warnings = [None] * len(df)
    if "lab_comment" not in df.columns:
        return warnings
    comments = df["lab_comment"].fillna("").str.lower()
    for i, txt in enumerate(comments):
        if not txt:
            continue
        for kw in _COMMENT_QUALITY_KEYWORDS:
            if kw in txt:
                short = txt[:60].replace("\n", " ")
                warnings[i] = f"COMMENT_QUALITY:{kw.upper()}|{short}"
                break   # one warning per row is sufficient
    return warnings


# DKA biochemical criteria (encounter-level cross-lab pattern)
_DKA_GLUCOSE_THRESHOLD   = 200.0   # mg/dL  (broad; true DKA often >250)
_DKA_BICARB_THRESHOLD    = 18.0    # mEq/L
_DKA_PH_THRESHOLD        = 7.30
_DKA_ANION_GAP_THRESHOLD = 16.0    # mEq/L  (elevated gap = unmeasured acids)


def _flag_dka_pattern(df: pd.DataFrame) -> list:
    """
    Encounter-level DKA biochemical pattern detection.

    Flags all lab rows for an encounter as "DKA_PATTERN" when the same
    encounter has contemporaneous evidence of:
      elevated glucose (> 200 mg/dL)      AND
      low bicarbonate (< 18 mEq/L)        AND
      at least one of:
          low pH (< 7.30)
          elevated anion gap (> 16 mEq/L)
          positive ketone

    Returns list aligned to df -- None or "DKA_PATTERN".
    """
    flags = [None] * len(df)
    if "encounter_id" not in df.columns:
        return flags

    dka_encounters = set()
    for enc_id, grp in df.groupby("encounter_id"):
        def _latest(lab_name):
            sub = grp[(grp["lab_name"] == lab_name) & grp["value_std"].notna()]
            return sub["value_std"].iloc[-1] if not sub.empty else np.nan

        glucose = _latest("glucose")
        bicarb  = _latest("bicarbonate")
        ph      = _latest("ph")
        ag      = _latest("anion_gap")
        ketone  = _latest("ketone")

        high_glucose = (not np.isnan(glucose)) and (glucose > _DKA_GLUCOSE_THRESHOLD)
        low_bicarb   = (not np.isnan(bicarb))  and (bicarb  < _DKA_BICARB_THRESHOLD)
        acidosis     = (
            ((not np.isnan(ph))     and ph  < _DKA_PH_THRESHOLD)        or
            ((not np.isnan(ag))     and ag  > _DKA_ANION_GAP_THRESHOLD)  or
            ((not np.isnan(ketone)) and ketone > 0)
        )
        if high_glucose and low_bicarb and acidosis:
            dka_encounters.add(enc_id)

    if dka_encounters:
        for i, enc_id in enumerate(df["encounter_id"]):
            if enc_id in dka_encounters:
                flags[i] = "DKA_PATTERN"

    return flags


def build_audit_summary(gated_labs):
    """Return a structured summary dict of quality gate results."""
    total   = len(gated_labs)
    valid   = int(gated_labs["is_valid"].sum())
    invalid = total - valid

    # Issue-type breakdown
    issue_counts = {}
    rejected = gated_labs.loc[~gated_labs["is_valid"], "rejection_reason"].dropna()
    for cell in rejected:
        for part in cell.split("; "):
            key = part.split(":")[0] if ":" in part else part
            issue_counts[key] = issue_counts.get(key, 0) + 1

    # Per-lab stats
    per_lab = {}
    for lab, grp in gated_labs.groupby("lab_name"):
        t = len(grp)
        v = int(grp["is_valid"].sum())
        r = t - v
        per_lab[lab] = {
            "total": t,
            "valid": v,
            "rejected": r,
            "rejection_rate_pct": round(100 * r / t, 1) if t else 0.0,
        }

    comment_col = (gated_labs.get("comment_warning")
                   if isinstance(gated_labs, pd.DataFrame) else None)
    dka_col     = (gated_labs.get("dka_pattern_flag")
                   if isinstance(gated_labs, pd.DataFrame) else None)

    return {
        "total_results":               total,
        "valid_results":               valid,
        "invalid_results":             invalid,
        "overall_rejection_pct":       round(100 * invalid / total, 1) if total else 0.0,
        "issue_counts":                issue_counts,
        "per_lab_stats":               per_lab,
        "rows_with_med_warning":       int(
            pd.Series(gated_labs["med_warning"]).notna().sum()
        ),
        "rows_with_comment_warning":   int(
            pd.Series(comment_col).notna().sum() if comment_col is not None else 0
        ),
        "encounters_with_dka_pattern": int(
            gated_labs.loc[
                pd.Series(dka_col).fillna("") == "DKA_PATTERN", "encounter_id"
            ].nunique() if dka_col is not None else 0
        ),
    }
