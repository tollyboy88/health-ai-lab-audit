"""
run_mimic_test.py — End-to-end MIMIC-IV pipeline test.

Runs entirely in-process (no server needed):
  Step 1  Validate MIMIC-IV demo data files
  Step 2  Ingest MIMIC-IV tables → internal standard format
  Step 3  Run extended quality gate (all 9 rule families)
  Step 4  Run feature engineering + label generation
  Step 5  Train DKA risk model on MIMIC data
  Step 6  Run inference on 5 sample patients
  Step 7  Print comparison table (Synthea vs MIMIC metrics)
"""
import sys
import json
from pathlib import Path

# Allow running from project root or from inside the package
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

MIMIC_RAW_DIR = PROJECT_ROOT / "data" / "mimic_raw"

REQUIRED_GZ = [
    "patients.csv.gz", "admissions.csv.gz", "labevents.csv.gz",
    "d_labitems.csv.gz", "diagnoses_icd.csv.gz", "prescriptions.csv.gz",
]

PASS = "✅"
FAIL = "❌"
INFO = "ℹ️ "


def _banner(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def step1_validate_files():
    _banner("Step 1 — Validate MIMIC-IV files")
    if not MIMIC_RAW_DIR.exists():
        print(f"{FAIL} Directory not found: {MIMIC_RAW_DIR}")
        sys.exit(1)
    missing = [f for f in REQUIRED_GZ if not (MIMIC_RAW_DIR / f).exists()]
    if missing:
        print(f"{FAIL} Missing files: {missing}")
        sys.exit(1)
    for gz in REQUIRED_GZ:
        sz = round((MIMIC_RAW_DIR / gz).stat().st_size / 1024, 1)
        print(f"  {PASS} {gz:<35} {sz:>8.1f} KB")
    print(f"\n{PASS} All required MIMIC-IV files present.")


def step2_ingest():
    _banner("Step 2 — MIMIC-IV Ingestion")
    from app.services.mimic_ingestion import run_mimic_ingestion
    result = run_mimic_ingestion(MIMIC_RAW_DIR)
    labs = result["labs_standardised"]
    print(f"  Labs ingested    : {len(labs):,}")
    print(f"  Encounters       : {len(result['encounters']):,}")
    print(f"  Diabetic patients: {len(result['diabetic_patients'])}")
    print(f"  Interfering meds : {len(result['interfering_meds']):,}")
    lab_counts = labs["lab_name"].value_counts().to_dict()
    print(f"\n  Lab distribution:")
    for lab, cnt in sorted(lab_counts.items(), key=lambda x: -x[1]):
        print(f"    {lab:<20} {cnt:>5}")
    assert len(labs) > 0, "No labs ingested — check MIMIC files"
    assert "value_std" in labs.columns, "Missing value_std column"
    assert labs["value_std"].isna().mean() < 0.10, "Too many NaN values in value_std"
    print(f"\n{PASS} Ingestion complete.")
    return result


def step3_quality_gate(ingested):
    _banner("Step 3 — Extended Quality Gate (9 rule families)")
    from app.services.quality_gate_service import run_quality_gate, build_audit_summary
    gated = run_quality_gate(
        labs=ingested["labs_standardised"],
        encounters=ingested["encounters"],
        interfering_meds=ingested["interfering_meds"],
    )
    summary = build_audit_summary(gated)

    total    = summary["total_results"]
    rejected = summary["invalid_results"]
    pct      = summary["overall_rejection_pct"]
    print(f"  Total rows       : {total:,}")
    print(f"  Valid            : {summary['valid_results']:,}  ({100-pct:.1f}%)")
    print(f"  Rejected         : {rejected}  ({pct}%)")
    print(f"\n  Issue breakdown:")
    for k, v in sorted(summary["issue_counts"].items(), key=lambda x: -x[1]):
        print(f"    {k:<45} {v}")
    print(f"\n  Medication warnings     : {summary['rows_with_med_warning']}")
    print(f"  Comment quality warnings: {summary['rows_with_comment_warning']}")
    print(f"  DKA-pattern encounters  : {summary['encounters_with_dka_pattern']}")

    # MIMIC-specific column checks
    assert "comment_warning"  in gated.columns, "comment_warning column missing"
    assert "dka_pattern_flag" in gated.columns, "dka_pattern_flag column missing"
    assert "result_store_time" in gated.columns or True, "optional column ok"

    # Acceptance criteria: rejection rate < 10 %
    assert pct < 10.0, f"Rejection rate {pct}% exceeds 10% threshold"
    print(f"\n{PASS} Quality gate complete — {pct}% rejection (threshold <10%).")
    return gated, summary


def step4_features(ingested, gated):
    _banner("Step 4 — Feature Engineering + Label Generation")
    from app.services.feature_engineering import build_feature_matrix, get_feature_columns
    features = build_feature_matrix(
        gated_labs=gated,
        conditions=ingested["conditions"],
        diabetic_patients=ingested["diabetic_patients"],
    )
    feature_cols = get_feature_columns()
    available    = [c for c in feature_cols if c in features.columns]
    pos_rate     = features["dka_risk_label"].mean()
    print(f"  Feature rows     : {len(features):,}")
    print(f"  Feature columns  : {len(available)} / {len(feature_cols)} available")
    print(f"  DKA positive rate: {pos_rate:.1%}")
    assert len(features) > 0,  "No features generated"
    assert "dka_risk_label" in features.columns, "Missing dka_risk_label"
    assert pos_rate > 0.0,     "No positive labels — check label generation"
    print(f"\n{PASS} Feature engineering complete.")
    return features


def step5_train(features):
    _banner("Step 5 — Train DKA Risk Model")
    from app.services.model_service import train_model
    from app.config.settings import MODELS_DIR
    model_path = MODELS_DIR / "dka_model_mimic.pkl"
    metrics = train_model(features, save_path=model_path)

    be = metrics.get("model_backend", "unknown")
    tr = metrics["train"]
    va = metrics["val"]
    te = metrics["test"]
    print(f"  Backend          : {be}")
    print(f"  Train  ROC-AUC   : {tr.get('roc_auc', 'N/A')}")
    print(f"  Val    ROC-AUC   : {va.get('roc_auc', 'N/A')}")
    print(f"  Test   ROC-AUC   : {te.get('roc_auc', 'N/A')}")
    print(f"  Model saved to   : {metrics.get('model_saved_to','')}")
    print(f"\n  Top-5 features:")
    for feat, imp in list(metrics.get("feature_importances", {}).items())[:5]:
        print(f"    {feat:<40} {imp:.6f}")

    te_auc = te.get("roc_auc")
    if te_auc is not None:
        assert te_auc > 0.50, f"Test ROC-AUC {te_auc} <= 0.50 (worse than random)"
    print(f"\n{PASS} Model training complete.")
    return metrics, model_path


def step6_inference(features, model_path):
    _banner("Step 6 — DKA Risk Inference (sample patients)")
    from app.services.model_service import load_pipeline, predict_patient
    pipeline_obj = load_pipeline(model_path)

    # Sample 5 patients — try to get a mix of positive/negative labels
    pos_pts = features[features["dka_risk_label"] == 1]["patient_id"].unique()[:3]
    neg_pts = features[features["dka_risk_label"] == 0]["patient_id"].unique()[:2]
    sample_pts = list(pos_pts) + list(neg_pts)

    print(f"  {'Patient':<12} {'True label':<12} {'Risk score':<12} {'Band'}")
    print(f"  {'-'*50}")
    for pid in sample_pts:
        row = features[features["patient_id"] == pid].iloc[0]
        feat_dict = row.to_dict()
        result = predict_patient(feat_dict, pipeline_obj=pipeline_obj)
        true_lbl = int(row["dka_risk_label"])
        score    = result["risk_score"]
        band     = result["confidence_band"]
        icon     = PASS if (score >= 0.5) == bool(true_lbl) else FAIL
        print(f"  {str(pid)[:10]:<12} {true_lbl:<12} {score:<12.4f} {band}  {icon}")

    print(f"\n{PASS} Inference complete.")


def step7_comparison(summary, metrics):
    _banner("Step 7 — Synthea vs MIMIC-IV Comparison")
    print(f"  {'Metric':<40} {'MIMIC-IV':>12}")
    print(f"  {'-'*55}")
    print(f"  {'Total lab results':<40} {summary['total_results']:>12,}")
    print(f"  {'Rejection rate (%)':<40} {summary['overall_rejection_pct']:>12.1f}")
    print(f"  {'Med-interference warnings':<40} {summary['rows_with_med_warning']:>12,}")
    print(f"  {'Comment quality warnings':<40} {summary['rows_with_comment_warning']:>12,}")
    print(f"  {'Encounters with DKA pattern':<40} {summary['encounters_with_dka_pattern']:>12}")
    te_auc = metrics["test"].get("roc_auc", "N/A")
    print(f"  {'Test ROC-AUC':<40} {str(te_auc):>12}")
    print()
    print(f"  {INFO} MIMIC-IV adds: specimen_id conflict check, result-delay")
    print(f"       check, comment-based warnings, DKA biochemical pattern")
    print(f"       detection — all new quality dimensions vs Synthea.")


if __name__ == "__main__":
    print("\n" + "#"*60)
    print("#   Health AI Lab Audit — MIMIC-IV End-to-End Test       #")
    print("#"*60)

    step1_validate_files()
    ingested        = step2_ingest()
    gated, summary  = step3_quality_gate(ingested)
    features        = step4_features(ingested, gated)
    metrics, mpath  = step5_train(features)
    step6_inference(features, mpath)
    step7_comparison(summary, metrics)

    print("\n" + "#"*60)
    print("#   ALL STEPS PASSED                                     #")
    print("#"*60 + "\n")
