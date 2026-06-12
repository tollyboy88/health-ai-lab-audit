"""
End-to-end pipeline test — runs the full pipeline without the web UI.
Execute with: python run_pipeline_test.py

This script:
1. Copies Synthea CSVs to raw data dir
2. Runs ingestion + quality gate
3. Builds feature matrix
4. Trains the model
5. Runs predictions
6. Prints a full report
"""
import sys
import shutil
from pathlib import Path

# Make sure project root is on the path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR, FEATURES_DATA_DIR, MODEL_PATH
from app.services.ingestion_service import run_ingestion
from app.services.quality_gate_service import run_quality_gate, build_audit_summary
from app.services.feature_engineering import build_feature_matrix
from app.services.model_service import train_model, load_pipeline, predict_patient

import pandas as pd

def banner(text):
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}")


def main():
    # ─────────────────────────────────────────
    # 1. Copy Synthea CSVs
    # ─────────────────────────────────────────
    banner("STEP 1: Copy Synthea CSV files")
    synthea_dir = PROJECT_ROOT.parent / "csv file"

    if not synthea_dir.exists():
        print(f"ERROR: Synthea CSV directory not found at {synthea_dir}")
        sys.exit(1)

    required_files = ["patients.csv", "encounters.csv", "observations.csv",
                      "conditions.csv", "medications.csv"]
    for f in required_files:
        src = synthea_dir / f
        if src.exists():
            shutil.copy(src, RAW_DATA_DIR / f)
            print(f"  Copied {f}")
        else:
            print(f"  WARNING: {f} not found in {synthea_dir}")

    # ─────────────────────────────────────────
    # 2. Ingestion + Standardisation
    # ─────────────────────────────────────────
    banner("STEP 2: Data Ingestion & Standardisation")
    ingested = run_ingestion(RAW_DATA_DIR)

    labs = ingested["labs_standardised"]
    print(f"  Total lab records (target labs): {len(labs):,}")
    print(f"  Unique patients: {labs['patient_id'].nunique():,}")
    print(f"  Lab types: {labs['lab_name'].value_counts().to_dict()}")
    print(f"  Diabetic patients: {len(ingested['diabetic_patients']):,}")

    # ─────────────────────────────────────────
    # 3. Quality Gate
    # ─────────────────────────────────────────
    banner("STEP 3: Clinical Data Quality Gate")
    gated_labs = run_quality_gate(
        labs=labs,
        encounters=ingested["encounters"],
        interfering_meds=ingested["interfering_meds"],
    )

    summary = build_audit_summary(gated_labs)
    print(f"  Total lab results:  {summary['total_results']:,}")
    print(f"  Valid results:      {summary['valid_results']:,}")
    print(f"  Rejected results:   {summary['invalid_results']:,}  ({summary['overall_rejection_pct']:.1f}%)")
    print(f"  Medication warnings:{summary['rows_with_med_warning']:,}")
    print(f"\n  Issue breakdown:")
    for issue, count in summary["issue_counts"].items():
        print(f"    {issue}: {count:,}")
    print(f"\n  Per-lab rejection rates:")
    for lab, stats in summary["per_lab_stats"].items():
        if isinstance(stats, dict):
            print(f"    {lab}: {stats['rejection_rate_pct']:.1f}%  ({stats['rejected']}/{stats['total']})")

    # Save processed data
    gated_labs.to_csv(PROCESSED_DATA_DIR / "gated_labs.csv", index=False)

    # ─────────────────────────────────────────
    # 4. Feature Engineering + Labels
    # ─────────────────────────────────────────
    banner("STEP 4: Feature Engineering & Label Generation")
    feature_df = build_feature_matrix(
        gated_labs=gated_labs,
        conditions=ingested["conditions"],
        diabetic_patients=ingested["diabetic_patients"],
    )

    print(f"  Feature matrix shape: {feature_df.shape}")
    print(f"  Positive labels (DKA risk): {feature_df['dka_risk_label'].sum():,} "
          f"({100*feature_df['dka_risk_label'].mean():.1f}%)")
    print(f"  Negative labels:            {(feature_df['dka_risk_label']==0).sum():,}")

    feature_df.to_csv(FEATURES_DATA_DIR / "features.csv", index=False)

    # ─────────────────────────────────────────
    # 5. Model Training
    # ─────────────────────────────────────────
    banner("STEP 5: Model Training (XGBoost)")
    results = train_model(feature_df, save_path=MODEL_PATH)

    print(f"  Model saved to: {results['model_saved_to']}")
    for split in ["train", "val", "test"]:
        m = results.get(split, {})
        if m and m.get("roc_auc"):
            print(f"  {split.upper():5s} — ROC-AUC: {m['roc_auc']:.4f}  "
                  f"Avg-Precision: {m.get('avg_precision','—')}  "
                  f"N={m.get('n_samples','—')} (+{m.get('n_positive','—')})")

    print("\n  Top 10 feature importances:")
    for feat, imp in list(results["feature_importances"].items())[:10]:
        bar = "█" * int(imp * 500)
        print(f"    {feat:<40} {imp:.5f} {bar}")

    # ─────────────────────────────────────────
    # 6. Predictions
    # ─────────────────────────────────────────
    banner("STEP 6: Sample Predictions")
    pipeline_obj = load_pipeline(MODEL_PATH)
    from app.services.feature_engineering import get_feature_columns
    feat_cols = [c for c in get_feature_columns() if c in feature_df.columns]

    sample = feature_df.head(5)
    for _, row in sample.iterrows():
        feats = row[feat_cols].to_dict()
        pred  = predict_patient(feats, pipeline_obj)
        true  = int(row["dka_risk_label"])
        flag  = "⚠️ " if pred["confidence_band"] == "HIGH" else "   "
        print(f"  {flag}Patient {row['patient_id'][:8]}... | "
              f"Score: {pred['risk_score']:.3f} | "
              f"Band: {pred['confidence_band']:8s} | "
              f"True label: {true}")

    banner("✅ Pipeline test COMPLETE")
    print("  You can now start the web interface:")
    print("  FastAPI:   uvicorn app.main:app --reload")
    print("  Streamlit: streamlit run frontend/streamlit_app.py")


if __name__ == "__main__":
    main()
