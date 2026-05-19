from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import joblib


DEFAULT_SOURCE = Path(r"C:/Users/ganhaoran/Desktop/formal(1)/formal/models/final_selected_calibrated_model_bundle.joblib")
DEFAULT_MANIFEST = Path(r"C:/Users/ganhaoran/Desktop/formal(1)/formal/manifest.json")
DEFAULT_RULES = Path(r"C:/Users/ganhaoran/Desktop/formal(1)/formal/tables/feature_engineering_rules.json")
WEB_ROOT = Path(__file__).resolve().parent
MODEL_DIR = WEB_ROOT / "models"


def export_model(source: Path, manifest: Path | None, rules: Path | None) -> None:
    if not source.exists():
        raise FileNotFoundError(f"Source model bundle not found: {source}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(source)
    required = {"selected_features", "feature_engineering_rules", "scaler", "final_threshold"}
    missing = sorted(required - set(bundle))
    if missing:
        raise RuntimeError(f"Source bundle is missing required keys: {missing}")

    shutil.copy2(source, MODEL_DIR / "best_model.pkl")
    shutil.copy2(source, MODEL_DIR / "final_selected_calibrated_model_bundle.joblib")

    selected = list(bundle["selected_features"])
    (MODEL_DIR / "selected_features.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metadata = {
        "model_source": str(source),
        "web_model_file": "models/best_model.pkl",
        "target": "New_Onset_AF",
        "final_algorithm": bundle.get("best_model_name"),
        "probability_calibration": bundle.get("calibration_strategy"),
        "final_threshold": bundle.get("final_threshold"),
        "selected_features": selected,
    }
    (MODEL_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if manifest and manifest.exists():
        shutil.copy2(manifest, MODEL_DIR / "model_manifest.json")
    if rules and rules.exists():
        shutil.copy2(rules, MODEL_DIR / "feature_engineering_rules.json")

    print(f"Exported web model to {MODEL_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the POAF model bundle for the Streamlit web calculator.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Path to final_selected_calibrated_model_bundle.joblib")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Optional model manifest JSON")
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES, help="Optional feature engineering rules JSON")
    args = parser.parse_args()
    export_model(args.source, args.manifest, args.rules)


if __name__ == "__main__":
    main()
