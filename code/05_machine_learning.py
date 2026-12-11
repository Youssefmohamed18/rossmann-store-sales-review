"""Train and evaluate the reference Rossmann forecasting pipeline."""
import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ML_ARTIFACTS_DIR, PROCESSED_DIR, RAW_DIR


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ML_ARTIFACTS_DIR,
        help="Folder for the model, validation reports, and forecasts.",
    )
    parser.add_argument(
        "--predict-only", action="store_true",
        help="Regenerate forecast CSVs using the model saved in the output folder.",
    )
    args = parser.parse_args(argv)

    required = [
        PROCESSED_DIR / "train_merged.csv",
        PROCESSED_DIR / "test_merged.csv",
        RAW_DIR / "store.csv",
        RAW_DIR / "sample_submission.csv",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.error("Missing input files. Run phase 2 if needed: " + ", ".join(missing))

    output_dir = args.output_dir.resolve()
    models_dir = output_dir / "models"
    metrics_dir = output_dir / "reports" / "metrics"
    if args.predict_only:
        from src.predict import generate_test_predictions

        if not (models_dir / "selected_model.joblib").is_file():
            parser.error("Saved model is missing. Run phase 5 training first in this output folder.")
        submission = generate_test_predictions(
            PROCESSED_DIR, RAW_DIR, models_dir, metrics_dir
        )
        print(f"Forecast rows: {len(submission):,}")
    else:
        from src.train import train_models

        result = train_models(PROCESSED_DIR, RAW_DIR, models_dir, metrics_dir)
        print(result["model_comparison"].to_string(index=False))
        print(f"Selected model: {result['selected_model']}")
    print(f"Outputs: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
