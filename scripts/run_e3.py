"""Build the E3 error-analysis sample from saved test predictions.

Run from the repository root after E0, E1, and E2:

    python scripts/run_e3.py
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.errors import (  # noqa: E402
    LONG_TOKEN_LIMIT,
    MODEL_NAMES,
    PREFIX_TOKENS,
    annotation_sheet,
    annotations_started,
    build_analysis_frame,
    error_count_frame,
    select_sample,
)
from src.rnn import tokenize  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "error_analysis.yaml")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace annotation_sheet.csv even if annotation columns are already filled",
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["prefix_tokens"] != PREFIX_TOKENS or config["long_token_limit"] != LONG_TOKEN_LIMIT:
        parser.error("E3 requires a 256-token prefix and a 512-token long-review limit")
    if list(config["predictions"]) != list(MODEL_NAMES):
        parser.error("The prediction map must list the six E3 models in the expected order")

    test_path = ROOT / config["test_table"]
    if not test_path.exists():
        raise SystemExit(
            f"Missing {test_path}. Run scripts/run_data_audit.py before E3."
        )

    out_dir = ROOT / "results" / "e3"
    sheet_path = out_dir / "annotation_sheet.csv"
    if sheet_path.exists() and not args.force:
        existing = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)
        if annotations_started(existing):
            raise SystemExit(
                "annotation_sheet.csv already has notes. Re-run with --force to replace it."
            )

    reviews = pd.read_parquet(test_path)
    predictions = {}
    for name, relative in config["predictions"].items():
        path = ROOT / relative
        if not path.exists():
            raise SystemExit(f"Missing predictions for {name}: {path}")
        predictions[name] = pd.read_csv(path)

    tokens = [tokenize(text) for text in reviews["text_clean"]]
    frame = build_analysis_frame(reviews, predictions, tokens)
    sample = select_sample(frame, config["sample_sizes"], config["seed"])
    counts = error_count_frame(frame, sample, config["sample_sizes"])
    sheet = annotation_sheet(sample)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_snapshot.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    counts.to_csv(out_dir / "error_counts.csv", index=False)
    sample.to_csv(out_dir / "sample.csv", index=False)
    sheet.to_csv(sheet_path, index=False)
    print(counts.to_string(index=False))
    print(f"Wrote {len(sample)} reviews to {out_dir}")


if __name__ == "__main__":
    main()
