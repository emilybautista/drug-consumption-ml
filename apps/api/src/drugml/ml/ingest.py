"""Download the UCI "Drug Consumption (Quantified)" dataset once and save it to data/raw/.

Usage (from the repo root):

    uv run --project apps/api python -m drugml.ml.ingest
    uv run --project apps/api python -m drugml.ml.ingest --force

The download is skipped when the files already exist, so every teammate works
from the same bytes. MANIFEST.json records row counts, a SHA-256 per file, and
when the data was fetched, so a changed file is easy to spot in git.

Dataset: https://archive.ics.uci.edu/dataset/373/drug+consumption+quantified
License: CC BY 4.0. See README for the citation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd

UCI_ID = 373
EXPECTED_ROWS = 1885
EXPECTED_FEATURES = 12
EXPECTED_TARGETS = 19  # 18 real substances + the fictitious Semeron

REPO_ROOT = Path(__file__).resolve().parents[5]
RAW_DIR = REPO_ROOT / "data" / "raw"

OUTPUT_FILES = [
    "features.csv",
    "targets.csv",
    "drug_consumption.csv",
    "variables.csv",
    "metadata.json",
    "MANIFEST.json",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_raw(path: Path = RAW_DIR / "drug_consumption.csv") -> pd.DataFrame:
    """Load the raw drug consumption dataset."""
    data = pd.read_csv(path)
    # renamed because UCI mispelled "impulsive"
    data = data.rename(columns={"impuslive": "impulsive"})
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download even if data/raw/ is populated",
    )
    args = parser.parse_args()

    if not args.force and all((RAW_DIR / name).exists() for name in OUTPUT_FILES):
        print(f"Data already in {RAW_DIR.relative_to(REPO_ROOT)}/ - skipping download.")
        print("Use --force to fetch again.")
        return

    # Imported here so `--help` works even before dependencies are installed.
    from ucimlrepo import fetch_ucirepo

    print(f"Fetching UCI dataset {UCI_ID} ...")
    dataset = fetch_ucirepo(id=UCI_ID)

    features = dataset.data.features
    targets = dataset.data.targets
    ids = dataset.data.ids

    # Sanity checks: fail loudly if UCI ever changes the dataset under us.
    if len(features) != EXPECTED_ROWS:
        raise SystemExit(f"Expected {EXPECTED_ROWS} rows, got {len(features)}")
    if features.shape[1] != EXPECTED_FEATURES:
        raise SystemExit(
            f"Expected {EXPECTED_FEATURES} features, got {features.shape[1]}"
        )
    if targets.shape[1] != EXPECTED_TARGETS:
        raise SystemExit(f"Expected {EXPECTED_TARGETS} targets, got {targets.shape[1]}")
    if features.isna().any().any() or targets.isna().any().any():
        raise SystemExit("Unexpected missing values (UCI says there are none)")

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    features.to_csv(RAW_DIR / "features.csv", index=False)
    targets.to_csv(RAW_DIR / "targets.csv", index=False)

    combined = features.join(targets)
    if ids is not None and len(ids.columns) > 0:
        combined = ids.join(combined)
    combined.to_csv(RAW_DIR / "drug_consumption.csv", index=False)

    dataset.variables.to_csv(RAW_DIR / "variables.csv", index=False)
    (RAW_DIR / "metadata.json").write_text(
        json.dumps(dataset.metadata, indent=2, default=str), encoding="utf-8"
    )

    manifest = {
        "uci_id": UCI_ID,
        "fetched_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "ucimlrepo_version": version("ucimlrepo"),
        "rows": len(features),
        "feature_columns": list(features.columns),
        "target_columns": list(targets.columns),
        "sha256": {
            name: sha256(RAW_DIR / name)
            for name in OUTPUT_FILES
            if name != "MANIFEST.json"
        },
    }
    (RAW_DIR / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"Saved {len(features)} rows to {RAW_DIR.relative_to(REPO_ROOT)}/")
    for name in OUTPUT_FILES:
        print(f"  - {name}")


if __name__ == "__main__":
    main()
