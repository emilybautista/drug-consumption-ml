"""
Tests for preprocess.py using tests/fixtures/sample.csv.

Fixture: 8 real rows, edited by hand.  id 1 reports Semeron (over-claimer);
id 6 cannabis set to CL6.  Expected values worked out by hand:
- remove_overclaimers: 7 rows remain, count = 1
- cannabis (ids 2-8): CL4, CL3, CL2, CL3, CL6, CL1, CL0
- CL2+ cut point: 1, 1, 1, 1, 1, 0, 0
- CL3+ cut point: 1, 1, 0, 1, 1, 0, 0
"""

from pathlib import Path

from drugml.ml.ingest import load_raw
from drugml.ml.preprocess import (
    binarize,
    prepare,
    remove_overclaimers,
    select_features,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sample.csv"


def test_remove_overclaimers_drops_semeron_users():
    df = load_raw(FIXTURE)
    cleaned, removed = remove_overclaimers(df)
    assert removed == 1
    assert len(cleaned) == 7


def test_binarize_cl2_cutoff():
    df = load_raw(FIXTURE)
    cleaned, _ = remove_overclaimers(df)
    targets = binarize(cleaned, 2)
    assert targets["cannabis"].tolist() == [1, 1, 1, 1, 1, 0, 0]


def test_binarize_cl3_cutoff():
    df = load_raw(FIXTURE)
    cleaned, _ = remove_overclaimers(df)
    targets = binarize(cleaned, 3)
    assert targets["cannabis"].tolist() == [1, 1, 0, 1, 1, 0, 0]


def test_select_features_drops_id_and_ethnicity():
    df = load_raw(FIXTURE)
    cleaned, _ = remove_overclaimers(df)
    features = select_features(cleaned)
    assert "id" not in features.columns
    assert "ethnicity" not in features.columns
    assert "impulsive" in features.columns


def test_prepare_returns_aligned_features_and_targets():
    df = load_raw(FIXTURE)
    X, Y, info = prepare(df, 2)

    assert len(X) == 7
    assert len(Y) == 7
    assert X.index.equals(Y.index)
    assert info["overclaimers_removed"] == 1
