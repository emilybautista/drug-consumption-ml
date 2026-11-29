"""Load model artifacts and prepare analysis results for API responses; does not train models or handle web routes."""

import json

from drugml.labels import SUBSTANCE_LABELS
from drugml.ml.ingest import REPO_ROOT
from drugml.responses import (
    MetricsResponse,
    ProfilesResponse,
    SimilarPair,
    SubstanceMetrics,
)

ARTIFACTS_DIR = REPO_ROOT / "artifacts"


def read_artifact(name):
    """Read one JSON file from artifacts/."""

    with open(ARTIFACTS_DIR / name) as file:
        return json.load(file)


def load_metrics():
    """Return model scores for every substance."""
    data = read_artifact("metrics.json")
    substances = []
    for substance, result in data.items():
        substances.append(
            SubstanceMetrics.model_validate({"substance": substance, "label": SUBSTANCE_LABELS[substance], **result})
        )
    return MetricsResponse(substances=substances)


def load_profiles():
    """Return profile distances, ready for a heatmap."""

    data = read_artifact("profiles.json")

    # Distances are stored as a dict of dicts; turn them into a grid
    between = data["between"]
    names = list(between)
    grid = []
    for a in names:
        row = []
        for b in names:
            row.append(between[a][b])
        grid.append(row)

    # The key has spaces in profiles.json
    pairs = [SimilarPair.model_validate(p) for p in data["most similar pairs"]]

    return ProfilesResponse(
        excluded=data["excluded"],
        average_within=data["average_within"],
        average_between=data["average_between"],
        substances=names,
        distances=grid,
        most_similar_pairs=pairs,
        labels={name: SUBSTANCE_LABELS[name] for name in names},
    )
