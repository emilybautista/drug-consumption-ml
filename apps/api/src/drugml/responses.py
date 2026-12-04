"""Define Pydantic response models that specify the JSON structure returned by the API."""

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


class CamelModel(BaseModel):
    """Base model: snake_case in Python, camelCase in JSON."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class ModelMetrics(CamelModel):
    """Scores for one model on one substance."""

    model: str
    train_error: float
    test_error: float
    sensitivity: float
    specificity: float
    cv_error: float
    cv_sensitivity: float
    cv_specificity: float

    # Confusion matrix counts on the held-out 20% test set
    test_tp: int
    test_fn: int
    test_tn: int
    test_fp: int

    # Confusion matrix counts from out-of-fold cross-validation predictions (all respondents)
    cv_tp: int
    cv_fn: int
    cv_tn: int
    cv_fp: int


class SubstanceMetrics(CamelModel):
    """Baselines, low-support flag, and all model scores for one substance."""

    substance: str
    label: str
    baseline_error: float
    cv_baseline_error: float
    low_support: bool
    models: list[ModelMetrics]


class MetricsResponse(CamelModel):
    """Model scores for every substance."""

    substances: list[SubstanceMetrics]


class SimilarPair(CamelModel):
    """Two substances with similar profiles and the traits they share."""

    substances: list[str]
    distance: float
    shared_traits: dict[str, dict[str, float]]


class ProfilesResponse(CamelModel):
    """Profile distances between substances for the heatmap."""

    excluded: list[str]
    average_within: float
    average_between: float
    substances: list[str]
    distances: list[list[float]]
    most_similar_pairs: list[SimilarPair]
    labels: dict[str, str]
