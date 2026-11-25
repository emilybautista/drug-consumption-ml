"""Clean the dataset, select input features, and prepare consumption targets for modeling."""

import pandas as pd

DROPPED = ["id", "ethnicity"]

FEATURES = [
    "age",
    "gender",
    "education",
    "country",
    "nscore",
    "escore",
    "oscore",
    "ascore",
    "cscore",
    "impulsive",
    "ss",
]

SUBSTANCES = [
    "alcohol",
    "amphet",
    "amyl",
    "benzos",
    "caff",
    "cannabis",
    "choc",
    "coke",
    "crack",
    "ecstasy",
    "heroin",
    "ketamine",
    "legalh",
    "lsd",
    "meth",
    "mushrooms",
    "nicotine",
    "vsa",
]


def remove_overclaimers(df):
    """Remove respondents who reported using the fictional Semeron drug."""
    cleaned = df[df["semer"] == "CL0"]
    count_removed = len(df) - len(cleaned)

    return cleaned, count_removed


def binarize(df, cutoff):
    """Convert substance frequency classes into binary targets."""
    targets = pd.DataFrame()

    for substance in SUBSTANCES:
        values = df[substance].str.removeprefix("CL").astype(int)
        targets[substance] = (values >= cutoff).astype(int)

    return targets


def select_features(df):
    """Return the selected input feature columns."""
    return df[FEATURES]
