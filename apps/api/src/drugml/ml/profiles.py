import json

import pandas as pd

from drugml.ml.ingest import REPO_ROOT

with open(REPO_ROOT / "artifacts" / "metrics.json") as file:
    metrics = json.load(file)


# data matrix: one row per substance, one column per trait
def make_table(tree):
    rows = {}
    for substance in metrics:
        features = metrics[substance]["feature_frequencies"][tree]["features"]
        shares = {}
        for trait in features:
            shares[trait] = features[trait]["frequency"]
        rows[substance] = shares
    return pd.DataFrame(rows).T


table = make_table("tree, entropy, depth 5")
other_table = make_table("tree, entropy, min 20 per leaf")

# Manhattan distance between every pair of substances: how alike two drug trait profiles are 
all_pairs = {}
for a in table.index:
    all_pairs[a] = (table - table.loc[a]).abs().sum(axis=1)

all_distances = pd.DataFrame(all_pairs)
print(all_distances.round(2).to_string())

# test where we look at two different substances vs. the same substance twice
#if drugs differ from each other far more than each differs from itself, that supports unique drug profiles
different_drug = all_distances.loc["cannabis", "lsd"]
same_drug = (table.loc["cannabis"] - other_table.loc["cannabis"]).abs().sum()

print("different-drug difference:", round(different_drug, 2))
print("same-drug difference:", round(same_drug, 2))