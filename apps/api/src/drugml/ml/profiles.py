import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from drugml.ml.ingest import REPO_ROOT 

#display names from data_dictionary.md
LABELS = {
    "amphet": "Amphetamines",
    "benzos": "Benzodiazepines",
    "cannabis": "Cannabis",
    "coke": "Cocaine",
    "ecstasy": "Ecstasy",
    "legalh": "Legal highs",
    "lsd": "LSD",
    "meth": "Methadone",
    "mushrooms": "Magic mushrooms",
    "nicotine": "Nicotine",
}


#at least one of the two tree doesn't beat the baseline 

def exclude_substance(metrics):
    excluded = set()
    for substance, result in metrics.items():
        baseline = result["cv_baseline_error"]
        for model in result["models"]:
            if model["model"] in ("tree, entropy, depth 5", "tree, entropy, min 20 per leaf"):
                if model["cv_error"] >= baseline:  #makes more or the same amount of mistakes as the laziest possible guess (baseline)
                    excluded.add(substance)
    return excluded


# data matrix: each substance is in a different row, each trait is in a different column 
def make_table(metrics, tree, excluded):
    rows = {}
    for substance in metrics:
        if substance in excluded:
            continue
        features = metrics[substance]["feature_frequencies"][tree]["features"]
        shares = {}
        for trait in features:
            shares[trait] = features[trait]["frequency"]
        rows[substance] = shares
    return pd.DataFrame(rows).T

# Manhattan distance between every pair of substances: how alike two drug trait profiles are 
def two_substances_distance(table):
    all_pairs = {}
    for a in table.index:
        all_pairs[a] = (table - table.loc[a]).abs().sum(axis=1) #
    return pd.DataFrame(all_pairs)

# the closest pairs of substances and the traits both of their trees split on most
def most_similar_substance_profiles(table, distances, n_pairs=3, n_traits=3):
    names = list(distances.index)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):  # each pair counts once
            a = names[i]
            b = names[j]
            pairs.append((distances.loc[a, b], a, b))
    pairs.sort()  # highest trait similariy/smallest distance first

    similar = []
    for distance, a, b in pairs[:n_pairs]:
        # the share of a trait that both substances have in common
        shared = np.minimum(table.loc[a], table.loc[b])
        top = shared[shared > 0].nlargest(n_traits)
        traits = {}
        for trait in top.index:
            traits[trait] = {
                a: float(table.loc[a, trait]),
                b: float(table.loc[b, trait]),
            }
        similar.append(
            {"substances": [a, b], "distance": float(distance), "shared_traits": traits}
        )
    return similar

def substance_profile_heatmap(distances, path):
    names = [LABELS.get(name, name) for name in distances.index] #short name if no label
    figure, axes = plt.subplots(figsize=(9, 7)) #blank 9 x 7 figure
    image = axes.imshow(distances.to_numpy(), cmap="viridis") #draws the heatmap (high feature similarity/small distance = purple, low feature similarity/ great distance)
    axes.set_xticks(range(len(names)), names, rotation = 45, ha = "right") #labels the bottom
    axes.set_yticks(range(len(names)), names) #labels rows
    axes.set_title("Manhattan distance between substance profiles (depth 5)") #set title
    figure.colorbar(image, ax=axes, label="distance") #color key in accordance to feature similarity/distance
    figure.tight_layout() #spacing
    figure.savefig(path, dpi=200) #save image
    plt.close(figure)

def main():
    with open(REPO_ROOT / "artifacts" / "metrics.json") as file:
        metrics = json.load(file)

    excluded_substances = exclude_substance(metrics)
    print(len(excluded_substances), "excluded:", sorted(excluded_substances))

    table = make_table(metrics, "tree, entropy, depth 5", excluded_substances)
    other_table = make_table(metrics, "tree, entropy, min 20 per leaf", excluded_substances)

    #sanity check: do both tables have the same traits
    assert set(table.columns) == set(other_table.columns), "trait columns aare not the same"

    #clear statement in how many substances there are total and how many are bing compared
    print(len(metrics), "total,", len(table), "compared")


    # If I build the tree a little differently, how much does the answer change for the same drug?
    within = (table - other_table).abs().sum(axis=1)

   
    distances = two_substances_distance(table) #compare a set of two drugs

    #count each pair once and skip self-comparisons
    names = list(distances.index)
    between = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            between.append(distances.loc[names[i], names[j]])
    

    similar = most_similar_substance_profiles(table, distances)

    #check whether substances have distinct predictor profiles by testing whether 
    #they differ from each other more than how each substance changes when we adjust the tree settings

    results = {
        "metric": "manhattan",
        "excluded": sorted(excluded_substances),
        "average_within": float(within.mean()),
        "average_between": float(sum(between) / len(between)),
        "within": within.to_dict(),
        "between": distances.to_dict(),
        "most similar pairs": similar,
    }
    with open(REPO_ROOT / "artifacts"/ "profiles.json", "w") as file:
        json.dump(results, file, indent=2)

    substance_profile_heatmap(distances, REPO_ROOT / "artifacts"/ "profiles_heatmap.png")

    print("average different-drug difference:", round(results["average_between"], 2))
    print("average same-drug difference:", round(results["average_within"], 2))

    #which traits make up each drug's profile
    print("\nmost similar substances:")
    for pair in similar:
        a, b = pair["substances"]
        print(f"{a} and {b} (distance {pair['distance']:.2f})")
        for trait, shares in pair["shared_traits"].items():
            print(f"  {trait}: {a} {shares[a]:.2f}, {b} {shares[b]:.2f}")


if __name__ == "__main__":
    main()