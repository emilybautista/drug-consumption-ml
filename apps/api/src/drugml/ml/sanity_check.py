import json

import pandas as pd

from drugml.ml.ingest import REPO_ROOT

# Fehrman et al. (2017), Table 18: decade-based (= CL2+), LOOCV, (sensitivity, specificity)
PAPER = {
    "alcohol": (75.34, 63.24), "amphet": (81.30, 71.48), "amyl": (73.51, 87.86),
    "benzos": (70.87, 71.51), "cannabis": (79.29, 80.00), "choc": (72.43, 71.43),
    "coke": (68.27, 83.06), "caff": (70.51, 72.97), "crack": (80.63, 78.57),
    "ecstasy": (76.17, 77.16), "heroin": (82.55, 72.98), "ketamine": (72.29, 80.98),
    "legalh": (79.53, 82.37), "lsd": (85.46, 77.56), "meth": (79.14, 72.48),
    "mushrooms": (65.56, 94.79), "nicotine": (71.28, 79.07), "vsa": (83.48, 77.64),
}


def main():
    with open(REPO_ROOT / "artifacts" / "metrics.json") as file:
        metrics = json.load(file)

    rows = []

    for substance, paper_values in PAPER.items():
        paper_sensitivity, paper_specificity = paper_values

        best_model = max(
            metrics[substance]["models"],
            key=lambda model: min(
                model["cv_sensitivity"],
                model["cv_specificity"],
            ),
        )

        our_sensitivity = best_model["cv_sensitivity"] * 100
        our_specificity = best_model["cv_specificity"] * 100

        our_minimum = min(our_sensitivity, our_specificity)
        paper_minimum = min(paper_sensitivity, paper_specificity)

        rows.append({
            "substance": substance,
            "model": best_model["model"],
            "our_sensitivity": our_sensitivity,
            "our_specificity": our_specificity,
            "paper_sensitivity": paper_sensitivity,
            "paper_specificity": paper_specificity,
            "our_minimum": our_minimum,
            "paper_minimum": paper_minimum,
            "minimum_difference": our_minimum - paper_minimum,
        })

    comparison = pd.DataFrame(rows).set_index("substance")

    print(comparison.round(2).to_string())


if __name__ == "__main__":
    main()