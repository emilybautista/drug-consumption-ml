"""One mini chart per model: its error rate only (cannabis)."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from drugml.ml.ingest import REPO_ROOT, load_raw
from drugml.ml.preprocess import prepare

SUBSTANCE = "cannabis"
SHOW = [
    ("naive bayes", "Naive Bayes", "mini_naive_bayes.png"),
    ("knn, k=5, euclidean", "KNN (k=5)", "mini_knn.png"),
    ("tree, entropy, depth 3, 6 leaves", "Decision tree", "mini_tree.png"),
]
PINK, INDIGO = "#F5B9C9", "#1A0F9E"

_, Y, _ = prepare(load_raw())
n = len(Y[SUBSTANCE])

with open(REPO_ROOT / "artifacts" / "metrics.json") as f:
    models = {m["model"]: m for m in json.load(f)[SUBSTANCE]["models"]}

out = REPO_ROOT / "artifacts" / "figures"
out.mkdir(parents=True, exist_ok=True)


def draw(ax, key, label):
    err = models[key]["cv_error"]
    wrong = round(err * n)
    bar = ax.bar([label], [err], color=INDIGO, width=0.4)[0]
    ax.text(bar.get_x() + bar.get_width() / 2, err + 0.01,
            f"{err:.1%}\n{wrong:,} / {n:,}", ha="center", color=INDIGO, fontsize=13)
    ax.set_facecolor(PINK)
    ax.set_ylim(0, 0.40)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("Error rate (lower is better)", color=INDIGO)
    ax.tick_params(colors=INDIGO, labelsize=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INDIGO)


for key, label, fname in SHOW:
    fig, ax = plt.subplots(figsize=(3.5, 4.5), facecolor=PINK)
    draw(ax, key, label)
    fig.savefig(out / fname, dpi=200, facecolor=PINK, bbox_inches="tight")
    plt.close(fig)
    print("saved", out / fname)

fig, axes = plt.subplots(1, 3, figsize=(11, 4.5), facecolor=PINK, sharey=True)
for ax, (key, label, _) in zip(axes, SHOW):
    draw(ax, key, label)
fig.savefig(out / "mini_all.png", dpi=200, facecolor=PINK, bbox_inches="tight")
print("saved", out / "mini_all.png")
