"""Show the baseline calculation and model error rates for one substance."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drugml.ml.ingest import REPO_ROOT, load_raw
from drugml.ml.preprocess import prepare

SUBSTANCE = "cannabis"
SHOW = {  # models drawn in the chart
    "naive bayes": "Naive Bayes",
    "knn, k=5, euclidean": "KNN (k=5)",
    "tree, entropy, depth 3, 6 leaves": "Decision tree (depth 3)",
}
PINK, INDIGO, ORANGE = "#F5B9C9", "#1A0F9E", "#F0A04B"

_, Y, _ = prepare(load_raw())
y = np.array(Y[SUBSTANCE])
n, users = len(y), int(y.sum())
non_users = n - users
bigger = "user" if users >= non_users else "non-user"
wrong = min(users, non_users)
baseline = wrong / n

print(f"\n=== {SUBSTANCE.upper()}: the baseline ===")
print(f"Respondents:  {n:,}")
print(f"Users:        {users:,}   Non-users: {non_users:,}")
print(f"Always guess '{bigger}' -> wrong for the {wrong:,} people in the other group")
print(f"Baseline error = {wrong:,} / {n:,} = {baseline:.1%}")

with open(REPO_ROOT / "artifacts" / "metrics.json") as f:
    res = json.load(f)[SUBSTANCE]
print(f"(matches metrics.json: {res['cv_baseline_error']:.1%})")

print(f"\n=== {SUBSTANCE.upper()}: 5-fold cross-validation error vs. baseline ===")
print(f"{'Model':36}{'Error':>8}{'vs baseline':>14}")
for m in sorted(res["models"], key=lambda m: m["cv_error"]):
    diff = (res["cv_baseline_error"] - m["cv_error"]) * 100
    print(f"{m['model']:36}{m['cv_error']:>8.1%}{diff:>+11.1f} pts")

# ---- one simple chart ----
errs = {m["model"]: m["cv_error"] for m in res["models"]}
labels = [SHOW[k] for k in SHOW]
vals = [errs[k] for k in SHOW]
fig, ax = plt.subplots(figsize=(9, 5), facecolor=PINK)
ax.set_facecolor(PINK)
bars = ax.bar(labels + ["Baseline"],
              vals + [res["cv_baseline_error"]],
              color=[INDIGO] * 3 + [ORANGE], width=0.6)
for b in bars:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
            f"{b.get_height():.1%}", ha="center", color=INDIGO, fontsize=15)
ax.set_ylabel("Error rate (lower is better)", color=INDIGO)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax.set_ylim(0, max(vals + [res["cv_baseline_error"]]) * 1.2)
ax.tick_params(colors=INDIGO, labelsize=12)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(INDIGO)
out = REPO_ROOT / "artifacts" / "figures"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "error_vs_baseline.png", dpi=200, facecolor=PINK, bbox_inches="tight")
print("\nsaved", out / "error_vs_baseline.png")
