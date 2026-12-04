"""Three slide visuals showing how each model reaches a guess (one real cannabis respondent)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import plot_tree

from drugml.ml.ingest import REPO_ROOT, load_raw
from drugml.ml.preprocess import prepare
from drugml.ml.train import (
    PERSONALITY, RANDOM_STATE, make_bins,
    naive_bayes_predict, naive_bayes_train, train_models,
)

SUBSTANCE = "cannabis"
NB_TRAITS = ["ss", "cscore", "oscore", "escore"]  # characteristics shown for Naive Bayes
KNN_TRAITS = ["oscore", "cscore", "impulsive", "ss"]  # columns shown in the KNN table
NAMES = {
    "age": "Age", "gender": "Gender", "education": "Education", "country": "Country",
    "nscore": "Neuroticism", "escore": "Extraversion", "oscore": "Openness",
    "ascore": "Agreeableness", "cscore": "Conscientiousness",
    "impulsive": "Impulsiveness", "ss": "Sensation seeking",
}
LEVELS = ["Very low", "Low", "Average", "High", "Very high"]
PINK, INDIGO, ORANGE = "#F5B9C9", "#1A0F9E", "#F0A04B"
plt.rcParams.update({"text.color": INDIGO, "axes.labelcolor": INDIGO,
                     "xtick.color": INDIGO, "ytick.color": INDIGO,
                     "axes.edgecolor": INDIGO, "font.size": 13})
OUT = REPO_ROOT / "artifacts" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor=PINK, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / name)


X, Y, _ = prepare(load_raw())
X_bins = make_bins(X)
n_values = [int(X_bins[c].max()) + 1 for c in X_bins.columns]
names = list(X.columns)
y = np.array(Y[SUBSTANCE])
X_tr, X_te, b_tr, b_te, y_tr, y_te = train_test_split(
    X, X_bins, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
_, trees = train_models(X_tr, X_te, b_tr, b_te, y_tr, n_values)
tree = trees["tree, entropy, depth 3, 6 leaves"]
P, tables = naive_bayes_train(np.array(b_tr), y_tr, n_values)
scaler = StandardScaler().fit(X_tr)
knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean").fit(scaler.transform(X_tr), y_tr)

nb_pred = naive_bayes_predict(np.array(b_te), P, tables)
ok = np.where((nb_pred == y_te) & (knn.predict(scaler.transform(X_te)) == y_te)
              & (tree.predict(X_te) == y_te) & (y_te == 1))[0]
i = int(ok[0])  # same person as walkthrough.py
row, brow = X_te.iloc[[i]], np.array(b_te.iloc[[i]])[0]

# ---------- 1. Naive Bayes: how common is this person's value among users vs non-users ----------
fig, axes = plt.subplots(1, len(NB_TRAITS), figsize=(13, 4.2), facecolor=PINK, sharey=True)
score = P.copy()
for j in range(len(names)):
    score = score * tables[j][:, brow[j]]
for ax, t in zip(axes, NB_TRAITS):
    j = names.index(t)
    p = tables[j][:, brow[j]]
    ax.set_facecolor(PINK)
    ax.bar(["Non-users", "Users"], p, color=[ORANGE, INDIGO], width=0.6)
    for k, v in enumerate(p):
        ax.text(k, v + 0.01, f"{v:.0%}", ha="center", fontsize=13)
    ax.set_title(f"{NAMES[t]}:\n{LEVELS[brow[j]].lower()}", fontsize=13)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Share of group with\nthis person's value")
fig.suptitle(f"Combining all 11 characteristics: {score[1] / score.sum():.0%} of the evidence points to User",
             fontsize=14, y=1.02)
save(fig, "how_naive_bayes.png")

# ---------- 2. KNN: the 5 most similar people, and their vote ----------
dist, idx = knn.kneighbors(scaler.transform(row))
cols = [NAMES[t] for t in KNN_TRAITS] + ["Cannabis user?"]
cells = [[f"{row[t].iloc[0]:.2f}" for t in KNN_TRAITS] + ["?"]]
colors = [[PINK] * len(cols)]
for r, nb in enumerate(idx[0]):
    cells.append([f"{X_tr.iloc[nb][t]:.2f}" for t in KNN_TRAITS] + ["Yes" if y_tr[nb] else "No"])
    colors.append([PINK] * len(KNN_TRAITS) + ["#c9c4f5" if y_tr[nb] else "#f9dcb4"])
rows = ["This person"] + [f"Neighbor {r + 1}" for r in range(5)]
fig, ax = plt.subplots(figsize=(9, 4), facecolor=PINK)
ax.axis("off")
tbl = ax.table(cellText=cells, rowLabels=rows, colLabels=cols, cellColours=colors,
               colColours=[PINK] * len(cols), loc="center", cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(13)
tbl.scale(1, 1.8)
votes = int(y_tr[idx[0]].sum())
ax.set_title(f"Vote of the 5 closest people: {votes} Yes, {5 - votes} No  ->  predicts "
             f"{'User' if votes >= 3 else 'Non-user'}", fontsize=14)
save(fig, "how_knn.png")

# ---------- 3. Decision tree with this person's path highlighted ----------
fig, ax = plt.subplots(figsize=(16, 8), facecolor=PINK)
artists = plot_tree(tree, feature_names=[NAMES[f] for f in names],
                    class_names=["Non-user", "User"], filled=True, rounded=True,
                    impurity=False, proportion=True, precision=2, fontsize=12, ax=ax)
path = set(tree.decision_path(row).indices)
for node_id, art in enumerate(artists):
    if node_id in path:
        art.get_bbox_patch().set_edgecolor("red")
        art.get_bbox_patch().set_linewidth(4)
ax.set_title("Red outline = this person's path of yes/no questions", fontsize=15)
save(fig, "how_tree.png")
