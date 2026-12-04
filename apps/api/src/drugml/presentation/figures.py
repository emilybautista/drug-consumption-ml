"""Slide figures from the real cannabis models: tree, Naive Bayes, KNN."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import plot_tree

from drugml.ml.ingest import REPO_ROOT, load_raw
from drugml.ml.preprocess import prepare
from drugml.ml.train import (
    PERSONALITY,
    RANDOM_STATE,
    make_bins,
    naive_bayes_train,
    train_models,
)

SUBSTANCE = "cannabis"

NAMES = {
    "age": "Age (code)", "gender": "Gender (code)", "education": "Education (code)",
    "country": "Country (code)", "nscore": "Neuroticism", "escore": "Extraversion",
    "oscore": "Openness", "ascore": "Agreeableness", "cscore": "Conscientiousness",
    "impulsive": "Impulsiveness", "ss": "Sensation seeking",
}
PINK, INDIGO, ORANGE = "#F5B9C9", "#1A0F9E", "#F0A04B"
plt.rcParams.update(
    {
        "text.color": INDIGO, "axes.labelcolor": INDIGO,
        "xtick.color": INDIGO, "ytick.color": INDIGO,
        "axes.edgecolor": INDIGO, "font.size": 13,
    }
)

OUT = REPO_ROOT / "artifacts" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor=PINK, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / name)


def main() -> None:
    X, Y, _info = prepare(load_raw())
    X_bins = make_bins(X)
    n_values = [int(X_bins[c].max()) + 1 for c in X_bins.columns]
    feature_names = list(X.columns)

    y = np.array(Y[SUBSTANCE])
    X_train, X_test, bins_train, bins_test, y_train, y_test = train_test_split(
        X, X_bins, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    _, trees = train_models(X_train, X_test, bins_train, bins_test, y_train, n_values)

    # ---- 1. Decision tree (real model: entropy, depth 3, 6 leaves) ----
    tree = trees["tree, entropy, depth 3, 6 leaves"]
    fig, ax = plt.subplots(figsize=(16, 8), facecolor=PINK)
    plot_tree(
        tree,
        feature_names=[NAMES[f] for f in feature_names],
        class_names=["Non-user", "User"],
        filled=True, rounded=True, impurity=False,
        proportion=True, precision=2, fontsize=12, ax=ax,
    )
    save(fig, "tree.png")

    # ---- 2. Naive Bayes: real table for the most separating trait ----
    _P, tables = naive_bayes_train(np.array(bins_train), y_train, n_values)
    gap = {
        t: np.abs(tables[feature_names.index(t)][0] - tables[feature_names.index(t)][1]).sum() / 2
        for t in PERSONALITY
    }
    trait = max(gap, key=gap.get)
    Q = tables[feature_names.index(trait)]
    labels = ["Very low", "Low", "Average", "High", "Very high"][: Q.shape[1]]
    xs = np.arange(Q.shape[1])
    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor=PINK)
    ax.set_facecolor(PINK)
    ax.bar(xs - 0.2, Q[0], width=0.4, color=ORANGE, label="Non-users")
    ax.bar(xs + 0.2, Q[1], width=0.4, color=INDIGO, label="Users")
    ax.set_xticks(xs, labels)
    ax.set_xlabel(f"{NAMES[trait]} (binned into 5 groups)")
    ax.set_ylabel("Share of each group")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "naive_bayes.png")
    print("Naive Bayes trait shown:", NAMES[trait])

    # ---- 3. KNN: real model on all 11 scaled traits, shown on a 2D projection ----
    scaler = StandardScaler().fit(X_train)
    Xs_train = scaler.transform(X_train)
    Xs_test = scaler.transform(X_test)
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Xs_train)
    P_train = pca.transform(Xs_train)
    P_test = pca.transform(Xs_test)

    knns = {
        k: KNeighborsClassifier(n_neighbors=k, metric="euclidean").fit(Xs_train, y_train)
        for k in (1, 5)
    }
    pred1, pred5 = knns[1].predict(Xs_test), knns[5].predict(Xs_test)
    disagree = np.where(pred1 != pred5)[0]
    good = [i for i in disagree if pred5[i] == y_test[i]]  # 5-NN right, 1-NN wrong
    i = int((good or list(disagree) or [0])[0])
    q_full, q_2d = Xs_test[[i]], P_test[i]

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), facecolor=PINK)
    for ax, k in zip(axes, (1, 5)):
        ax.set_facecolor(PINK)
        ax.scatter(*P_train[y_train == 0].T, c=ORANGE, s=22, alpha=0.5, label="Non-user")
        ax.scatter(*P_train[y_train == 1].T, c=INDIGO, s=22, alpha=0.5, label="User")
        nbr = knns[k].kneighbors(q_full, return_distance=False)[0]
        for j in nbr:
            ax.plot(*zip(q_2d, P_train[j]), color="black", lw=1, alpha=0.7)
        ax.scatter(*P_train[nbr].T, s=240, facecolors="none", edgecolors="black", linewidths=2)
        ax.scatter(*q_2d, marker="*", s=500, c="white", edgecolors=INDIGO,
                   linewidths=2, zorder=5, label="Test respondent")
        pred = "User" if knns[k].predict(q_full)[0] == 1 else "Non-user"
        actual = "User" if y_test[i] == 1 else "Non-user"
        ax.set_title(f"k = {k}: predicts {pred} (actual: {actual})")
        ax.set_xlabel("Projected trait axis 1")
        ax.set_ylabel("Projected trait axis 2")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].legend(frameon=False, loc="lower right")
    save(fig, "knn.png")
    print("PCA variance shown in 2D:", round(float(pca.explained_variance_ratio_.sum()), 2))


if __name__ == "__main__":
    main()
