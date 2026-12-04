"""Walk one real respondent through Naive Bayes, KNN and a decision tree."""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from drugml.ml.ingest import load_raw
from drugml.ml.preprocess import prepare
from drugml.ml.train import (
    PERSONALITY, RANDOM_STATE, make_bins,
    naive_bayes_predict, naive_bayes_train, train_models,
)

SUBSTANCE = "cannabis"
PERSON = None  # or an int (row number in the test set) to pick someone specific
NAMES = {
    "age": "Age", "gender": "Gender", "education": "Education", "country": "Country",
    "nscore": "Neuroticism", "escore": "Extraversion", "oscore": "Openness",
    "ascore": "Agreeableness", "cscore": "Conscientiousness",
    "impulsive": "Impulsiveness", "ss": "Sensation seeking",
}
LEVELS = ["very low", "low", "average", "high", "very high"]
LABEL = {0: "NON-USER", 1: "USER"}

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
knn_pred = knn.predict(scaler.transform(X_te))
tree_pred = tree.predict(X_te)
if PERSON is None:  # first user that all three models get right
    ok = np.where((nb_pred == y_te) & (knn_pred == y_te) & (tree_pred == y_te) & (y_te == 1))[0]
    PERSON = int(ok[0])
i = PERSON
row, brow = X_te.iloc[[i]], np.array(b_te.iloc[[i]])[0]

print(f"\n{'=' * 64}\nONE REAL RESPONDENT ({SUBSTANCE}), unseen during training")
print("=" * 64)
for n_, v in zip(names, row.iloc[0]):
    print(f"  {NAMES[n_]:18}{v:>8.2f}")
print(f"  Actual answer: {LABEL[y_te[i]]}")

# ---------- Naive Bayes ----------
print(f"\n--- NAIVE BAYES: how common is each value among users vs. non-users? ---")
print(f"{'Characteristic':18}{'Value':>12}{'Non-users':>12}{'Users':>9}")
score = P.copy()
for j, n_ in enumerate(names):
    v = brow[j]
    where = LEVELS[v] if n_ in PERSONALITY else f"group {v}"
    p = tables[j][:, v]
    score = score * p
    print(f"{NAMES[n_]:18}{where:>12}{p[0]:>11.0%}{p[1]:>9.0%}")
share = score[1] / (score[0] + score[1])
print(f"Combine all 11 (multiply): {share:.0%} of the evidence points to USER")
print(f"Guess: {LABEL[int(np.argmax(score))]}")

# ---------- KNN ----------
print(f"\n--- KNN (k=5): the 5 most similar people in the training data ---")
dist, idx = knn.kneighbors(scaler.transform(row))
votes = y_tr[idx[0]]
for r, (d, v) in enumerate(zip(dist[0], votes), 1):
    print(f"  Neighbor {r}: distance {d:.2f}  ->  {LABEL[v]}")
print(f"Vote: {votes.sum()} user, {5 - votes.sum()} non-user")
print(f"Guess: {LABEL[int(knn.predict(scaler.transform(row))[0])]}")

# ---------- Decision tree ----------
print(f"\n--- DECISION TREE (depth 3): yes/no questions about single characteristics ---")
t = tree.tree_
for node in tree.decision_path(row).indices:
    if t.children_left[node] == -1:
        share_u = t.value[node][0][1] / t.value[node][0].sum()
        print(f"  Leaf: {share_u:.0%} of similar training people are users")
        break
    f, thr = t.feature[node], t.threshold[node]
    val = row.iloc[0, f]
    ans = "YES" if val <= thr else "NO"
    print(f"  Is {NAMES[names[f]]} <= {thr:.2f}?  (this person: {val:.2f})  ->  {ans}")
print(f"Guess: {LABEL[int(tree_pred[i])]}")
print()
