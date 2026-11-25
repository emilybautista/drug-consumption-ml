"""Train classification models for each selected substance and save trained models to artifacts/."""

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from drugml.ml.ingest import load_raw
from drugml.ml.preprocess import prepare

RANDOM_STATE = 42  # fixed so every run gives the same split
SUBSTANCE = "cannabis"


def main() -> None:
    X, Y, _info = prepare(load_raw())
    print("Substances:", list(Y.columns))

    y = Y[SUBSTANCE]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE
    )

    tree = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=RANDOM_STATE)
    tree.fit(X_train, y_train)

    train_error = 1 - tree.score(X_train, y_train)
    test_error = 1 - tree.score(X_test, y_test)
    baseline = 1 - max(y_train.mean(), 1 - y_train.mean())  # always guess the most common class
    print(
        f"{SUBSTANCE}: train error {train_error:.3f}, "
        f"test error {test_error:.3f}, baseline {baseline:.3f}"
    )


if __name__ == "__main__":
    main()