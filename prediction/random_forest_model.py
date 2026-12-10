
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier

from prediction.stock_features import FEATURE_COLUMNS


def train_random_forest(
    prepared,
    n_trees=100,
    max_depth=10
):
    train = prepared["train"]

    X_train = train[FEATURE_COLUMNS]
    y_train = train["Target"].astype(int)

    model = RandomForestClassifier(
        n_estimators=n_trees,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model


def train_baseline(prepared):

    train = prepared["train"]

    X_train = train[FEATURE_COLUMNS]
    y_train = train["Target"].astype(int)

    baseline = DummyClassifier(
        strategy="most_frequent"
    )

    baseline.fit(X_train, y_train)

    return baseline
