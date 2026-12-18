"""Comparaison sur groupes disjoints. La réserve reste hors de la sélection."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .data import BOUNDS, FEATURES, ID, LABELS, NOMINAL, ORDINAL, TARGET, clean_features

SEED = 42
REFERENCE = "Classe majoritaire"


def build_pipeline(estimator):
    numeric = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    )
    ordinal = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OrdinalEncoder(
            categories=list(ORDINAL.values()), handle_unknown="use_encoded_value", unknown_value=-1
        ),
        StandardScaler(),
    )
    nominal = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    transformer = ColumnTransformer(
        [
            ("numeric", numeric, list(BOUNDS)),
            ("ordinal", ordinal, list(ORDINAL)),
            ("nominal", nominal, NOMINAL),
        ]
    )
    return Pipeline(
        [
            ("schema", FunctionTransformer(clean_features, validate=False)),
            ("features", transformer),
            ("classifier", estimator),
        ]
    )


def candidates():
    # Les hyperparamètres sont fixes et communs à tous les plis pour chaque candidat.
    return {
        REFERENCE: DummyClassifier(strategy="most_frequent"),
        "Régression logistique": LogisticRegression(max_iter=1000, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "SVM RBF": SVC(kernel="rbf"),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }


def guard_split(frame, train, valid):
    if set(frame.iloc[train][ID]) & set(frame.iloc[valid][ID]):
        raise ValueError("Groupes communs entre apprentissage et évaluation.")
    if any(set(frame.iloc[idx][TARGET]) != set(LABELS) for idx in [train, valid]):
        raise ValueError("Les quatre classes sont nécessaires dans chaque partition.")


def split(frame):
    """Réserver un cinquième des identifiants puis former les cinq plis internes."""
    holdout = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train, valid = next(holdout.split(frame, groups=frame[ID]))
    guard_split(frame, train, valid)
    dev, test = [frame.iloc[idx].reset_index(drop=True) for idx in (train, valid)]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(splitter.split(dev, dev[TARGET], dev[ID]))
    for a, b in folds:
        guard_split(dev, a, b)
    return dev, test, folds


def scores(y, predicted):
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "f1_macro": float(f1_score(y, predicted, average="macro", labels=LABELS, zero_division=0)),
    }


def compare(dev, folds):
    rows = []
    for name, estimator in candidates().items():
        results = []
        for train_idx, val_idx in folds:
            a, b = dev.iloc[train_idx], dev.iloc[val_idx]
            pipeline = build_pipeline(estimator)
            pipeline.fit(a[FEATURES], a[TARGET])
            results.append(scores(b[TARGET], pipeline.predict(b[FEATURES])))
        f1 = [row["f1_macro"] for row in results]
        rows.append(
            {
                "name": name,
                "folds": results,
                "mean_f1_macro": float(np.mean(f1)),
                "std_f1_macro": float(np.std(f1)),
                "mean_accuracy": float(np.mean([row["accuracy"] for row in results])),
            }
        )
    return sorted(rows, key=lambda r: -r["mean_f1_macro"])


def evaluate(frame, audit):
    dev, test, folds = split(frame)
    with threadpool_limits(limits=1):
        cv = compare(dev, folds)
        selected = next(row["name"] for row in cv if row["name"] != REFERENCE)
        fitted = build_pipeline(candidates()[selected]).fit(dev[FEATURES], dev[TARGET])
        predictions = fitted.predict(test[FEATURES])
        baseline = build_pipeline(candidates()[REFERENCE]).fit(dev[FEATURES], dev[TARGET])
        reference = baseline.predict(test[FEATURES])
    truth = test[TARGET]
    p, r, f, n = precision_recall_fscore_support(truth, predictions, labels=LABELS, zero_division=0)
    report = {
        "audit": audit,
        "seed": SEED,
        "labels": LABELS,
        "split": {
            "train_rows": len(dev),
            "train_groups": int(dev[ID].nunique()),
            "test_rows": len(test),
            "test_groups": int(test[ID].nunique()),
            "shared_groups": len(set(dev[ID]) & set(test[ID])),
            "folds": [
                {
                    "fit_groups": int(dev.iloc[a][ID].nunique()),
                    "validation_groups": int(dev.iloc[b][ID].nunique()),
                    "shared_groups": len(set(dev.iloc[a][ID]) & set(dev.iloc[b][ID])),
                }
                for a, b in folds
            ],
        },
        "cv": cv,
        "selected": selected,
        "holdout": scores(truth, predictions),
        "baseline": {"name": REFERENCE, "label": str(reference[0]), **scores(truth, reference)},
        "confusion": confusion_matrix(truth, predictions, labels=LABELS).tolist(),
        "per_class": {
            label: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(n[i]),
            }
            for i, label in enumerate(LABELS)
        },
    }
    results = pd.DataFrame({"statut_observe": truth, "statut_estime": predictions})
    return fitted, report, results
