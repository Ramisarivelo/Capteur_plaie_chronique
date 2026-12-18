"""Jeux minimaux de test du contrat. Aucun score publié ne repose sur ces exemples."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from plaies.artifact import MODEL, load, predict, save
from plaies.data import DATE, FEATURES, ID, LABELS, RAW, TARGET, clean_features, prepare, read_table
from plaies.model import build_pipeline, guard_split, split


@pytest.fixture
def table():
    # Les quatre classes de chaque groupe permettent de vérifier les partitions.
    return pd.DataFrame(
        [
            {
                ID: str(i),
                DATE: "2025-03-04",
                TARGET: label,
                "age": 40 + i,
                "surface_cm2": j + 1,
                "sexe": " H ",
                "exsudat": "modere",
                "phototype_peau": "iii",
                "temperature_c": 31 + j,
                "humidite_pct": 60,
                "score_douleur": 4,
                "jours_evolution": 20,
                "type_plaie": "catégorie test",
                "localisation": "zone test",
            }
            for i in range(15)
            for j, label in enumerate(LABELS)
        ]
    )


def test_features_only(table):
    assert len(FEATURES) == 11
    assert not {TARGET, ID, DATE}.intersection(FEATURES)
    assert list(clean_features(table).columns) == FEATURES


def test_dates_dedup_and_categories(table):
    table.loc[1, DATE] = "04/03/2025"
    table.loc[2, DATE] = "04-03-2025"
    cleaned, audit = prepare(pd.concat([table, table.iloc[:1]], ignore_index=True))
    assert cleaned[DATE].eq(pd.Timestamp("2025-03-04")).all()
    assert audit["duplicates"] == 1
    assert cleaned["sexe"].eq("m").all() and cleaned["exsudat"].eq("modéré").all()
    assert cleaned["phototype_peau"].eq("III").all()
    pd.testing.assert_frame_equal(clean_features(cleaned), cleaned[FEATURES])


@pytest.mark.parametrize(
    "column,bad", [(DATE, "31/02/2025"), (TARGET, "inconnu"), (TARGET, None), (ID, "  ")]
)
def test_reject_bad_metadata(table, column, bad):
    table.loc[0, column] = bad
    with pytest.raises(ValueError):
        prepare(table)


def test_missing_schema(table):
    with pytest.raises(ValueError, match="age"):
        clean_features(table.drop(columns=["age"]))


def test_empty_measure(table):
    empty = pd.DataFrame([[np.nan] * len(FEATURES)], columns=FEATURES)
    with pytest.raises(ValueError, match="inexploitable"):
        clean_features(empty)


def test_bounds(table):
    invalid = {
        "age": -1,
        "score_douleur": 11,
        "temperature_c": 80,
        "humidite_pct": 101,
        "surface_cm2": -1,
        "jours_evolution": -1,
        "phototype_peau": "XI",
        "exsudat": "?",
    }
    for k, v in invalid.items():
        table.loc[0, k] = v
    cleaned, _ = prepare(table)
    assert cleaned.loc[0, list(invalid)].isna().all()


def test_groups(table):
    dev, test, folds = split(table)
    assert len(folds) == 5
    assert set(dev[ID]).isdisjoint(test[ID])
    assert len(dev) + len(test) == len(table)
    assert sorted(j for _, b in folds for j in b) == list(range(len(dev)))
    for a, b in folds:
        assert set(dev.iloc[a][ID]).isdisjoint(dev.iloc[b][ID])
    with pytest.raises(ValueError, match="Groupes"):
        guard_split(table, [0, 1, 2, 3], [1, 2, 3, 4])


def test_imputation_fitted_on_training_only(table):
    dev, test, _ = split(table)
    model = build_pipeline(LogisticRegression()).fit(dev[FEATURES], dev[TARGET])
    test["age"] = 99
    test["localisation"] = "nouvelle zone"
    test["exsudat"] = np.nan
    assert len(model.predict(test[FEATURES])) == len(test)
    imputer = model["features"].named_transformers_["numeric"][0]
    assert imputer.statistics_[0] == dev.age.median()


def test_roundtrip_and_tamper(tmp_path, table):
    path = tmp_path / "pipeline.joblib"
    model = build_pipeline(LogisticRegression()).fit(table[FEATURES], table[TARGET])
    save(model, {"selected": "test", "split": {"train_rows": len(table)}}, table, path)
    assert np.array_equal(model.predict(table[FEATURES]), predict(table[FEATURES[::-1]], path))
    with pytest.raises(ValueError, match="Retirez"):
        predict(table, path)
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Empreinte"):
        load(path)


def test_public_metrics():
    report = json.loads(Path("results/metrics/evaluation.json").read_text(encoding="utf8"))
    counts = np.array(report["confusion"])
    assert counts.sum() == report["split"]["test_rows"]
    assert counts.trace() / counts.sum() == pytest.approx(report["holdout"]["accuracy"])
    assert report["split"]["shared_groups"] == 0
    assert all(part["shared_groups"] == 0 for part in report["split"]["folds"])
    assert all(len(row["folds"]) == 5 for row in report["cv"])


def test_duplicate_header(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text("age,age\n40,40\n")
    with pytest.raises(ValueError, match="en double"):
        read_table(path)


@pytest.mark.skipif(not RAW.exists(), reason="Source de formation locale nécessaire")
def test_training_data():
    _, audit = prepare(read_table(RAW))
    report = json.loads(Path("results/metrics/evaluation.json").read_text(encoding="utf8"))
    assert audit == report["audit"]


@pytest.mark.skipif(
    not (RAW.exists() and MODEL.exists()), reason="Source et modèle locaux nécessaires"
)
def test_saved_model_on_holdout():
    from plaies.model import scores

    df, _ = prepare(read_table(RAW))
    _, test, _ = split(df)
    actual = predict(test[FEATURES])
    report = json.loads(Path("results/metrics/evaluation.json").read_text(encoding="utf8"))
    assert scores(test[TARGET], actual) == pytest.approx(report["holdout"])
