"""Sauvegarde locale du pipeline complet et vérification d'intégrité."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np

from .data import FEATURES, LABELS, TARGET, require

MODEL = Path("models/modele_final.joblib")


def versions():
    return {name: version(name) for name in ("pandas", "numpy", "scikit-learn", "scipy", "joblib")}


def load(path=MODEL):
    """Réserver Joblib aux fichiers produits dans un environnement de confiance."""
    path = Path(path)
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if info["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Empreinte du modèle incorrecte.")
    if info["features"] != FEATURES or info["labels"] != LABELS or info["versions"] != versions():
        raise ValueError("Versions ou schéma incompatibles avec le modèle.")
    return joblib.load(path)


def save(model, report, sample, path=MODEL):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    info = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "features": FEATURES,
        "labels": LABELS,
        "versions": versions(),
        "selected": report["selected"],
        "rows_fitted": report["split"]["train_rows"],
        "purpose": "Classification pédagogique du statut courant",
    }
    path.with_suffix(".json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if not np.array_equal(model.predict(sample[FEATURES]), load(path).predict(sample[FEATURES])):
        raise ValueError("Les classes ont changé après rechargement.")


def predict(frame, path=MODEL):
    require(frame, FEATURES)
    if TARGET in frame:
        raise ValueError("Retirez le statut observé du lot à classer.")
    return load(path).predict(frame[FEATURES])
