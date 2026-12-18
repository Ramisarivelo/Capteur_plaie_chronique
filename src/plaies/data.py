"""Schéma, nettoyage déterministe et audit. Aucune imputation statistique ici."""

import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ID = "patient_id"
DATE = "date_mesure"
TARGET = "statut_cicatrisation"
LABELS = ["aggravation", "amélioration", "en cours", "stagnante"]
# Conventions du projet pour le contrôle des saisies, sans valeur de seuil clinique.
BOUNDS = {
    "age": (0, 110),
    "surface_cm2": (0, np.inf),
    "temperature_c": (20, 42),
    "humidite_pct": (0, 100),
    "score_douleur": (0, 10),
    "jours_evolution": (0, 730),
}
NOMINAL = ["sexe", "type_plaie", "localisation"]
ORDINAL = {
    "phototype_peau": ["I", "II", "III", "IV", "V", "VI"],
    "exsudat": ["faible", "modéré", "important"],
}
FEATURES = [*BOUNDS, *ORDINAL, *NOMINAL]
REQUIRED = [ID, DATE, *FEATURES, TARGET]
RAW = Path("data/raw/capteurs_plaies_chroniques.csv")


def require(frame, fields):
    missing = sorted(set(fields) - set(frame.columns))
    if missing:
        raise ValueError("Colonnes absentes : " + ", ".join(missing))
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Table vide ou noms de colonnes en double.")


def read_table(path):
    import csv

    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        header = next(csv.reader(file), [])
        if not header or len(set(header)) != len(header):
            raise ValueError("En-tête vide ou en double.")
    return pd.read_csv(path, encoding="utf-8-sig", dtype={ID: str})


def text(value):
    if pd.isna(value):
        return np.nan
    cleaned = unicodedata.normalize("NFC", str(value)).strip().lower()
    return cleaned if cleaned else np.nan


def clean_features(frame):
    """Transformations des mêmes 11 champs à l'entraînement et à l'inférence."""
    require(frame, FEATURES)
    clean = frame[FEATURES].copy()
    for col, (lo, hi) in BOUNDS.items():
        values = pd.to_numeric(clean[col], errors="coerce").astype(float)
        clean[col] = values.where(values.between(lo, hi) & np.isfinite(values))
    for col in [*NOMINAL, *ORDINAL]:
        clean[col] = clean[col].map(text).astype(object)
    clean["sexe"] = clean["sexe"].map({"h": "m", "m": "m", "f": "f"})
    clean["exsudat"] = clean["exsudat"].map(lambda value: "modéré" if value == "modere" else value)
    clean["phototype_peau"] = clean["phototype_peau"].map(
        lambda v: v.upper() if isinstance(v, str) else np.nan
    )
    for col, known in ORDINAL.items():
        clean[col] = clean[col].where(clean[col].isin(known))
    if clean.isna().all(axis=1).any():
        raise ValueError("Au moins une mesure est entièrement inexploitable.")
    return clean


def prepare(raw):
    """Dédupliquer les saisies et garder les valeurs absentes jusqu'à la validation."""
    require(raw, REQUIRED)
    frame = clean_features(raw)
    frame[ID] = raw[ID].astype("string").str.strip()
    if frame[ID].fillna("").eq("").any():
        raise ValueError("Identifiant de groupe manquant.")
    # Traitement explicite de l'ISO pour ne jamais inverser mois et jour.
    dates = raw[DATE].astype("string").str.strip()
    parsed = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce")
    for fmt in ("%d/%m/%Y", "%d-%m-%Y"):
        parsed = parsed.fillna(pd.to_datetime(dates, format=fmt, errors="coerce"))
    if parsed.isna().any():
        raise ValueError("Date absente ou non reconnue.")
    frame[DATE] = parsed
    frame[TARGET] = raw[TARGET].map(text)
    if not frame[TARGET].isin(LABELS).all():
        raise ValueError("Statut manquant ou inconnu, vérifiez les données.")
    # Un doublon doit correspondre à une ligne source complète et identique.
    frame = frame.loc[~raw.duplicated(REQUIRED), REQUIRED].reset_index(drop=True)
    summary = {
        "raw_rows": len(raw),
        "duplicates": len(raw) - len(frame),
        "rows": len(frame),
        "groups": int(frame[ID].nunique()),
        "classes": {label: int(frame[TARGET].eq(label).sum()) for label in LABELS},
        "missing_after_checks": frame[FEATURES].isna().sum().to_dict(),
        "groups_with_multiple_values": {
            k: int(frame.groupby(ID)[k].nunique().gt(1).sum())
            for k in ["age", "sexe", "phototype_peau", "type_plaie", "localisation"]
        },
        "repeated_group_day_rows": int(frame.duplicated([ID, DATE], keep=False).sum()),
    }
    return frame, summary
