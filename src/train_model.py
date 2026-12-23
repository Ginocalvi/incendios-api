"""Entrena y guarda el modelo que usa la API.

Es el mismo modelo del repo incendios-forestales-ml: mismo dataset (Algerian
Forest Fires, UCI 547), misma limpieza, misma semilla (42) y el mismo random
forest de 500 árboles. Dos diferencias, a propósito:

  * el artefacto que se sirve se ajusta sobre las 244 filas (un modelo en
    producción usa todos los datos disponibles), y
  * acá se guarda como joblib en model/, junto con las métricas en
    model/metadata.json.

Las métricas que se reportan salen del holdout 80/20 estratificado con semilla
42, que es la misma partición del repo original, así los números son
comparables.

Uso:  python src/train_model.py
"""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = BASE_DIR / "data" / "raw" / "Algerian_forest_fires_dataset_UPDATE.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "incendios_rf.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"
URL = "https://archive.ics.uci.edu/static/public/547/algerian+forest+fires+dataset.zip"
ZIP_MEMBER = "Algerian_forest_fires_dataset_UPDATE.csv"

COLUMNS = [
    "region", "day", "month", "year", "temperature", "rh", "ws", "rain",
    "ffmc", "dmc", "dc", "isi", "bui", "fwi", "classes",
]
NUMERIC = ["temperature", "rh", "ws", "rain", "ffmc", "dmc", "dc", "isi", "bui", "fwi"]
FEATURES = NUMERIC  # day/month/year quedan afuera: son identificadores de fecha
TARGET = "fire"
API_FEATURES = ["Temperature", "RH", "Ws", "Rain", "FFMC", "DMC", "DC", "ISI", "BUI", "FWI"]


def download_raw(dest: Path = RAW_PATH) -> None:
    """Baja el zip de UCI y extrae el CSV si todavía no está en data/raw/."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as response:
        blob = response.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        dest.write_bytes(zf.read(ZIP_MEMBER))


def clean(raw_text: str) -> pd.DataFrame:
    """Convierte el CSV crudo en una tabla usable (misma limpieza que el repo original)."""
    rows = []
    region = None
    for number, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        lowered = stripped.lower()
        if lowered.startswith("bejaia"):
            region = "Bejaia"
            continue
        if lowered.startswith("sidi"):
            region = "Sidi-Bel Abbes"
            continue
        if lowered.startswith("day,"):
            continue  # encabezado (aparece dos veces)
        fixed = stripped.replace("14.6 9", "14.6,9")
        parts = [part.strip() for part in fixed.split(",")]
        if len(parts) != len(COLUMNS) - 1:
            raise ValueError(f"Línea {number} con {len(parts)} campos: {stripped!r}")
        rows.append([region, *parts])

    df = pd.DataFrame(rows, columns=COLUMNS)
    df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric)
    df["classes"] = df["classes"].str.strip().str.lower()
    df[TARGET] = df["classes"].map({"fire": 1, "not fire": 0})
    if df[TARGET].isna().any():
        raise ValueError(f"Clases inesperadas: {df['classes'].unique()}")
    return df


def check(df: pd.DataFrame) -> None:
    assert len(df) == 244, f"filas: {len(df)}"
    counts = df[TARGET].value_counts()
    assert counts.get(1) == 138 and counts.get(0) == 106, counts.to_dict()
    assert not df.isna().any().any(), "quedaron nulos"
    assert set(df["region"]) == {"Bejaia", "Sidi-Bel Abbes"}


def main() -> None:
    download_raw()
    df = clean(RAW_PATH.read_text(encoding="utf-8"))
    check(df)

    x = df[FEATURES]
    y = df[TARGET]

    # Métricas sobre el mismo holdout del repo original
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    eval_model = RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE)
    eval_model.fit(x_train, y_train)
    y_pred = eval_model.predict(x_test)
    y_proba = eval_model.predict_proba(x_test)[:, 1]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_validate(
        RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE),
        x_train,
        y_train,
        cv=cv,
        scoring={"accuracy": "accuracy", "f1_fuego": "f1", "recall_fuego": "recall", "roc_auc": "roc_auc"},
        n_jobs=1,
    )
    cm = confusion_matrix(y_test, y_pred).tolist()

    metrics = {
        "holdout": {
            "filas_test": int(len(y_test)),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "f1_fuego": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
            "recall_fuego": round(float(recall_score(y_test, y_pred, pos_label=1)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "matriz_confusion": cm,
            "matriz_confusion_orden": ["no fuego", "fuego"],
            "falsos_negativos": int(cm[1][0]),
        },
        "validacion_cruzada_5_folds": {
            key: {
                "media": round(float(cv_scores["test_" + key].mean()), 4),
                "desvio": round(float(cv_scores["test_" + key].std()), 4),
            }
            for key in ["accuracy", "f1_fuego", "recall_fuego", "roc_auc"]
        },
    }

    # Artefacto que sirve la API: ajustado sobre las 244 filas.
    # Se ajusta con un array de numpy (sin nombres de columna) para que la API
    # pueda predecir con una lista en el orden de FEATURES, sin pandas en runtime.
    model = RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE)
    model.fit(x.to_numpy(), y.to_numpy())

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)

    importances = sorted(
        (
            {"variable": api_name, "importancia": round(float(value), 4)}
            for api_name, value in zip(API_FEATURES, model.feature_importances_)
        ),
        key=lambda row: row["importancia"],
        reverse=True,
    )

    metadata = {
        "modelo": "RandomForestClassifier(n_estimators=500, random_state=42)",
        "dataset": "Algerian Forest Fires (UCI 547)",
        "registros_entrenamiento": int(len(df)),
        "semilla": RANDOM_STATE,
        "features": API_FEATURES,
        "features_internas": FEATURES,
        "umbral": 0.5,
        "scikit_learn": "1.7.2",
        "metricas": metrics,
        "importancia_variables": importances,
        "aviso": (
            "Las tres variables de mayor peso (FFMC, ISI y FWI) son índices de peligro "
            "ya calculados, no clima crudo: el modelo lee un resumen previo. Es una "
            "demostración educativa, no un sistema operativo de alerta."
        ),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Modelo guardado en {MODEL_PATH.relative_to(BASE_DIR)}")
    print(f"Metadatos en {METADATA_PATH.relative_to(BASE_DIR)}")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("Importancia:", json.dumps(importances[:5], ensure_ascii=False))


if __name__ == "__main__":
    main()
