"""API del modelo de incendios forestales.

Recibe los datos de un día (las diez variables del dataset Algerian Forest
Fires, UCI 547) y devuelve si el modelo lo clasifica como día con incendio,
con la probabilidad.

Endpoints:
    GET  /        página para probar el modelo desde el navegador
    GET  /health  estado del servicio y del modelo
    POST /predict predicción + probabilidad
    GET  /docs    documentación automática (Swagger UI)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

def _base_dir() -> Path:
    """Raíz del proyecto, también cuando la app corre empaquetada (Vercel)."""
    for candidate in (Path(__file__).resolve().parents[1], Path.cwd()):
        if (candidate / "model" / "incendios_rf.joblib").exists():
            return candidate
    return Path(__file__).resolve().parents[1]


BASE_DIR = _base_dir()
MODEL_PATH = BASE_DIR / "model" / "incendios_rf.joblib"
METADATA_PATH = BASE_DIR / "model" / "metadata.json"
STATIC_DIR = BASE_DIR / "static"

FEATURES = ["Temperature", "RH", "Ws", "Rain", "FFMC", "DMC", "DC", "ISI", "BUI", "FWI"]
THRESHOLD = 0.5

AVISO = (
    "Demostración educativa: las tres variables de mayor peso (FFMC, ISI y FWI) "
    "son índices de peligro ya calculados, no clima crudo, y el modelo se entrenó "
    "con 244 días de dos regiones de Argelia. No es un sistema operativo de alerta."
)


class DayData(BaseModel):
    """Un día de observaciones. Los rangos son los del dataset de entrenamiento, con margen."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "Temperature": 33,
                "RH": 45,
                "Ws": 16,
                "Rain": 0,
                "FFMC": 88.4,
                "DMC": 40.1,
                "DC": 180.2,
                "ISI": 8.5,
                "BUI": 42.3,
                "FWI": 16.4,
            }
        },
    )

    Temperature: float = Field(..., ge=-10, le=60, description="Temperatura del aire a las 12 h (°C)")
    RH: float = Field(..., ge=0, le=100, description="Humedad relativa (%)")
    Ws: float = Field(..., ge=0, le=60, description="Velocidad del viento (km/h)")
    Rain: float = Field(..., ge=0, le=100, description="Lluvia del día (mm)")
    FFMC: float = Field(..., ge=0, le=101, description="Fine Fuel Moisture Code")
    DMC: float = Field(..., ge=0, le=600, description="Duff Moisture Code")
    DC: float = Field(..., ge=0, le=1000, description="Drought Code")
    ISI: float = Field(..., ge=0, le=60, description="Initial Spread Index")
    BUI: float = Field(..., ge=0, le=500, description="Buildup Index")
    FWI: float = Field(..., ge=0, le=200, description="Fire Weather Index")


class Prediction(BaseModel):
    prediccion: str = Field(..., description="'fuego' o 'sin fuego'")
    clase: int = Field(..., description="1 = fuego, 0 = sin fuego")
    probabilidad_fuego: float = Field(..., description="Probabilidad estimada de día con incendio (0 a 1)")
    umbral: float = Field(..., description="Umbral de decisión usado sobre la probabilidad")
    modelo: str
    aviso: str


def load_model() -> Any:
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"No está el artefacto del modelo en {MODEL_PATH}. "
            "Generalo con: python src/train_model.py"
        )
    return joblib.load(MODEL_PATH)


def load_metadata() -> dict[str, Any]:
    if not METADATA_PATH.exists():
        return {}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


app = FastAPI(
    title="Incendios forestales API",
    description=(
        "Clasificador entrenado con el dataset Algerian Forest Fires (UCI 547). "
        "Devuelve la predicción y la probabilidad de que un día tenga incendio."
    ),
    version="1.0.0",
)

MODEL = load_model()
METADATA = load_metadata()
MODEL_NAME = METADATA.get("modelo", "RandomForestClassifier(n_estimators=500, random_state=42)")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "modelo_cargado": MODEL is not None,
        "modelo": MODEL_NAME,
        "features": FEATURES,
        "registros_entrenamiento": METADATA.get("registros_entrenamiento"),
        "metricas": METADATA.get("metricas", {}).get("holdout"),
    }


@app.post("/predict", response_model=Prediction)
def predict(data: DayData) -> Prediction:
    row = [[getattr(data, feature) for feature in FEATURES]]
    proba = float(MODEL.predict_proba(row)[0][1])
    clase = int(proba >= THRESHOLD)
    return Prediction(
        prediccion="fuego" if clase == 1 else "sin fuego",
        clase=clase,
        probabilidad_fuego=round(proba, 4),
        umbral=THRESHOLD,
        modelo=MODEL_NAME,
        aviso=AVISO,
    )
