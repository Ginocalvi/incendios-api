"""Tests de la API: /health, /predict (caso válido y casos inválidos) y la página."""

from fastapi.testclient import TestClient

from app.main import FEATURES, app

cliente = TestClient(app)

DIA_SECO = {
    "Temperature": 36,
    "RH": 25,
    "Ws": 20,
    "Rain": 0,
    "FFMC": 92.5,
    "DMC": 120.0,
    "DC": 400.0,
    "ISI": 14.0,
    "BUI": 110.0,
    "FWI": 35.0,
}

DIA_HUMEDO = {
    "Temperature": 22,
    "RH": 85,
    "Ws": 8,
    "Rain": 12.0,
    "FFMC": 45.0,
    "DMC": 5.0,
    "DC": 40.0,
    "ISI": 1.0,
    "BUI": 5.0,
    "FWI": 0.5,
}


def test_health() -> None:
    respuesta = cliente.get("/health")
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["status"] == "ok"
    assert cuerpo["modelo_cargado"] is True
    assert cuerpo["features"] == FEATURES


def test_pagina_raiz() -> None:
    respuesta = cliente.get("/")
    assert respuesta.status_code == 200
    assert "text/html" in respuesta.headers["content-type"]
    assert "¿Hay riesgo de incendio?" in respuesta.text


def test_docs_disponibles() -> None:
    assert cliente.get("/docs").status_code == 200
    assert cliente.get("/openapi.json").status_code == 200


def test_predict_caso_valido() -> None:
    respuesta = cliente.post("/predict", json=DIA_SECO)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["clase"] == 1
    assert cuerpo["prediccion"] == "fuego"
    assert 0.0 <= cuerpo["probabilidad_fuego"] <= 1.0
    assert cuerpo["probabilidad_fuego"] > 0.5
    assert cuerpo["umbral"] == 0.5
    assert "FFMC" in cuerpo["aviso"] and "índices de peligro" in cuerpo["aviso"]


def test_predict_dia_humedo() -> None:
    respuesta = cliente.post("/predict", json=DIA_HUMEDO)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["clase"] == 0
    assert cuerpo["prediccion"] == "sin fuego"
    assert cuerpo["probabilidad_fuego"] < 0.5


def test_predict_clase_coincide_con_umbral() -> None:
    for dia in (DIA_SECO, DIA_HUMEDO):
        cuerpo = cliente.post("/predict", json=dia).json()
        esperado = 1 if cuerpo["probabilidad_fuego"] >= cuerpo["umbral"] else 0
        assert cuerpo["clase"] == esperado


def test_predict_acepta_enteros() -> None:
    respuesta = cliente.post("/predict", json={k: int(v) for k, v in DIA_SECO.items()})
    assert respuesta.status_code == 200


def test_predict_rechaza_campo_faltante() -> None:
    incompleto = dict(DIA_SECO)
    del incompleto["FWI"]
    respuesta = cliente.post("/predict", json=incompleto)
    assert respuesta.status_code == 422
    assert any(error["loc"][-1] == "FWI" for error in respuesta.json()["detail"])


def test_predict_rechaza_valor_fuera_de_rango() -> None:
    invalido = dict(DIA_SECO)
    invalido["RH"] = 150  # la humedad relativa no puede pasar de 100 %
    respuesta = cliente.post("/predict", json=invalido)
    assert respuesta.status_code == 422
    assert any(error["loc"][-1] == "RH" for error in respuesta.json()["detail"])


def test_predict_rechaza_tipo_invalido() -> None:
    invalido = dict(DIA_SECO)
    invalido["Temperature"] = "muy caluroso"
    assert cliente.post("/predict", json=invalido).status_code == 422


def test_predict_rechaza_campo_extra() -> None:
    con_extra = dict(DIA_SECO)
    con_extra["Humedad"] = 30
    assert cliente.post("/predict", json=con_extra).status_code == 422


def test_predict_rechaza_cuerpo_vacio() -> None:
    assert cliente.post("/predict", json={}).status_code == 422
