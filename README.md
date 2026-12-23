# Incendios forestales: del notebook al servicio

Segundo proyecto del portafolio. El modelo de predicción de incendios del repo
[incendios-forestales-ml](https://github.com/Ginocalvi/incendios-forestales-ml)
convertido en un servicio web: una API que recibe los datos meteorológicos de un
día y devuelve si lo clasifica como día con incendio, con la probabilidad, y una
página para probarlo desde el navegador sin instalar nada.

- **Demo pública:** <https://incendios-api.vercel.app> — se abre y se prueba sin instalar nada.
- **Código:** <https://github.com/Ginocalvi/incendios-api>
- **Documentación de la API:** <https://incendios-api.vercel.app/docs> (Swagger UI generado por FastAPI).

## Qué hace

`POST /predict` recibe las diez variables del dataset Algerian Forest Fires y
responde con la predicción y la probabilidad:

| Campo | Significado | Rango aceptado |
| --- | --- | --- |
| `Temperature` | temperatura del aire a las 12 h (°C) | -10 a 60 |
| `RH` | humedad relativa (%) | 0 a 100 |
| `Ws` | velocidad del viento (km/h) | 0 a 60 |
| `Rain` | lluvia del día (mm) | 0 a 100 |
| `FFMC` | Fine Fuel Moisture Code | 0 a 101 |
| `DMC` | Duff Moisture Code | 0 a 600 |
| `DC` | Drought Code | 0 a 1000 |
| `ISI` | Initial Spread Index | 0 a 60 |
| `BUI` | Buildup Index | 0 a 500 |
| `FWI` | Fire Weather Index | 0 a 200 |

Respuesta:

```json
{
  "prediccion": "fuego",
  "clase": 1,
  "probabilidad_fuego": 0.998,
  "umbral": 0.5,
  "modelo": "RandomForestClassifier(n_estimators=500, random_state=42)",
  "aviso": "Demostración educativa: ..."
}
```

Un valor fuera de rango, un campo que falta o un tipo equivocado devuelven `422`
con el detalle del campo que falló. La validación la hace Pydantic a partir del
esquema del modelo, así que también aparece en `/docs`.

## Endpoints

| Método | Ruta | Qué hace |
| --- | --- | --- |
| `GET` | `/` | página con el formulario para probar el modelo |
| `GET` | `/health` | estado del servicio, modelo cargado y métricas del holdout |
| `POST` | `/predict` | predicción y probabilidad |
| `GET` | `/docs` | documentación automática |

## Deploy en Vercel (gratis, sin tarjeta)

El servicio corre como una función serverless. `api/index.py` importa la misma
app de `app/main.py`, así que no hay una versión aparte para el deploy, y
`vercel.json` le indica a Vercel que empaquete también `app/`, `model/` y
`static/` (el artefacto del modelo viaja dentro de la función).

Ya está deployado así: cada push a `main` de
<https://github.com/Ginocalvi/incendios-api> redeploya solo. Para repetirlo desde
cero:

1. Importar el repo de GitHub en Vercel.
2. Framework preset: **Other**. Root directory: la raíz del repo. Sin build command.
3. Deploy. Vercel detecta la app ASGI de `api/index.py` y le pasa todas las rutas.
4. La página queda en la URL del proyecto, la API en `/predict` y la documentación en `/docs`.

No hace falta configurar variables de entorno. El plan Hobby es gratis y no pide
tarjeta.

La URL de producción es <https://incendios-api.vercel.app> y responde en 1 o 2
segundos, sin arranque en frío largo.

## Cómo correrlo local con Docker

```bash
docker build -t incendios-api .
docker run --rm -p 7860:7860 incendios-api
```

Después abrí <http://localhost:7860>. El contenedor escucha en el puerto `7860`
(el que usa Hugging Face Spaces con SDK docker).

Sin Docker, con Python 3.10 o superior:

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 7860
```

## Ejemplo de curl

```bash
curl -X POST http://localhost:7860/predict \
  -H "Content-Type: application/json" \
  -d '{"Temperature":36,"RH":25,"Ws":20,"Rain":0,"FFMC":92.5,"DMC":120,"DC":400,"ISI":14,"BUI":110,"FWI":35}'
```

```json
{"prediccion":"fuego","clase":1,"probabilidad_fuego":0.998,"umbral":0.5,"modelo":"RandomForestClassifier(n_estimators=500, random_state=42)","aviso":"Demostración educativa: ..."}
```

El mismo día con humedad alta y lluvia (`RH: 85`, `Rain: 12`, `FFMC: 45`,
`ISI: 1`, `FWI: 0.5`) devuelve `"sin fuego"` con probabilidad `0.008`. Los dos
casos están en los tests.

## Tests

```bash
pip install -r requirements.txt
python -m pytest -q
```

12 tests sobre la API: `/health`, la página, `/docs` y `/predict` con un caso
válido, un día húmedo, la coherencia entre probabilidad y clase, enteros
aceptados como entrada, y los rechazos por campo faltante, valor fuera de rango,
tipo inválido, campo de más y cuerpo vacío.

## Cómo se entrenó el modelo

`src/train_model.py` reproduce el entrenamiento del repo original: mismo dataset
(Algerian Forest Fires, UCI 547), misma limpieza del CSV crudo, misma semilla
(42) y el mismo random forest de 500 árboles. Genera `model/incendios_rf.joblib`
y `model/metadata.json` (métricas, orden de las variables e importancia).

```bash
python src/train_model.py
```

El artefacto que sirve la API está ajustado sobre las 244 filas del dataset
porque un modelo en producción usa todos los datos disponibles. Las métricas se
calculan sobre el holdout 80/20 estratificado con semilla 42, que es la misma
partición del repo original, para que los números sean comparables:

| Métrica (holdout, 49 días) | Valor |
| --- | --- |
| accuracy | 0.959 |
| F1 clase fuego | 0.966 |
| recall clase fuego | 1.000 |
| ROC AUC | 1.000 |
| falsos negativos (incendios no detectados) | 0 |

Validación cruzada de 5 folds sobre el 80% de entrenamiento: F1 de la clase
fuego 0.987 ± 0.018, recall 0.991 ± 0.018. Son los mismos números del repo
original, así que el artefacto que sirve esta API es el mismo modelo que se
presentó en el primer proyecto.

Variables de mayor peso: FFMC (0.328), ISI (0.273), FWI (0.187), DMC (0.057),
BUI (0.056).

## Limitaciones

Esto es una demostración, no un sistema operativo de alerta, y hay tres razones
concretas:

1. **Las tres variables que más pesan no son clima crudo.** FFMC, ISI y FWI son
   índices de peligro ya calculados con un modelo anterior (el sistema FWI
   canadiense). El clasificador está leyendo un resumen que alguien calculó
   antes, así que parte de la predicción es del sistema que produjo esos índices.
   Un servicio real tendría que calcularlos a partir del clima crudo y validar
   ese cálculo también.
2. **El dataset es chico y de otro lugar.** 244 días de dos regiones de Argelia,
   entre junio y septiembre de 2012. No hay años distintos, ni otras regiones, ni
   la Patagonia. Un F1 de 0.97 con 244 filas no dice nada sobre el desempeño en
   un clima y una vegetación distintos.
3. **El problema está simplificado.** El objetivo es "hubo incendio ese día",
   no "va a haber un incendio mañana". Un sistema de alerta necesita pronóstico,
   series temporales, datos satelitales y validación con gente que conoce el
   terreno.

Además, el modelo es de 2026 y no se reentrena solo: si cambia el clima o la
vegetación, el modelo no se entera.

## Estructura

```
incendios-api/
├── app/main.py              API FastAPI: /health, /predict y la página
├── static/index.html        formulario para probar el modelo
├── api/index.py             entrada para Vercel (misma app, serverless)
├── api/requirements.txt     dependencias de la función
├── vercel.json              configuración del deploy en Vercel
├── model/                   artefacto joblib y metadatos (métricas, variables)
├── src/train_model.py       entrenamiento reproducible (semilla 42)
├── tests/test_api.py        12 tests de la API
├── data/raw/                CSV original del dataset, tal como viene de UCI
├── Dockerfile               imagen con el servicio completo (puerto 7860)
└── requirements.txt         versiones fijas
```
