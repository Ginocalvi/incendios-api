# Imagen para el servicio. Pensada para Hugging Face Spaces (SDK docker, puerto 7860).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Las dependencias primero: así el build cachea esta capa si no cambian.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY static ./static
COPY model ./model
COPY src ./src
COPY tests ./tests

# Hugging Face Spaces corre el contenedor con un usuario sin privilegios:
# los archivos tienen que ser legibles para cualquiera.
RUN chmod -R a+rX /app

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
