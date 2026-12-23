"""Punto de entrada para Vercel.

Vercel detecta la variable `app` de este módulo como una aplicación ASGI y la
sirve como función serverless. La app es la misma de app/main.py: no hay una
versión aparte para el deploy.
"""

from __future__ import annotations

import sys
from pathlib import Path

# La raíz del proyecto tiene que estar en el path para importar el paquete app.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402

__all__ = ["app"]
