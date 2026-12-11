"""
Servicio de clasificación de comentarios (Evaluación 4 - Manuel Arias, Sebastián Arias).

Variante en producción: TFLite con cuantificación dynamic range (modelo.tflite), ejecutada con LiteRT
(ai-edge-litert), SIN TensorFlow. El texto se vectoriza con servicio/vectorizador.py, que replica la capa
TextVectorization del entrenamiento leyendo el vocabulario desde vocabulario.json.

Ejecutar (desde la carpeta EV4):
    uvicorn servicio.app:app --port 8000
Endpoints:
    GET  /salud       -> estado del servicio y versión del modelo
    POST /clasificar  -> {"texto": "..."}  =>  {"clase": ..., "probabilidades": {...}, ...}
"""
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

try:
    from .vectorizador import Vectorizador
except ImportError:                      # ejecutado como módulo suelto (uvicorn app:app desde servicio/)
    from vectorizador import Vectorizador

AQUI = Path(__file__).resolve().parent
CLASES = ["bueno", "malo", "neutro"]                 # mismo orden que en el entrenamiento (Ev3)
PRIORIDAD = {"malo": "alta", "neutro": "media", "bueno": "baja"}
RUTA_MODELO = Path(os.environ.get("MODELO_TFLITE", AQUI / "modelo.tflite"))
INFO = json.loads((AQUI / "modelo_info.json").read_text(encoding="utf-8"))

vectorizador = Vectorizador(AQUI / "vocabulario.json")
interprete = Interpreter(model_path=str(RUTA_MODELO), num_threads=1)   # 1 hilo: servidor de 1 vCPU
interprete.allocate_tensors()
_ENTRADA = interprete.get_input_details()[0]["index"]
_SALIDA = interprete.get_output_details()[0]["index"]
_candado = threading.Lock()              # el intérprete no admite llamadas simultáneas

app = FastAPI(title="Clasificador de comentarios de productos", version=INFO["version"])


class Comentario(BaseModel):
    texto: str = Field(min_length=1, max_length=1000, description="Comentario del cliente")

    @field_validator("texto")
    @classmethod
    def no_vacio(cls, v):
        if not v.strip():
            raise ValueError("el comentario está vacío (solo tiene espacios)")
        return v


def predecir(texto):
    x = vectorizador(texto)
    with _candado:
        interprete.set_tensor(_ENTRADA, x)
        interprete.invoke()
        return interprete.get_tensor(_SALIDA)[0].copy()


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo": RUTA_MODELO.name, "version": INFO["version"], "variante": INFO["variante"]}


@app.post("/clasificar")
def clasificar(c: Comentario):
    t0 = time.perf_counter()
    p = predecir(c.texto)
    clase = CLASES[int(np.argmax(p))]
    return {
        "clase": clase,
        "probabilidades": {k: round(float(v), 4) for k, v in zip(CLASES, p)},
        "prioridad": PRIORIDAD[clase],
        "palabras_desconocidas": vectorizador.desconocidas(c.texto),
        "version_modelo": INFO["version"],
        "tiempo_ms": round((time.perf_counter() - t0) * 1000, 3),
    }
