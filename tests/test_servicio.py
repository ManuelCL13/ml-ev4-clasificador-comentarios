"""
Pruebas automáticas del servicio (se ejecutan en cada push con GitHub Actions):   pytest -q

Umbrales (justificación en el informe, sección "Implementación y CI"):
  ACC_MIN        accuracy del modelo elegido sobre el subconjunto fijo (95,71 %) menos 2 puntos porcentuales (93,7 %):
                 el mismo margen del criterio de calidad. Si una versión nueva baja de ahí, es una regresión.
  LAT_P95_MAX_MS 20 ms: criterio de velocidad del enunciado. Se mide con la petición HTTP completa
                 (validación + vectorizado + modelo + JSON), no solo el modelo, que es más exigente.
  TAM_MAX_KB     50 % de la referencia TFLite float32 sin optimizar (85,8 KB): criterio de recursos.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from servicio.app import RUTA_MODELO, app, vectorizador

DATOS = Path(__file__).resolve().parent / "datos"
ACC_MIN = 0.937
LAT_P95_MAX_MS = 20.0
TAM_MAX_KB = 42.9

cliente = TestClient(app)
SUBCONJUNTO = pd.read_csv(DATOS / "subconjunto_xtest.csv")       # 210 comentarios fijos de X_test (70 por clase)


def pedir(texto):
    r = cliente.post("/clasificar", json={"texto": texto})
    assert r.status_code == 200, r.text
    return r.json()


def test_salud():
    r = cliente.get("/salud")
    assert r.status_code == 200
    assert r.json()["estado"] == "ok"


def test_formato_respuesta():
    r = pedir("Excelente producto, llegó rápido")
    assert r["clase"] in ("bueno", "malo", "neutro")
    assert set(r["probabilidades"]) == {"bueno", "malo", "neutro"}
    assert all(0.0 <= p <= 1.0 for p in r["probabilidades"].values())
    assert abs(sum(r["probabilidades"].values()) - 1) < 1e-2
    assert r["clase"] == max(r["probabilidades"], key=r["probabilidades"].get)


@pytest.mark.parametrize("cuerpo", [{"texto": ""}, {"texto": "    "}, {"texto": "a" * 1001}, {}, {"texto": None},
                                    {"comentario": "campo equivocado"}])
def test_entradas_invalidas_son_rechazadas(cuerpo):
    r = cliente.post("/clasificar", json=cuerpo)
    assert r.status_code == 422
    assert "detail" in r.json()                               # mensaje de error claro


def test_vectorizado_igual_a_textvectorization():
    """Los ids del servicio deben ser idénticos a los que dio TextVectorization (TensorFlow) en el entrenamiento."""
    casos = json.loads((DATOS / "casos_vectorizado.json").read_text(encoding="utf-8"))
    distintos = [c["texto"] for c in casos if vectorizador.ids(c["texto"]) != c["ids_tensorflow"]]
    assert not distintos, f"Vectorizado distinto en: {distintos[:5]}"


def test_accuracy_subconjunto_fijo():
    aciertos = [pedir(t)["clase"] == e for t, e in zip(SUBCONJUNTO.comentario, SUBCONJUNTO.etiqueta)]
    acc = float(np.mean(aciertos))
    print(f"accuracy subconjunto: {acc:.4f}")
    assert acc >= ACC_MIN, f"accuracy {acc:.2%} < mínimo {ACC_MIN:.2%}"


def test_latencia_p95():
    textos = list(SUBCONJUNTO.comentario)
    for t in textos[:20]:                                     # calentamiento
        pedir(t)
    tiempos = []
    for i in range(200):
        t0 = time.perf_counter(); pedir(textos[i % len(textos)])
        tiempos.append((time.perf_counter() - t0) * 1000)
    p95 = float(np.percentile(tiempos, 95))
    print(f"latencia p95 (petición HTTP completa): {p95:.2f} ms")
    assert p95 <= LAT_P95_MAX_MS


def test_tamano_modelo():
    tam = os.path.getsize(RUTA_MODELO) / 1024
    print(f"tamaño del modelo: {tam:.1f} KB")
    assert tam <= TAM_MAX_KB
