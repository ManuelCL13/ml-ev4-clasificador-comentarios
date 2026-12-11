# Clasificador de comentarios en producción (Evaluación 4 - Machine Learning TIEL26)

Manuel Arias - Sebastián Arias. Servicio que clasifica comentarios de productos en **bueno / malo / neutro**
con el modelo LSTM de la Evaluación 3, optimizado para un servidor de 1 vCPU.

**Variante en producción:** TFLite con cuantificación *dynamic range* (int8), ejecutada con LiteRT, sin TensorFlow.
36,5 KB · accuracy en X_test 97,38 % (igual que la base) · latencia p95 0,05 ms (modelo) / ~2,6 ms (petición HTTP completa).

## Estructura

| Carpeta / archivo | Contenido |
|---|---|
| `servicio/app.py` | Servicio FastAPI: `GET /salud` y `POST /clasificar` |
| `servicio/vectorizador.py` | Réplica exacta de `TextVectorization` sin TensorFlow (lee `vocabulario.json`) |
| `servicio/modelo.tflite`, `servicio/vocabulario.json` | Modelo elegido y su vocabulario |
| `servicio/probar_servicio.py` | Prueba el servicio en ejecución con los 10 comentarios propios de la Ev3 |
| `tests/test_servicio.py` | Pruebas automáticas: formato, entradas inválidas, vectorizado, accuracy, latencia p95 y tamaño |
| `.github/workflows/ci.yml` | Pipeline de integración continua (se ejecuta en cada push) |
| `optimizacion/optimizar_y_medir.py` | Línea base, cuantificación, poda, ONNX, tabla comparativa y verificación del vectorizado |
| `ev3/` | Modelo `.keras` y dataset de la Evaluación 3 (punto de partida, sin modificar) |
| `modelos/` | Todas las variantes generadas (TFLite, ONNX, podados) |
| `resultados/` | Métricas (`metricas_ev4.json`), tabla comparativa y evidencias |

## Ejecutar el servicio (modo local)

Requiere Python 3.12.

```bash
pip install -r requirements.txt
uvicorn servicio.app:app --port 8000
```

Documentación interactiva: http://127.0.0.1:8000/docs

```bash
curl http://127.0.0.1:8000/salud
curl -X POST http://127.0.0.1:8000/clasificar -H "Content-Type: application/json" \
     -d "{\"texto\": \"La silla llegó rota y nadie responde\"}"
python servicio/probar_servicio.py          # los 10 comentarios propios de la Ev3
```

Respuesta de ejemplo:

```json
{"clase": "malo", "probabilidades": {"bueno": 0.001, "malo": 0.998, "neutro": 0.001},
 "prioridad": "alta", "palabras_desconocidas": [], "version_modelo": "1.0.0", "tiempo_ms": 0.21}
```

Un texto vacío, solo con espacios, de más de 1000 caracteres o sin el campo `texto` se rechaza con **422** y un mensaje claro.

## Pruebas

```bash
pytest -v -s
```

## Volver a medir y optimizar (equipo de desarrollo)

```bash
pip install -r optimizacion/requirements.txt
python optimizacion/optimizar_y_medir.py
```

## Volver a una versión anterior

Cada versión del modelo queda en el historial del repositorio. Si una versión nueva falla:
`git revert <commit>` (o restaurar `servicio/modelo.tflite` desde el tag anterior) y reiniciar el servicio.
`GET /salud` muestra la versión en ejecución.
