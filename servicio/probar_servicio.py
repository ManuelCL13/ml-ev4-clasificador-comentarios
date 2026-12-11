"""
Prueba el servicio YA EJECUTÁNDOSE (uvicorn servicio.app:app --port 8000) con peticiones HTTP reales:
los 10 comentarios propios de la Evaluación 3 (set 1) y algunas entradas inválidas.

    python servicio/probar_servicio.py [http://127.0.0.1:8000]
Guarda la evidencia en resultados/evidencia_servicio.json.
"""
import json
import sys
from pathlib import Path

import httpx

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
SALIDA = Path(__file__).resolve().parent.parent / "resultados" / "evidencia_servicio.json"

COMENTARIOS_EV3 = [   # comentarios propios de la dupla, Evaluación 3 (entrenamiento_lstm.py, set 1)
    ("La verdad el hervidor me salió buenísimo, hierve el agua en un minuto", "bueno"),
    ("Pedí una freidora y me llegó una tostadora, nadie responde los correos", "malo"),
    ("El celular es normal, tiene buena cámara pero la batería dura poco", "neutro"),
    ("No es que sea malo, es que es derechamente excelente", "bueno"),
    ("Uff qué rapidez, solo se demoraron dos meses en mandar mi pedido", "malo"),
    ("Compré un taladro y funciona como debería, nada más que agregar", "neutro"),
    ("increible el producto, lo recomiendo 100%", "bueno"),
    ("Al principio me encantó, pero después de una semana se apagó y no prendió más", "malo"),
    ("Es bonito pero caro, no sé si lo volvería a comprar", "neutro"),
    ("Bkn el parlante, suena fuerte y la batería dura harto", "bueno"),
]
INVALIDOS = [{"texto": ""}, {"texto": "   "}, {"comentario": "campo equivocado"}]

with httpx.Client(base_url=URL, timeout=10) as c:
    salud = c.get("/salud").json()
    print("GET /salud ->", salud)
    filas = []
    for i, (texto, esperado) in enumerate(COMENTARIOS_EV3, 1):
        r = c.post("/clasificar", json={"texto": texto})
        d = r.json()
        filas.append({"n": i, "texto": texto, "esperado": esperado, "status": r.status_code, **d,
                      "correcto": d["clase"] == esperado})
        p = d["probabilidades"]
        print(f"{i:>2}. [{'OK ' if d['clase'] == esperado else 'X  '}] {d['clase']:<6} (esperado {esperado:<6}) "
              f"b={p['bueno']:.3f} m={p['malo']:.3f} n={p['neutro']:.3f}  {texto}")
    print(f"Aciertos: {sum(f['correcto'] for f in filas)} de {len(filas)}")
    invalidos = []
    for cuerpo in INVALIDOS:
        r = c.post("/clasificar", json=cuerpo)
        invalidos.append({"cuerpo": cuerpo, "status": r.status_code, "respuesta": r.json()})
        print(f"POST /clasificar {json.dumps(cuerpo, ensure_ascii=False)} -> {r.status_code} "
              f"{r.json()['detail'][0]['msg']}")

SALIDA.write_text(json.dumps({"url": URL, "salud": salud, "comentarios": filas, "invalidos": invalidos},
                             ensure_ascii=False, indent=2), encoding="utf-8")
print("Evidencia guardada en", SALIDA)
