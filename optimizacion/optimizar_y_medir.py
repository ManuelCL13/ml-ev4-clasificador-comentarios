# %% [markdown]
# # Evaluación 4 - Optimización y medición del modelo LSTM de la Evaluación 3
# Manuel Arias - Sebastián Arias | Machine Learning TIEL26
#
# 1. Línea base (.keras de la Ev3 y TFLite float32 como referencia de tamaño).
# 2. Optimización: (a) cuantificación TFLite, (b) poda 50/80/95 % con y sin fine-tuning, (c) ONNX (+ ONNX int8).
# 3. Tabla comparativa con los 3 criterios de aceptación.
# 4. Verificación del vectorizado del servicio (sin TensorFlow) contra TextVectorization.
# 5. Datos fijos para las pruebas automáticas (CI).
#
# Se ejecuta desde la carpeta EV4:   python optimizacion/optimizar_y_medir.py
# Requiere: tensorflow 2.21, tf2onnx, onnx, onnxruntime (ver optimizacion/requirements.txt).

# %% 0. Configuración: 1 hilo de CPU para todas las mediciones
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import ctypes, gzip, io, json, platform, shutil, sys, time, warnings, winreg  # noqa: E401
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.get_logger().setLevel("ERROR")

import onnxruntime as ort
import tf2onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "servicio"))
from vectorizador import Vectorizador  # noqa: E402

MODELOS = RAIZ / "modelos"; MODELOS.mkdir(exist_ok=True)
RESULTADOS = RAIZ / "resultados"; RESULTADOS.mkdir(exist_ok=True)
DATOS_TEST = RAIZ / "tests" / "datos"; DATOS_TEST.mkdir(parents=True, exist_ok=True)

CLASES = ["bueno", "malo", "neutro"]
LARGO = 25
N_REPETICIONES, N_CALENTAMIENTO = 300, 30
tf.keras.utils.set_random_seed(42)


def kb(ruta):
    return os.path.getsize(ruta) / 1024


def kb_gzip(ruta):
    return len(gzip.compress(Path(ruta).read_bytes(), compresslevel=9)) / 1024


def medir_latencia(fn, entradas):
    """Latencia por comentario (ms): un comentario por invocación, con calentamiento previo."""
    for i in range(N_CALENTAMIENTO):
        fn(entradas[i % len(entradas)])
    t = []
    for i in range(N_REPETICIONES):
        x = entradas[i % len(entradas)]
        t0 = time.perf_counter(); fn(x); t.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(t)), float(np.percentile(t, 95))


def equipo():
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
        cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()

    class MEM(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MEM(); m.dwLength = ctypes.sizeof(MEM); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return {"cpu": cpu, "nucleos_logicos": os.cpu_count(), "ram_gb": round(m.ullTotalPhys / 1024**3, 1),
            "so": f"{platform.system()} {platform.release()} (build {platform.version()})",
            "python": platform.python_version(), "tensorflow": tf.__version__, "keras": tf.keras.__version__,
            "onnxruntime": ort.__version__, "tf2onnx": tf2onnx.__version__, "hilos_cpu_medicion": 1}


EQUIPO = equipo()
print("Equipo:", EQUIPO)

# %% 1. Mismo dataset, mismo split (stratify, semilla 42) que la Evaluación 3
df = pd.read_csv(RAIZ / "ev3" / "comentarios_productos_ampliado.csv")
X = df["comentario"].values
y = df["etiqueta"].map({c: i for i, c in enumerate(CLASES)}).values
X_train_txt, X_test_txt, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, np.arange(len(df)), test_size=0.2, stratify=y, random_state=42)
print("Train:", len(X_train_txt), "| Test:", len(X_test_txt), "| test por clase:", np.bincount(y_test))

# %% 2. Línea base: el .keras de la Ev3 tal como se entregó
RUTA_KERAS = RAIZ / "ev3" / "modelo_resenas_unidad3.keras"
modelo = tf.keras.models.load_model(RUTA_KERAS)
_, acc_keras = modelo.evaluate(tf.constant(X_test_txt), y_test, verbose=0)
print(f"Accuracy .keras en X_test: {acc_keras:.4%} (la Ev3 informó 97,38 %)")
assert abs(acc_keras - 0.9738) < 0.001, "No se reproduce el accuracy de la Evaluación 3"

vectorizador_tf = modelo.layers[0]
vocabulario = [str(p) for p in vectorizador_tf.get_vocabulary()]
with open(MODELOS / "vocabulario.json", "w", encoding="utf-8") as f:
    json.dump(vocabulario, f, ensure_ascii=False)
print("Vocabulario exportado:", len(vocabulario), "palabras")

X_train = vectorizador_tf(tf.constant(X_train_txt)).numpy().astype(np.int32)
X_test = vectorizador_tf(tf.constant(X_test_txt)).numpy().astype(np.int32)

# Modelo de inferencia sin el vectorizador: recibe los 25 enteros (el texto se vectoriza aparte)
capas = modelo.layers[1:]
interno = models.Sequential([layers.Input(shape=(LARGO,), dtype="int32"),
                             *[type(c).from_config(c.get_config()) for c in capas]])
interno.set_weights(modelo.get_weights())
interno.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
p_base = interno.predict(X_test, verbose=0)
acc_base = float((p_base.argmax(1) == y_test).mean())
assert abs(acc_base - acc_keras) < 1e-6, "El modelo sin vectorizador no da lo mismo"
n_params = int(modelo.count_params())
print("Parámetros:", n_params)

entradas = [X_test[i:i + 1] for i in range(len(X_test))]           # un comentario por invocación
entradas_tf = [tf.constant(x) for x in entradas]
entradas_txt = [tf.constant([[t]]) for t in X_test_txt]

lat_keras = medir_latencia(lambda x: interno(x, training=False), entradas_tf)
lat_keras_texto = medir_latencia(lambda x: modelo(x, training=False), entradas_txt)
N_PREDICT = N_REPETICIONES; N_REPETICIONES = 100                  # predict() es lento: menos repeticiones
lat_keras_predict = medir_latencia(lambda x: interno.predict(x, verbose=0), entradas)
N_REPETICIONES = N_PREDICT
print(f"Latencia Keras (llamada directa) media {lat_keras[0]:.2f} ms, p95 {lat_keras[1]:.2f} ms")
print(f"Latencia Keras con texto (incluye TextVectorization) p95 {lat_keras_texto[1]:.2f} ms")
print(f"Latencia Keras con model.predict() p95 {lat_keras_predict[1]:.2f} ms")

variantes = []   # filas de la tabla comparativa


def agregar(nombre, tecnica, ruta, acc, lat, extra=None):
    fila = {"variante": nombre, "tecnica": tecnica, "archivo": Path(ruta).name, "accuracy": acc,
            "delta_pp": (acc - acc_base) * 100, "tamano_kb": kb(ruta), "tamano_gzip_kb": kb_gzip(ruta),
            "lat_media_ms": lat[0], "lat_p95_ms": lat[1]}
    fila.update(extra or {})
    variantes.append(fila)
    print(f"  -> {nombre}: acc {acc:.2%} ({fila['delta_pp']:+.2f} pp) | {fila['tamano_kb']:.1f} KB "
          f"(gzip {fila['tamano_gzip_kb']:.1f}) | {lat[0]:.3f} / p95 {lat[1]:.3f} ms")
    return fila


agregar("Base (.keras)", "línea base", RUTA_KERAS, acc_base, lat_keras,
        {"nota": "archivo incluye el estado del optimizador y el vectorizador"})


# %% 3. TFLite: float32 (referencia de tamaño), dynamic range (int8) y float16
def a_batch_fijo(m):
    """La LSTM con batch dinámico no se convierte a TFLite: se clona con batch fijo = 1."""
    fijo = models.Sequential([layers.Input(shape=(LARGO,), batch_size=1, dtype="int32"),
                              *[type(c).from_config(c.get_config()) for c in m.layers]])
    fijo.set_weights(m.get_weights())
    return fijo


def convertir_tflite(m, ruta, modo):
    conv = tf.lite.TFLiteConverter.from_keras_model(a_batch_fijo(m))
    if modo in ("dynamic_range", "float16"):
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    if modo == "float16":
        conv.target_spec.supported_types = [tf.float16]
    Path(ruta).write_bytes(conv.convert())
    return ruta


def interprete_tflite(ruta):
    it = tf.lite.Interpreter(model_path=str(ruta), num_threads=1)
    it.allocate_tensors()
    i_in, i_out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]

    def predecir(x):
        it.set_tensor(i_in, x); it.invoke()
        return it.get_tensor(i_out)
    return predecir


def evaluar_fn(fn):
    p = np.vstack([fn(x) for x in entradas])
    return float((p.argmax(1) == y_test).mean()), p


for modo, nombre in (("float32", "TFLite float32 (referencia)"), ("dynamic_range", "TFLite dynamic range (int8)"),
                     ("float16", "TFLite float16")):
    ruta = convertir_tflite(interno, MODELOS / f"modelo_{modo}.tflite", modo)
    fn = interprete_tflite(ruta)
    acc, p = evaluar_fn(fn)
    agregar(nombre, "cuantificación" if modo != "float32" else "conversión", ruta, acc, medir_latencia(fn, entradas),
            {"misma_clase_que_keras": float((p.argmax(1) == p_base.argmax(1)).mean()),
             "max_dif_prob": float(np.abs(p - p_base).max())})
TAM_REFERENCIA_KB = variantes[1]["tamano_kb"]


# %% 4. Poda por magnitud (50 %, 80 %, 95 %) con y sin fine-tuning
def podar(m, sparsity):
    nuevos, mascaras = [], []
    for w in m.get_weights():
        if w.ndim >= 2:                                     # solo matrices, no sesgos
            mask = (np.abs(w) > np.quantile(np.abs(w), sparsity)).astype("float32")
        else:
            mask = np.ones_like(w)
        nuevos.append(w * mask); mascaras.append(mask)
    m.set_weights(nuevos)
    return mascaras


def sparsity_real(m):
    pesos = m.get_weights()
    matrices = [w for w in pesos if w.ndim >= 2]
    return (float(sum((w == 0).sum() for w in matrices) / sum(w.size for w in matrices)),
            float(sum((w == 0).sum() for w in pesos) / sum(w.size for w in pesos)))


poda = []
podados = {}
for nivel in (0.5, 0.8, 0.95):
    tf.keras.utils.set_random_seed(42)
    podado = tf.keras.models.clone_model(interno); podado.set_weights(interno.get_weights())
    podado.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    mascaras = podar(podado, nivel)
    acc_sin = float(podado.evaluate(X_test, y_test, verbose=0)[1])
    sin_ft = tf.keras.models.clone_model(podado); sin_ft.set_weights(podado.get_weights())
    for _ in range(3):                                      # fine-tuning conservando la poda
        podado.fit(X_train, y_train, epochs=1, batch_size=32, verbose=0)
        podado.set_weights([w * m for w, m in zip(podado.get_weights(), mascaras)])
    acc_con = float(podado.evaluate(X_test, y_test, verbose=0)[1])
    sp_mat, sp_total = sparsity_real(podado)
    pct = int(nivel * 100)
    ruta_keras = MODELOS / f"podado_{pct}.keras"; podado.save(ruta_keras)
    ruta_tfl = convertir_tflite(podado, MODELOS / f"podado_{pct}_float32.tflite", "float32")
    fila = {"nivel": pct, "acc_sin_ft": acc_sin, "acc_con_ft": acc_con, "sparsity_matrices": sp_mat,
            "sparsity_total": sp_total, "keras_kb": kb(ruta_keras), "keras_gzip_kb": kb_gzip(ruta_keras),
            "tflite_kb": kb(ruta_tfl), "tflite_gzip_kb": kb_gzip(ruta_tfl)}
    poda.append(fila); podados[pct] = (podado, sin_ft)
    print(f"Poda {pct} %: sin FT {acc_sin:.2%} | con FT {acc_con:.2%} | sparsity real {sp_mat:.1%} "
          f"(total {sp_total:.1%}) | .keras {fila['keras_kb']:.1f} KB gzip {fila['keras_gzip_kb']:.1f} | "
          f"tflite {fila['tflite_kb']:.1f} KB gzip {fila['tflite_gzip_kb']:.1f}")
    if pct in (50, 80):
        fn = interprete_tflite(ruta_tfl)
        acc_t, _ = evaluar_fn(fn)
        agregar(f"Podado {pct} % + fine-tuning (TFLite float32)", "poda", ruta_tfl, acc_t, medir_latencia(fn, entradas),
                {"acc_sin_ft": acc_sin, "sparsity_real": sp_mat})


# %% 5. ONNX (tf2onnx + ONNX Runtime) y ONNX cuantificado (int8 dinámico)
def exportar_onnx(m, ruta):
    @tf.function(input_signature=[tf.TensorSpec((None, LARGO), tf.int32, name="entrada")])
    def f(x):
        return m(x, training=False)
    tf2onnx.convert.from_function(f, input_signature=f.input_signature, opset=17, output_path=str(ruta))
    return ruta


def sesion_onnx(ruta):
    op = ort.SessionOptions(); op.intra_op_num_threads = 1; op.inter_op_num_threads = 1
    s = ort.InferenceSession(str(ruta), op, providers=["CPUExecutionProvider"])
    nombre = s.get_inputs()[0].name
    return lambda x: s.run(None, {nombre: x})[0]


ruta_onnx = exportar_onnx(interno, MODELOS / "modelo.onnx")
ruta_onnx_int8 = MODELOS / "modelo_int8.onnx"
quantize_dynamic(str(ruta_onnx), str(ruta_onnx_int8), weight_type=QuantType.QInt8)
for ruta, nombre, tecnica in ((ruta_onnx, "ONNX Runtime (float32)", "ONNX"),
                              (ruta_onnx_int8, "ONNX Runtime cuantificado (int8 dinámico)", "ONNX + cuantificación")):
    fn = sesion_onnx(ruta)
    p_todo = fn(X_test)                                     # todo X_test en una llamada (batch dinámico)
    misma = float((p_todo.argmax(1) == p_base.argmax(1)).mean())
    print(f"{nombre}: misma clase que Keras en {misma:.2%} de X_test | máx. diferencia de probabilidad "
          f"{np.abs(p_todo - p_base).max():.2e}")
    acc = float((p_todo.argmax(1) == y_test).mean())
    agregar(nombre, tecnica, ruta, acc, medir_latencia(fn, entradas),
            {"misma_clase_que_keras": misma, "max_dif_prob": float(np.abs(p_todo - p_base).max())})

# Versión podada al 95 % (con fine-tuning) en el MISMO formato que la elegida (TFLite dynamic range):
# se usa para provocar a propósito un fallo del CI (regresión de calidad con un archivo que "parece" válido).
ruta_p95_int8 = convertir_tflite(podados[95][0], MODELOS / "podado_95_dynamic_range.tflite", "dynamic_range")
acc_p95_int8, _ = evaluar_fn(interprete_tflite(ruta_p95_int8))
print(f"Podado 95 % en TFLite dynamic range: acc {acc_p95_int8:.2%} | {kb(ruta_p95_int8):.1f} KB")

# %% 6. Criterios de aceptación
for v in variantes:
    v["cumple_calidad"] = v["delta_pp"] >= -2.0
    v["cumple_velocidad"] = v["lat_p95_ms"] <= 20.0
    v["cumple_recursos"] = v["tamano_kb"] <= 0.5 * TAM_REFERENCIA_KB
    v["cumple_todo"] = v["cumple_calidad"] and v["cumple_velocidad"] and v["cumple_recursos"]

tabla = pd.DataFrame(variantes)
cols = ["variante", "accuracy", "delta_pp", "tamano_kb", "tamano_gzip_kb", "lat_media_ms", "lat_p95_ms",
        "cumple_calidad", "cumple_velocidad", "cumple_recursos", "cumple_todo"]
print("\n" + tabla[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
tabla.to_csv(RESULTADOS / "tabla_comparativa.csv", index=False, encoding="utf-8-sig")
print(f"Límite de tamaño: 50 % de {TAM_REFERENCIA_KB:.1f} KB = {0.5 * TAM_REFERENCIA_KB:.1f} KB")

# %% 7. Vectorizado del servicio (sin TensorFlow) vs TextVectorization
vec = Vectorizador(MODELOS / "vocabulario.json")
CASOS_DIFICILES = [
    "¿El colchón viene enrollado o hay que pedir despacho especial?", "¡EXCELENTE! Llegó rapidísimo!!!",
    "Está BUENÍSIMO, lo recomiendo", "ÓPTIMO producto, la Ñ del teclado no funciona", "pésimo... nunca más",
    "Bkn el despacho :) 10/10", "  muchos     espacios\tcon tabulación\ny salto  ", "comillas “curvas” y 'rectas'",
    "precio: $19.990 (con IVA)", "ni fu ni fa; normalito-normalito", "q buena, xq llegó rápido, tb el cargador",
    "El café está rico", "árbol Árbol ÁRBOL", "emoji 👍 al final", "espacio no separable", "",
    "palabra " * 40,
]
ids_tf_test = X_test.tolist()
ids_py_test = [vec.ids(t) for t in X_test_txt]
ids_tf_train = X_train.tolist()
ids_py_train = [vec.ids(t) for t in X_train_txt]
ids_tf_casos = vectorizador_tf(tf.constant(CASOS_DIFICILES)).numpy().tolist()
ids_py_casos = [vec.ids(t) for t in CASOS_DIFICILES]
iguales_test = sum(a == b for a, b in zip(ids_tf_test, ids_py_test))
iguales_train = sum(a == b for a, b in zip(ids_tf_train, ids_py_train))
iguales_casos = sum(a == b for a, b in zip(ids_tf_casos, ids_py_casos))
print(f"\nVectorizado idéntico a TextVectorization: X_test {iguales_test}/{len(X_test_txt)} | "
      f"X_train {iguales_train}/{len(X_train_txt)} | casos difíciles {iguales_casos}/{len(CASOS_DIFICILES)}")
for t, a, b in zip(CASOS_DIFICILES, ids_tf_casos, ids_py_casos):
    if a != b:
        print("  DIFERENCIA:", repr(t), a, b)
# Lo que haría el fragmento de referencia (str.lower de Python), para mostrar la diferencia
dif_lower = [t for t, a in zip(CASOS_DIFICILES, ids_tf_casos)
             if [vec.indice.get(p, 1) for p in vec.tokens(t.lower())][:LARGO] + [0] * max(0, LARGO - len(vec.tokens(t.lower())))
             != a]
print("Casos donde str.lower() de Python daría ids distintos a TensorFlow:", dif_lower)
casos_vectorizado = [{"texto": t, "ids_tensorflow": a} for t, a in zip(CASOS_DIFICILES, ids_tf_casos)]
casos_vectorizado += [{"texto": t, "ids_tensorflow": a} for t, a in list(zip(X_test_txt, ids_tf_test))[:100]]
with open(DATOS_TEST / "casos_vectorizado.json", "w", encoding="utf-8") as f:
    json.dump(casos_vectorizado, f, ensure_ascii=False, indent=1)

# %% 8. Subconjunto fijo de X_test para el CI (mitad estratificada, semilla 42)
_, sub_txt, _, sub_y = train_test_split(X_test_txt, y_test, test_size=0.5, stratify=y_test, random_state=42)
pd.DataFrame({"comentario": sub_txt, "etiqueta": [CLASES[i] for i in sub_y]}).to_csv(
    DATOS_TEST / "subconjunto_xtest.csv", index=False, encoding="utf-8")
fn_elegida = interprete_tflite(MODELOS / "modelo_dynamic_range.tflite")
acc_sub = float(np.mean([CLASES[int(fn_elegida(vec(t)).argmax())] == CLASES[c] for t, c in zip(sub_txt, sub_y)]))
acc_sub_p95 = float(np.mean([CLASES[int(interprete_tflite(ruta_p95_int8)(vec(t)).argmax())] == CLASES[c]
                             for t, c in zip(sub_txt, sub_y)]))
print(f"Subconjunto fijo para CI: {len(sub_txt)} comentarios | accuracy elegida {acc_sub:.2%} | podada 95 % {acc_sub_p95:.2%}")

metricas = {
    "equipo": EQUIPO, "n_train": len(X_train_txt), "n_test": len(X_test_txt), "n_subconjunto_ci": len(sub_txt),
    "parametros": n_params, "vocabulario": len(vocabulario), "largo_secuencia": LARGO,
    "accuracy_keras_texto": float(acc_keras), "accuracy_base": acc_base,
    "repeticiones_latencia": N_REPETICIONES, "calentamiento_latencia": N_CALENTAMIENTO,
    "latencia_keras_texto_ms": lat_keras_texto, "latencia_keras_predict_ms": lat_keras_predict,
    "tamano_referencia_kb": TAM_REFERENCIA_KB, "variantes": variantes, "poda": poda,
    "vectorizado": {"x_test_iguales": iguales_test, "x_test_total": len(X_test_txt),
                    "x_train_iguales": iguales_train, "x_train_total": len(X_train_txt),
                    "casos_iguales": iguales_casos, "casos_total": len(CASOS_DIFICILES),
                    "casos_distintos_con_str_lower": dif_lower},
    "podado_95_dynamic_range": {"accuracy": acc_p95_int8, "tamano_kb": kb(ruta_p95_int8),
                                "accuracy_subconjunto": acc_sub_p95},
    "accuracy_subconjunto_elegida": acc_sub,
}
with open(RESULTADOS / "metricas_ev4.json", "w", encoding="utf-8") as f:
    json.dump(metricas, f, ensure_ascii=False, indent=2, default=float)
print("\nMétricas guardadas en resultados/metricas_ev4.json")
