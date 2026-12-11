"""Memoria RAM del proceso (working set, MB) y tamaño instalado de las librerías: TensorFlow vs servicio con LiteRT.
    python optimizacion/medir_memoria.py tf        |  python optimizacion/medir_memoria.py servicio"""
import ctypes, ctypes.wintypes as w, os, sys, json
from pathlib import Path
class PMC(ctypes.Structure):
    _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("a", ctypes.c_size_t), ("b", ctypes.c_size_t),
                ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]
ctypes.windll.kernel32.GetCurrentProcess.restype = w.HANDLE
ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.POINTER(PMC), w.DWORD]
def ram_mb():
    p = PMC(); p.cb = ctypes.sizeof(PMC)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return p.WorkingSetSize / 2**20
RAIZ = Path(__file__).resolve().parent.parent
if sys.argv[1] == "tf":
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf, numpy as np
    m = tf.keras.models.load_model(RAIZ / "ev3" / "modelo_resenas_unidad3.keras")
    m(tf.constant([["la silla llegó rota"]]))
else:
    sys.path.insert(0, str(RAIZ))
    from servicio.app import predecir
    predecir("la silla llegó rota")
print(json.dumps({sys.argv[1]: round(ram_mb(), 1)}))
