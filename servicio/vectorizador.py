"""
Vectorizador del servicio: replica, sin TensorFlow, la capa TextVectorization del modelo de la Evaluación 3.

TextVectorization (standardize="lower_and_strip_punctuation", split="whitespace") hace, en este orden:
  1. tf.strings.lower(texto): pasa a minúscula SOLO las letras ASCII (A-Z). Las mayúsculas con tilde
     o la Ñ quedan igual: "BUENÍSIMO" -> "buenÍsimo". Por eso NO se usa str.lower() de Python, que sí
     las convertiría y produciría ids distintos a los del entrenamiento.
  2. Borra la puntuación ASCII  !"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~  . Los signos ¿ y ¡ NO se borran:
     en el vocabulario existen tokens como "¿el".
  3. Separa por espacios en blanco ASCII.
  4. Cambia cada palabra por su índice en el vocabulario (0 = relleno, 1 = [UNK] palabra desconocida).
  5. Corta o rellena con ceros hasta LARGO enteros.
La equivalencia exacta con TextVectorization se verifica en optimizacion/optimizar_y_medir.py (X_train,
X_test y casos difíciles) y en tests/test_servicio.py (casos guardados con los ids que dio TensorFlow).
"""
import json
import re
import string

import numpy as np

LARGO = 25
_MINUSCULA_ASCII = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
_PUNTUACION = re.compile("[" + re.escape(string.punctuation) + "]")
_ESPACIOS = re.compile(r"[ \t\n\v\f\r]+")


class Vectorizador:
    def __init__(self, ruta_vocabulario, largo=LARGO):
        with open(ruta_vocabulario, encoding="utf-8") as f:
            self.vocabulario = json.load(f)
        self.indice = {palabra: i for i, palabra in enumerate(self.vocabulario)}
        self.largo = largo

    def tokens(self, texto):
        texto = _PUNTUACION.sub("", texto.translate(_MINUSCULA_ASCII))
        return [t for t in _ESPACIOS.split(texto) if t]

    def ids(self, texto):
        ids = [self.indice.get(t, 1) for t in self.tokens(texto)][: self.largo]
        return ids + [0] * (self.largo - len(ids))

    def __call__(self, texto):
        """Devuelve un arreglo int32 de forma (1, largo), listo para el modelo."""
        return np.array([self.ids(texto)], dtype=np.int32)

    def desconocidas(self, texto):
        return [t for t in self.tokens(texto) if t not in self.indice]
