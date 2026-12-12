"""Regresión lineal múltiple y predicción operativa."""
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression

from datos import RAIZ, VARIABLES, cantidades

ARCHIVO_MODELO = RAIZ / "modelos" / "modelo_regresion.joblib"


def entrenar(entrenamiento):
    """Ajusta la regresión con el conjunto de entrenamiento ya separado."""
    if entrenamiento.empty:
        raise ValueError("No hay registros para entrenar el modelo.")
    modelo = LinearRegression()
    modelo.fit(entrenamiento[VARIABLES], entrenamiento.demanda_real)
    return modelo


def guardar_modelo(modelo):
    ARCHIVO_MODELO.parent.mkdir(exist_ok=True)
    joblib.dump(modelo, ARCHIVO_MODELO)


def predecir(modelo, entradas, *, repetir_centros=False):
    if modelo is None:
        raise ValueError("Entrene el modelo antes de predecir.")
    if entradas.empty or not {"centro", *VARIABLES} <= set(entradas.columns):
        raise ValueError("Ingrese un centro y las tres cantidades requeridas.")
    centros = entradas["centro"]
    if not centros.map(lambda dato: isinstance(dato, str) and bool(dato.strip())).all():
        raise ValueError("Todos los centros deben tener un nombre.")
    centros = centros.str.strip()
    if not repetir_centros and centros.duplicated().any():
        raise ValueError("Ingrese cada centro una sola vez por lote.")
    numeros, errores = cantidades(entradas, VARIABLES)
    if errores:
        raise ValueError(" ".join(errores))
    if (numeros.familias > numeros.beneficiarios).any():
        raise ValueError("Las familias no pueden superar a los beneficiarios.")
    salida = numeros.assign(centro=centros)
    # Redondeo al entero más cercano (mitades al par) y recorte inferior a cero.
    salida["demanda_estimada"] = np.maximum(0, np.rint(modelo.predict(numeros))).astype("int64")
    return salida[["centro", *VARIABLES, "demanda_estimada"]]
