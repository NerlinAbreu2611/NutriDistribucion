"""Evalúa el modelo y los escenarios de oferta sobre las semanas reservadas."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from datos import RAIZ, VARIABLES, cantidades
from modelo import predecir
from optimizacion import optimizar

UMBRAL_MAE = 20
JUSTIFICACION = (
    "Se fijó antes de evaluar. En una escala de diseño de aproximadamente 250 a 650 "
    "raciones por centro y semana, 20 raciones equivalen a cerca del 3–8 % de la demanda."
)
RESULTADOS = RAIZ / "resultados"


def evaluar_observaciones(modelo, observaciones):
    """Compara las predicciones con la demanda real usando un modelo ya ajustado."""
    requeridas = ["centro", *VARIABLES, "demanda_real"]
    faltan = [columna for columna in requeridas if columna not in observaciones]
    if faltan:
        raise ValueError("Columnas faltantes: " + ", ".join(faltan))
    if observaciones.empty:
        raise ValueError("Ingrese al menos una observación de prueba.")
    if not observaciones.columns.is_unique:
        raise ValueError("Hay encabezados repetidos.")

    observaciones = observaciones.reset_index(drop=True)
    columnas = ["demanda_real"]
    if "semana" in observaciones:
        columnas.append("semana")
    numeros, errores = cantidades(observaciones, columnas)
    if errores:
        raise ValueError(" ".join(errores))
    if "semana" in numeros and (numeros.semana == 0).any():
        raise ValueError("La semana debe ser mayor que cero.")

    predicciones = predecir(modelo, observaciones, repetir_centros=True)
    detalle = predicciones[["centro", *VARIABLES]].join(numeros)
    if "semana" in detalle:
        detalle = detalle[["centro", "semana", *VARIABLES, "demanda_real"]]
    if "id_registro" in observaciones:
        detalle.insert(0, "id_registro", observaciones.id_registro)
    detalle["demanda_predicha"] = predicciones.demanda_estimada
    detalle["error_absoluto"] = (detalle.demanda_real - detalle.demanda_predicha).abs()
    mae = float(mean_absolute_error(detalle.demanda_real, detalle.demanda_predicha))
    mse = float(mean_squared_error(detalle.demanda_real, detalle.demanda_predicha))
    detalle["error_demanda_anterior"] = (detalle.demanda_real - detalle.demanda_anterior).abs()
    mae_referencia = float(detalle.error_demanda_anterior.mean())
    metricas = {
        "mae": mae, "mse": mse, "rmse": float(np.sqrt(mse)),
        "mae_referencia": mae_referencia, "mejora_mae": mae_referencia - mae,
        "r2": float(r2_score(detalle.demanda_real, detalle.demanda_predicha)) if len(detalle) > 1 else None,
        "umbral_mae": UMBRAL_MAE,
        "estado": "Dentro del límite" if mae <= UMBRAL_MAE else "Revisar",
        "registros": len(detalle),
    }
    return detalle, metricas


def evaluar(modelo, pruebas):
    if pruebas.empty or "semana" not in pruebas:
        raise ValueError("La evaluación requiere observaciones de las semanas reservadas.")
    detalle, metricas = evaluar_observaciones(modelo, pruebas)
    escenarios = []
    for numero, semana in detalle.groupby("semana"):
        demandas = semana.rename(columns={"demanda_predicha": "demanda_estimada"})
        total = int(demandas.demanda_estimada.sum())
        for escenario, oferta in [
            ("Insuficiente", total * 3 // 5), ("Suficiente", total),
            ("Excedente", total + max(1, total // 4)),
        ]:
            _, resumen = optimizar(demandas, oferta)
            escenarios.append({"semana": numero, "escenario": escenario, **resumen})
    return detalle, metricas, pd.DataFrame(escenarios)


def guardar_evaluacion(detalle, metricas):
    RESULTADOS.mkdir(exist_ok=True)
    detalle.to_csv(RESULTADOS / "evaluacion.csv", index=False)
    (RESULTADOS / "metricas.json").write_text(
        json.dumps(metricas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


def guardar_distribucion(tabla):
    RESULTADOS.mkdir(exist_ok=True)
    tabla.to_csv(RESULTADOS / "distribucion.csv", index=False)
