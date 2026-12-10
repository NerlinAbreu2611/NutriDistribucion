"""Distribución entera con dos objetivos lexicográficos."""
from fractions import Fraction
from math import ceil

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from datos import cantidades


def resolver(objetivo, integridad, inferiores, superiores, restricciones):
    resultado = milp(
        objetivo, integrality=integridad, bounds=Bounds(inferiores, superiores),
        constraints=restricciones, options={"mip_rel_gap": 0.0},
    )
    if not resultado.success or resultado.status != 0 or resultado.x is None:
        raise RuntimeError(f"El optimizador no encontró un óptimo (estado {resultado.status}).")
    return resultado.x


def optimizar(predicciones, oferta):
    if predicciones.empty:
        raise ValueError("Genere predicciones antes de optimizar.")
    entrada, errores = cantidades(pd.DataFrame({"oferta": [oferta]}), ["oferta"])
    if errores:
        raise ValueError(errores[0])
    oferta = int(entrada.oferta.iloc[0])
    demandas, errores = cantidades(predicciones, ["demanda_estimada"])
    if errores:
        raise ValueError(errores[0])
    demanda = demandas.demanda_estimada.to_numpy()
    n = len(demanda)
    positivos = np.flatnonzero(demanda)
    # Etapa 1: maximizar t, con x_i - demanda_i * t >= 0.
    filas = np.arange(1, len(positivos) + 1)
    matriz = coo_matrix(
        (np.r_[np.ones(n + len(positivos)), -demanda[positivos]],
         (np.r_[np.zeros(n, dtype=int), filas, filas],
          np.r_[np.arange(n), positivos, np.full(len(positivos), n)])),
        shape=(len(positivos) + 1, n + 1),
    ).tocsc()
    restricciones = LinearConstraint(
        matriz, np.r_[-np.inf, np.zeros(len(positivos))],
        np.r_[oferta, np.full(len(positivos), np.inf)],
    )
    etapa = resolver(
        np.r_[np.zeros(n), -1], np.r_[np.ones(n), 0],
        np.zeros(n + 1), np.r_[demanda, int(bool(len(positivos)))], restricciones,
    )
    primera = np.rint(etapa[:n]).astype("int64")
    if (primera < 0).any() or (primera > demanda).any() or primera.sum() > oferta:
        raise RuntimeError("La primera etapa produjo una asignación incompatible con las restricciones.")
    minimo = min((Fraction(int(primera[i]), int(demanda[i])) for i in positivos), default=Fraction(0))
    # Etapa 2: fijar cotas enteras exactas para conservar la cobertura de la etapa 1.
    inferiores = np.array([ceil(minimo * int(valor)) for valor in demanda], dtype="int64")
    asignacion = np.rint(resolver(
        -np.ones(n), np.ones(n), inferiores, demanda,
        LinearConstraint(np.ones((1, n)), -np.inf, oferta),
    )).astype("int64")
    total = int(asignacion.sum())
    total_demanda = sum(map(int, demanda))
    if (asignacion < inferiores).any() or (asignacion > demanda).any() or total != min(oferta, total_demanda):
        raise RuntimeError("La solución obtenida incumple las restricciones de distribución.")
    tabla = predicciones[["centro", "demanda_estimada"]].copy()
    tabla["raciones_asignadas"] = asignacion
    tabla["raciones_faltantes"] = demanda - asignacion
    tabla["cobertura_pct"] = np.divide(
        100.0 * asignacion, demanda, out=np.full(n, np.nan), where=demanda > 0,
    )
    resumen = {
        "disponibles": oferta, "demanda": total_demanda, "distribuidas": total,
        "restantes": oferta - total, "insatisfecha": total_demanda - total,
        "cobertura_general_pct": 100 * total / total_demanda if total_demanda else None,
        "cobertura_minima_pct": 100 * float(minimo) if len(positivos) else None,
        "restricciones_cumplidas": True,
    }
    return tabla, resumen
