"""Genera datos reproducibles sin utilizar fuentes externas."""
import numpy as np
import pandas as pd

from datos import COLUMNAS, EJEMPLO, guardar_division, validar

CENTROS = {
    "Los Jardines": 99,
    "Villa Esperanza": 142,
    "El Progreso": 183,
    "Nuevo Horizonte": 223,
    "Las Palmeras": 263,
}


def generar_dataset():
    rng = np.random.default_rng(19)
    registros = []
    for centro, base in CENTROS.items():
        anterior = round(2.4 * base)
        for semana in range(1, 25):
            beneficiarios = round(base + 0.8 * semana + rng.normal(0, 12))
            familias = round(beneficiarios / rng.uniform(2.9, 4.5))
            # El término aleatorio representa cambios semanales de asistencia y consumo.
            real = round(14 + 1.42 * beneficiarios + 1.8 * familias + 0.22 * anterior + rng.normal(0, 13))
            registros.append((len(registros) + 1, centro, semana, beneficiarios, familias, anterior, real))
            anterior = real
    tabla, errores = validar(pd.DataFrame(registros, columns=COLUMNAS))
    if errores:
        raise ValueError(" ".join(errores))
    return tabla


if __name__ == "__main__":
    tabla = generar_dataset()
    guardar_division(tabla)
    tabla.to_csv(EJEMPLO, index=False)
