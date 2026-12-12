"""Lectura, validación y separación cronológica."""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
DATASETS = RAIZ / "datasets"
EJEMPLO = DATASETS / "dataset_completo.csv"
VARIABLES = ["beneficiarios", "familias", "demanda_anterior"]
COLUMNAS = ["id_registro", "centro", "semana", *VARIABLES, "demanda_real"]
LIMITE_ENTRADA = 1_000_000_000_000


def importar(archivo, nombre):
    extension = Path(nombre).suffix.lower()
    if extension == ".csv":
        return pd.read_csv(archivo, encoding="utf-8-sig", dtype={"id_registro": "string"})
    if extension == ".xlsx":
        return pd.read_excel(archivo, engine="openpyxl", dtype={"id_registro": "string"})
    raise ValueError("Seleccione un archivo CSV o XLSX.")


def cantidades(tabla, columnas):
    """Devuelve enteros validados y mensajes por columna."""
    numeros = pd.DataFrame(index=tabla.index)
    errores = []
    for columna in columnas:
        original = tabla[columna]
        valor = pd.to_numeric(original, errors="coerce")
        es_booleano = original.map(lambda dato: isinstance(dato, (bool, np.bool_)))
        validos = (
            valor.notna() & np.isfinite(valor) & ~es_booleano
            & valor.between(0, LIMITE_ENTRADA) & (valor % 1 == 0)
        )
        if not validos.all():
            errores.append(
                f"{columna}: {int((~validos).sum())} valores inválidos. "
                f"Se requieren enteros entre 0 y {LIMITE_ENTRADA:,}."
            )
        else:
            numeros[columna] = valor.astype("int64")
    return numeros, errores


def validar(tabla):
    """Comprueba la estructura, la unicidad y la coherencia semanal de las observaciones."""
    errores = []
    faltantes = tabla.isna() | tabla.apply(
        lambda columna: columna.map(lambda valor: isinstance(valor, str) and not valor.strip())
    )
    if faltantes.any().any():
        resumen = faltantes.sum()
        errores.append("Valores faltantes: " + ", ".join(
            f"{columna} ({total})" for columna, total in resumen.items() if total
        ))
    duplicados = int(tabla.duplicated().sum())
    if duplicados:
        errores.append(f"Hay {duplicados} filas duplicadas.")
    if tabla.empty:
        errores.append("El dataset está vacío.")
    faltan = sorted(set(COLUMNAS) - set(tabla.columns))
    sobran = sorted(set(tabla.columns) - set(COLUMNAS), key=str)
    if faltan:
        errores.append("Columnas faltantes: " + ", ".join(faltan))
    if sobran:
        errores.append("Columnas inesperadas: " + ", ".join(map(str, sobran)))
    if faltan or sobran or not tabla.columns.is_unique:
        if not tabla.columns.is_unique:
            errores.append("Hay encabezados repetidos.")
        return None, errores

    limpia = tabla[COLUMNAS].copy()
    if not limpia["centro"].map(lambda valor: isinstance(valor, str) and bool(valor.strip())).all():
        errores.append("Cada centro debe tener un nombre de texto.")
    limpia["centro"] = limpia["centro"].astype("string").str.strip()
    limpia["id_registro"] = limpia["id_registro"].astype("string").str.strip()
    if limpia["id_registro"].dropna().duplicated().any():
        errores.append("Hay identificadores de registro repetidos.")
    columnas = ["semana", *VARIABLES, "demanda_real"]
    numeros, problemas = cantidades(limpia, columnas)
    errores.extend(problemas)
    if {"familias", "beneficiarios"} <= set(numeros) and (numeros.familias > numeros.beneficiarios).any():
        errores.append("La cantidad de familias no puede superar la de beneficiarios.")
    if "semana" in numeros:
        limpia["semana"] = numeros["semana"]
        if (limpia.semana < 1).any():
            errores.append("Cada semana debe ser mayor que cero.")
        if limpia.semana.nunique() < 2:
            errores.append("Se requieren al menos dos semanas distintas para separar entrenamiento y evaluación.")
        if limpia.duplicated(["centro", "semana"]).any():
            errores.append("Cada centro debe aparecer una sola vez por semana.")
    if errores:
        return None, errores
    limpia[columnas] = numeros[columnas]
    limpia = limpia.sort_values(["semana", "centro"]).reset_index(drop=True)
    por_centro = limpia.groupby("centro")
    anterior = por_centro.demanda_real.shift()
    consecutivas = por_centro.semana.diff().eq(1)
    if (consecutivas & anterior.ne(limpia.demanda_anterior)).any():
        return None, ["La demanda anterior debe coincidir con la demanda real de la semana previa del mismo centro."]
    return limpia, []


def dividir(tabla):
    """Separa por semanas completas, aunque su cantidad de filas varíe."""
    semanas = sorted(tabla.semana.unique())
    if len(semanas) < 2:
        raise ValueError("Se requieren al menos dos semanas distintas.")
    corte = semanas[3 * len(semanas) // 4]
    ordenada = tabla.sort_values(["semana", "centro"])
    return (
        ordenada[ordenada.semana < corte].reset_index(drop=True),
        ordenada[ordenada.semana >= corte].reset_index(drop=True),
    )


def guardar_division(tabla):
    DATASETS.mkdir(exist_ok=True)
    entrenamiento, pruebas = dividir(tabla)
    entrenamiento.to_csv(DATASETS / "entrenamiento.csv", index=False)
    pruebas.to_csv(DATASETS / "pruebas.csv", index=False)
    return entrenamiento, pruebas
