"""Pantalla principal de NutriDistribución."""
from io import BytesIO

import pandas as pd
import plotly.express as px
import streamlit as st

from datos import COLUMNAS, EJEMPLO, LIMITE_ENTRADA, VARIABLES, dividir, guardar_division, importar, validar
from evaluacion import JUSTIFICACION, evaluar, evaluar_observaciones, guardar_distribucion, guardar_evaluacion
from modelo import entrenar, guardar_modelo, predecir
from optimizacion import optimizar

st.set_page_config(page_title="NutriDistribución", layout="wide")

PREDICCION = ["centro", *VARIABLES]
ETIQUETAS = {
    "id_registro": "ID", "centro": "Centro", "semana": "Semana",
    "beneficiarios": "Beneficiarios", "familias": "Familias", "demanda_anterior": "Demanda anterior",
    "demanda_real": "Demanda real", "demanda_estimada": "Demanda estimada",
    "demanda_predicha": "Demanda predicha", "error_absoluto": "Error absoluto",
    "error_demanda_anterior": "Error usando demanda anterior",
    "escenario": "Escenario", "disponibles": "Disponibles", "demanda": "Demanda",
    "distribuidas": "Distribuidas", "restantes": "Restantes", "insatisfecha": "Demanda insatisfecha",
    "cobertura_general_pct": "Cobertura general (%)", "cobertura_minima_pct": "Cobertura mínima (%)",
    "restricciones_cumplidas": "Restricciones cumplidas",
    "raciones_asignadas": "Raciones asignadas", "raciones_faltantes": "Raciones faltantes",
    "cobertura_pct": "Cobertura (%)",
}

estado = st.session_state


def inicializar(generacion=0):
    estado.update(
        accion=None, dataset=None, nombre=None, modelo=None, predicciones=None,
        prueba=None, prueba_reservada=None, evaluacion=None, distribucion=None, registros_manuales={}, listas={}, generacion=generacion,
    )


def limpiar():
    inicializar(estado.generacion + 1)


def mostrar_panel(nombre, visible=False):
    clave = f"visible_{nombre}_{estado.generacion}"
    abierto = estado.get(clave, visible)
    accion = "Ocultar" if abierto else "Mostrar"
    st.button(f"{accion} {nombre}", key=f"alternar_{nombre}_{estado.generacion}",
              on_click=estado.update, kwargs={clave: not abierto})
    return abierto


def tabla(datos, busqueda=None):
    visibles = datos
    if busqueda:
        consulta = st.text_input(
            "Buscar en " + busqueda, placeholder="Centro, semana o cualquier valor",
            key=f"buscar_{busqueda}_{estado.generacion}",
        ).strip()
        if consulta:
            coincide = datos.astype("string").apply(
                lambda columna: columna.str.contains(consulta, case=False, regex=False, na=False)
            ).any(axis=1)
            visibles = datos.loc[coincide]
        st.caption(f"{len(visibles)} de {len(datos)} filas")
    st.dataframe(visibles.rename(columns=ETIQUETAS), hide_index=True)


def cargar(archivo):
    if archivo is None:
        raise ValueError("Selecciona un archivo CSV o XLSX.")
    try:
        return importar(archivo, archivo.name)
    except Exception as error:
        raise ValueError(f"No se pudo leer {archivo.name}. {error}") from error


def reemplazar_dataset(datos, nombre):
    limpio, errores = validar(datos)
    if errores:
        raise ValueError("\n".join(errores))
    estado.update(dataset=limpio, nombre=nombre, modelo=None, predicciones=None,
                  prueba=None, prueba_reservada=None, evaluacion=None, distribucion=None, listas={})
    estado[f"visible_detalle del entrenamiento_{estado.generacion}"] = False


def importar_entrenamiento():
    st.subheader("Importar datos de entrenamiento")
    with st.form("importar_entrenamiento", enter_to_submit=False):
        archivo = st.file_uploader("Dataset de entrenamiento", type=["csv", "xlsx"],
                                   key=f"archivo_train_{estado.generacion}")
        if st.form_submit_button("Cargar archivo", type="primary"):
            try:
                reemplazar_dataset(cargar(archivo), archivo.name)
                st.success(f"{archivo.name} · {len(estado.dataset)} observaciones válidas. Pulsa Entrenar modelo.")
            except (ValueError, OSError) as error:
                st.error(str(error))
    st.download_button("Descargar dataset de ejemplo", EJEMPLO.read_bytes(), EJEMPLO.name, "text/csv")
    if estado.dataset is not None and mostrar_panel("datos cargados"):
        tabla(estado.dataset, "datos cargados")


def editar_lote(clave, iniciales, columnas):
    if clave not in estado.listas:
        estado.listas[clave] = {
            "filas": {fila["centro"]: fila for fila in iniciales},
            "activos": [fila["centro"] for fila in iniciales],
            "version": 0,
        }
    lote = estado.listas[clave]
    selector = f"seleccion_{clave}_{estado.generacion}"
    if selector not in estado:
        estado[selector] = lote["activos"]

    def cambiar_seleccion():
        activos = []
        for nombre in estado[selector]:
            centro = nombre.strip()
            if centro and centro not in activos:
                activos.append(centro)
                lote["filas"].setdefault(centro, {"centro": centro})
        estado[selector] = activos
        lote["activos"] = activos
        lote["version"] += 1
        if clave == "prediccion":
            estado.distribucion = None
        else:
            estado.prueba = None

    st.multiselect(
        "Centros de la predicción" if clave == "prediccion" else "Centros de prueba",
        list(lote["filas"]), key=selector, accept_new_options=True, on_change=cambiar_seleccion,
        placeholder="Busca un centro o escribe un nombre y pulsa Enter",
    )
    st.caption("Usa la X para ocultar una fila. Vuelve a elegir su centro en la lista para recuperarla con sus datos.")
    activos = lote["activos"]
    datos = pd.DataFrame([lote["filas"][centro] for centro in activos], columns=["centro", *columnas])
    if datos.empty or not mostrar_panel("tabla de centros", visible=True):
        return datos
    for columna in columnas:
        datos[columna] = datos[columna].astype("Int64")
    clave_editor = f"editor_{clave}_{estado.generacion}_{lote['version']}"

    def guardar_ediciones():
        for posicion, cambios in estado[clave_editor]["edited_rows"].items():
            lote["filas"][activos[int(posicion)]].update(cambios)

    return st.data_editor(
        datos, hide_index=True, disabled=["centro"], key=clave_editor, on_change=guardar_ediciones,
        column_config={
            columna: st.column_config.NumberColumn(ETIQUETAS[columna], min_value=0,
                                                   max_value=LIMITE_ENTRADA, step=1)
            for columna in columnas
        },
    )


def formulario_entrenamiento():
    with st.form(f"registro_manual_{estado.generacion}"):
        centro_col, semana_col = st.columns([2, 1])
        centro = centro_col.text_input("Centro comunitario")
        semana = semana_col.number_input(
            "Semana", min_value=1, max_value=LIMITE_ENTRADA, value=None, step=1,
        )
        valores = {}
        for espacio, columna in zip(st.columns(4), [*VARIABLES, "demanda_real"]):
            valores[columna] = espacio.number_input(
                ETIQUETAS[columna], min_value=0, max_value=LIMITE_ENTRADA, value=None, step=1,
            )
        if st.form_submit_button("Guardar registro"):
            if not centro.strip() or semana is None or any(valor is None for valor in valores.values()):
                st.error("Completa el centro, la semana y las cuatro cantidades.")
            elif valores["familias"] > valores["beneficiarios"]:
                st.error("Las familias no pueden superar a los beneficiarios.")
            else:
                clave = (centro.strip(), semana)
                existente = estado.registros_manuales.get(clave)
                estado.registros_manuales[clave] = {
                    "id_registro": existente["id_registro"] if existente else str(len(estado.registros_manuales) + 1),
                    "centro": clave[0], "semana": semana, **valores,
                }
                st.success("Registro actualizado." if existente else "Registro guardado.")

    manual = pd.DataFrame(estado.registros_manuales.values(), columns=COLUMNAS)
    st.caption(f"{len(manual)} registros · {manual.centro.nunique()} centros · {manual.semana.nunique()} semanas")
    if not manual.empty:
        with st.expander("Ver registros ingresados"):
            tabla(manual.sort_values(["semana", "centro"]), "registros manuales")
            eliminar = st.selectbox(
                "Registro para eliminar", sorted(estado.registros_manuales),
                format_func=lambda clave: f"{clave[0]} · Semana {clave[1]}",
                index=None, key=f"eliminar_registro_{estado.generacion}",
            )
            if st.button("Eliminar registro", disabled=eliminar is None):
                del estado.registros_manuales[eliminar]
                st.rerun()
    return manual


def panel_entrenar():
    st.subheader("Entrenar")
    opciones = ["Dataset importado", "Entrada manual", "Dataset de ejemplo"]
    origen = st.radio("Origen de los datos", opciones, horizontal=True,
                      index=0 if estado.dataset is not None else 1, key=f"origen_train_{estado.generacion}")
    habilitado = True
    if origen == "Entrada manual":
        manual = formulario_entrenamiento()
        habilitado = manual.semana.nunique() >= 2
        if not habilitado:
            st.caption("Guarda registros de al menos dos semanas para habilitar el entrenamiento.")
    elif origen == "Dataset importado":
        importar_entrenamiento()
        habilitado = estado.dataset is not None

    if st.button("Entrenar modelo", type="primary", disabled=not habilitado, key="confirmar_entrenamiento"):
        try:
            if origen == "Entrada manual":
                reemplazar_dataset(manual, "Entrada manual")
            elif origen == "Dataset de ejemplo":
                reemplazar_dataset(importar(EJEMPLO, EJEMPLO.name), EJEMPLO.name)
            base, _ = dividir(estado.dataset)
            modelo = entrenar(base)
            guardar_division(estado.dataset)
            guardar_modelo(modelo)
            estado.update(modelo=modelo, predicciones=None, prueba=None, prueba_reservada=None, evaluacion=None, distribucion=None)
            st.success(f"Modelo entrenado con {len(base)} observaciones de las semanas {base.semana.min()} a {base.semana.max()}.")
        except (ValueError, OSError) as error:
            st.error(str(error))



def entradas_manuales(columnas, clave):
    centro = st.text_input("Centro comunitario", key=f"{clave}_centro_{estado.generacion}")
    valores = {}
    for espacio, columna in zip(st.columns(len(columnas)), columnas):
        valores[columna] = espacio.number_input(
            ETIQUETAS[columna], min_value=0, max_value=LIMITE_ENTRADA, value=None, step=1,
            key=f"{clave}_{columna}_{estado.generacion}",
        )
    return pd.DataFrame([{"centro": centro, **valores}])


def guardar_predicciones(entradas, *, archivo=False, lote=False):
    nuevas = predecir(estado.modelo, entradas, repetir_centros=archivo)
    for columna in ["semana", "id_registro", "demanda_real"]:
        if columna in entradas:
            nuevas[columna] = entradas[columna]
    if "demanda_real" in entradas and entradas.demanda_real.notna().any():
        con_real = entradas.loc[entradas.demanda_real.notna()]
        estado.prueba = evaluar_observaciones(estado.modelo, con_real)
        estado.evaluacion = None
    else:
        estado.prueba = None
        evaluar_reserva()
    estado.predicciones = nuevas.reset_index(drop=True)
    estado.predicciones_en_lote = lote
    estado.distribucion = None


def predicciones_visibles():
    if estado.predicciones is None:
        return pd.DataFrame()
    lote = estado.listas.get("prediccion")
    if not lote or not estado.get("predicciones_en_lote", False):
        return estado.predicciones
    ocultos = set(lote["filas"]) - set(lote["activos"])
    return estado.predicciones.loc[~estado.predicciones.centro.isin(ocultos)]


def panel_predecir():
    st.subheader("Predecir")
    if estado.modelo is None:
        st.info("Entrena el modelo para hacer predicciones.")
        return
    origen = st.radio(
        "Origen de los datos", ["Un centro", "Varios centros", "Importar dataset de prueba"],
        horizontal=True, key=f"origen_pred_{estado.generacion}",
    )
    columnas = [*VARIABLES, "demanda_real"]
    st.caption("La demanda real es opcional. Si la incluyes, se calcula el error de esas observaciones.")
    try:
        if origen == "Un centro":
            with st.form("prediccion_individual"):
                entradas = entradas_manuales(columnas, "pred")
                if st.form_submit_button("Predecir demanda", type="primary"):
                    guardar_predicciones(entradas)
        elif origen == "Varios centros":
            with st.form("agregar_centro"):
                entradas = entradas_manuales(columnas, "agregar")
                if st.form_submit_button("Guardar centro"):
                    fila = entradas.iloc[0].to_dict()
                    centro = fila["centro"].strip()
                    if not centro or any(fila[columna] is None for columna in VARIABLES):
                        st.error("Completa el centro, los beneficiarios, las familias y la demanda anterior.")
                    elif fila["familias"] > fila["beneficiarios"]:
                        st.error("Las familias no pueden superar a los beneficiarios.")
                    else:
                        lote = estado.listas.setdefault("prediccion", {"filas": {}, "activos": [], "version": 0})
                        lote["filas"][centro] = {**fila, "centro": centro}
                        if centro not in lote["activos"]:
                            lote["activos"].append(centro)
                        estado[f"seleccion_prediccion_{estado.generacion}"] = list(lote["activos"])
                        lote["version"] += 1
                        st.success(f"{centro} guardado.")
            lote_editado = editar_lote("prediccion", [], columnas)
            if st.button("Predecir demanda", type="primary", disabled=lote_editado.empty):
                guardar_predicciones(lote_editado, lote=True)
        else:
            with st.form("prediccion_archivo"):
                st.caption("Columnas requeridas: " + ", ".join(PREDICCION) + ".")
                archivo = st.file_uploader("Dataset de prueba", type=["csv", "xlsx"],
                                           key=f"archivo_pred_{estado.generacion}")
                if st.form_submit_button("Predecir demanda", type="primary"):
                    guardar_predicciones(cargar(archivo), archivo=True)
    except ValueError as error:
        st.error(str(error))


def panel_prueba():
    st.subheader("Prueba con datos reservados")
    if estado.modelo is None:
        st.info("Entrena el modelo para probarlo con los datos reservados.")
        return
    try:
        if estado.get("prueba_reservada") is None:
            _, reserva = dividir(estado.dataset)
            estado.prueba_reservada = evaluar_observaciones(estado.modelo, reserva)
        mostrar_metricas("Resultados de la prueba", estado.prueba_reservada, "prueba_reservada")
    except ValueError as error:
        st.error(str(error))


def evaluar_reserva():
    if estado.modelo is None:
        st.info("Entrena el modelo para evaluar las semanas reservadas.")
        return
    if estado.evaluacion is None:
        try:
            _, reserva = dividir(estado.dataset)
            resultado = evaluar(estado.modelo, reserva)
            guardar_evaluacion(*resultado[:2])
            estado.evaluacion = resultado
        except (ValueError, RuntimeError, OSError) as error:
            st.error(str(error))


def mostrar_metricas(titulo, resultado, clave_graficos):
    detalle, metricas = resultado[:2]
    st.subheader(titulo)
    modelo, referencia, diferencia = st.columns(3)
    modelo.metric("Error promedio del modelo", f"{metricas['mae']:.2f} raciones")
    mae_referencia = metricas.get("mae_referencia")
    referencia.metric("Error usando la demanda anterior",
                      "N/D" if mae_referencia is None else f"{mae_referencia:.2f} raciones")
    mejora = metricas.get("mejora_mae")
    ahorro = "N/D"
    if mejora is not None:
        sentido = "menos" if mejora >= 0 else "más"
        ahorro = f"{abs(mejora):.2f} raciones {sentido}" if mejora else "0 raciones"
    diferencia.metric("Diferencia frente a usar la demanda anterior", ahorro)
    st.caption("El error promedio indica por cuántas raciones se apartó la estimación de la demanda real, en promedio. Cuanto menor, mejor.")
    aviso = st.success if metricas["estado"] == "Dentro del límite" else st.warning
    aviso(f"{metricas['estado']} · {metricas['registros']} observaciones · Límite: {metricas['umbral_mae']} raciones de error promedio")
    st.caption(JUSTIFICACION)
    with st.expander(f"Cómo leer las métricas · {titulo}"):
        st.write("**MAE** es el error promedio mostrado arriba. Si una estimación fue de 100 raciones y la demanda real fue de 110, el error de esa fila es de 10 raciones.")
        st.write(f"**RMSE · {metricas['rmse']:.2f} raciones.** Da más peso a los errores grandes y se expresa en raciones.")
        st.write(f"**MSE · {metricas['mse']:.2f} raciones².** Promedia los errores al cuadrado. El RMSE es su raíz cuadrada.")
        r2 = "N/D" if metricas["r2"] is None else f"{metricas['r2']:.4f}"
        st.write(f"**R² · {r2}.** Compara el ajuste con usar siempre la demanda media. Un valor de 1 indica ajuste perfecto, 0 equivale a usar la media y un valor negativo indica peor ajuste. Con una sola observación no está disponible.")
    with st.expander(f"Detalle · {titulo}"):
        busqueda = {"prueba": "predicciones con demanda real",
                    "prueba_reservada": "datos de prueba"}.get(clave_graficos, "evaluación")
        tabla(detalle, busqueda)
        if len(detalle) > 1:
            demanda = px.line(
                detalle.rename(columns=ETIQUETAS), y=["Demanda real", "Demanda predicha"],
                labels={"index": "Observación", "value": "Raciones", "variable": "Serie"},
            )
            errores = px.bar(detalle, y="error_absoluto", labels={**ETIQUETAS, "index": "Observación"})
            st.plotly_chart(demanda, key=f"{clave_graficos}_demanda")
            st.plotly_chart(errores, key=f"{clave_graficos}_errores")
        if len(resultado) > 2:
            escenarios = resultado[2]
            st.caption(f"{escenarios.restricciones_cumplidas.sum()} de {len(escenarios)} escenarios cumplen las restricciones.")
            tabla(escenarios, "escenarios de oferta")


def mostrar_predicciones(predicciones):
    st.subheader("Predicciones")
    tabla(predicciones, "predicciones")
    with st.expander("Distribuir donaciones"):
        reparto_base = predicciones
        if "semana" in reparto_base:
            reparto_base = reparto_base.sort_values("semana", kind="stable", na_position="first")
        reparto_base = reparto_base.drop_duplicates("centro", keep="last")
        with st.form("form_distribucion"):
            centros = st.multiselect(
                "Centros a los que quieres donar", reparto_base.centro.tolist(),
                key=f"centros_donacion_{estado.generacion}",
            )
            oferta = st.number_input("Total de raciones a donar", min_value=0, max_value=LIMITE_ENTRADA,
                                     step=1, value=None, key=f"oferta_{estado.generacion}")
            if st.form_submit_button("Optimizar distribución"):
                try:
                    if not centros:
                        raise ValueError("Selecciona al menos un centro para donar.")
                    seleccion = reparto_base.loc[reparto_base.centro.isin(centros)]
                    reparto, resumen = optimizar(seleccion, oferta)
                    detalle = seleccion[["centro", *VARIABLES]].merge(reparto, on="centro", validate="one_to_one")
                    guardar_distribucion(detalle)
                    estado.distribucion = detalle, resumen
                except (ValueError, RuntimeError, OSError) as error:
                    estado.distribucion = None
                    st.error(str(error))
        if estado.distribucion:
            reparto, resumen = estado.distribucion
            cobertura = resumen["cobertura_general_pct"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Distribuidas", resumen["distribuidas"])
            c2.metric("Restantes", resumen["restantes"])
            c3.metric("Cobertura", "N/D" if cobertura is None else f"{cobertura:.1f} %")
            st.success("Restricciones cumplidas.")
            tabla(reparto.round({"cobertura_pct": 2}), "distribución")
            st.bar_chart(reparto.set_index("centro")[["demanda_estimada", "raciones_asignadas"]].rename(columns=ETIQUETAS))


def exportar():
    hojas = {}
    if estado.modelo is not None:
        hojas["Entrenamiento"], hojas["Reserva"] = dividir(estado.dataset)
    predicciones = predicciones_visibles()
    if not predicciones.empty:
        hojas["Predicciones"] = predicciones
    if estado.distribucion is not None:
        reparto, resumen = estado.distribucion
        hojas.update({"Distribución": reparto, "Resumen distribución": pd.DataFrame([resumen])})
    for nombre, resultado in [("Prueba", estado.prueba), ("Evaluación", estado.evaluacion)]:
        if resultado is not None:
            hojas[nombre] = resultado[0]
            hojas[f"Métricas {nombre}"] = pd.DataFrame([resultado[1]])
    if estado.evaluacion is not None:
        hojas["Escenarios"] = estado.evaluacion[2]
    if not hojas:
        return
    with st.expander("Exportar resultados"):
        izquierda, derecha = st.columns(2)
        with izquierda:
            nombre = st.selectbox("Tabla para el CSV", list(hojas))
            st.download_button("Descargar CSV", hojas[nombre].to_csv(index=False).encode("utf-8-sig"),
                               f"{nombre}.csv", "text/csv")
        with derecha:
            libro = BytesIO()
            with pd.ExcelWriter(libro, engine="openpyxl") as escritor:
                for nombre, datos in hojas.items():
                    datos.to_excel(escritor, sheet_name=nombre, index=False)
            st.download_button("Descargar Excel", libro.getvalue(), "resultados.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


if "generacion" not in estado or "registros_manuales" not in estado:
    inicializar()
if "listas" not in estado:
    estado.listas = {}
if estado.accion in {"Importar", "Probar", "Evaluar", "Limpiar", None}:
    estado.accion = "Entrenar"

st.title("NutriDistribución")
acciones = {"Entrenar": panel_entrenar, "Predecir": panel_predecir, "Prueba": panel_prueba}
botones = st.columns(4)
for columna, accion in zip(botones, acciones):
    columna.button(accion, on_click=estado.update, kwargs={"accion": accion}, width="stretch",
                   type="primary" if estado.accion == accion else "secondary")
botones[3].button("Limpiar", on_click=limpiar, width="stretch")
acciones[estado.accion]()

izquierda, derecha = st.columns(2)
izquierda.metric("Dataset de entrenamiento", estado.nombre or "Sin cargar")
derecha.metric("Modelo", "Entrenado" if estado.modelo is not None else "Sin entrenar")

if estado.accion == "Entrenar":
    if estado.modelo is not None and mostrar_panel("detalle del entrenamiento"):
        base, reserva = dividir(estado.dataset)
        st.caption(f"Entrenamiento: {len(base)} registros · Pruebas reservadas: {len(reserva)} registros.")
        tabla(base, "entrenamiento")
        tabla(pd.DataFrame({"Variable": [ETIQUETAS[columna] for columna in VARIABLES],
                           "Coeficiente": estado.modelo.coef_}))
        st.caption(f"Intercepto: {estado.modelo.intercept_:.4f}")
elif estado.accion == "Predecir":
    predicciones = predicciones_visibles()
    if not predicciones.empty and mostrar_panel("resultados", visible=True):
        mostrar_predicciones(predicciones)
        if estado.prueba is not None:
            mostrar_metricas("Métricas de las predicciones con demanda real", estado.prueba, "prueba")
        if estado.evaluacion is not None:
            mostrar_metricas("Métricas del modelo en las semanas reservadas", estado.evaluacion, "evaluacion")
        exportar()
