"""Pruebas reproducibles del flujo y los casos límite."""
import itertools
import unittest
from fractions import Fraction
from io import BytesIO

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from datos import COLUMNAS, VARIABLES, dividir, importar, validar
from evaluacion import UMBRAL_MAE, evaluar
from generar_dataset import generar_dataset
from modelo import entrenar, predecir
from optimizacion import optimizar


class SistemaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datos = generar_dataset()
        cls.base, cls.pruebas = dividir(cls.datos)
        cls.modelo = entrenar(cls.base)

    def test_dataset_cronologico_y_reproducible(self):
        pd.testing.assert_frame_equal(self.datos, generar_dataset())
        self.assertEqual(self.datos.shape, (120, 7))
        self.assertEqual(self.datos.id_registro.nunique(), 120)
        self.assertEqual(self.datos.groupby("semana").centro.nunique().tolist(), [5] * 24)
        self.assertEqual((len(self.base), len(self.pruebas)), (90, 30))
        self.assertEqual(self.base.semana.unique().tolist(), list(range(1, 19)))
        self.assertEqual(self.pruebas.semana.unique().tolist(), list(range(19, 25)))
        self.assertFalse(set(self.base.id_registro) & set(self.pruebas.id_registro))

    def test_lectura_csv_excel(self):
        csv = BytesIO(self.datos.to_csv(index=False).encode("utf-8"))
        excel = BytesIO()
        self.datos.to_excel(excel, index=False, engine="openpyxl")
        excel.seek(0)
        for archivo, nombre in [(csv, "datos.csv"), (excel, "datos.XLSX")]:
            datos, errores = validar(importar(archivo, nombre))
            self.assertEqual(errores, [])
            pd.testing.assert_frame_equal(datos, self.datos)
        with self.assertRaises(ValueError):
            importar(BytesIO(), "datos.txt")

    def test_validaciones(self):
        casos = [
            (pd.DataFrame(columns=COLUMNAS), "vacío"),
            (self.datos.drop(columns="centro"), "Columnas faltantes"),
            (pd.concat([self.datos.iloc[:119], self.datos.iloc[:1]]), "duplicadas"),
            (self.datos.assign(beneficiarios=-1), "beneficiarios"),
            (self.datos.assign(familias="texto"), "familias"),
            (self.datos.assign(centro=" "), "faltantes"),
            (self.datos.iloc[:5], "dos semanas distintas"),
            (self.datos.assign(familias=self.datos.beneficiarios + 1), "no puede superar"),
            (self.datos.assign(demanda_anterior=self.datos.demanda_anterior + 1), "semana previa"),
        ]
        for datos, mensaje in casos:
            with self.subTest(mensaje=mensaje):
                limpia, errores = validar(datos)
                self.assertIsNone(limpia)
                self.assertIn(mensaje, " ".join(errores))

    def test_ajuste_sin_pruebas_y_predicciones(self):
        referencia = LinearRegression().fit(self.base[VARIABLES], self.base.demanda_real)
        np.testing.assert_allclose(self.modelo.coef_, referencia.coef_)
        self.assertAlmostEqual(self.modelo.intercept_, referencia.intercept_)
        with self.assertRaises(ValueError):
            entrenar(self.datos.iloc[:0])
        entradas = self.pruebas.iloc[:5]
        pronostico = predecir(self.modelo, entradas)
        self.assertTrue((pronostico.demanda_estimada >= 0).all())
        self.assertEqual(pronostico.demanda_estimada.dtype.kind, "i")
        with self.assertRaises(ValueError):
            predecir(None, entradas)
        with self.assertRaises(ValueError):
            predecir(self.modelo, entradas.assign(familias=None))
        with self.assertRaises(ValueError):
            predecir(self.modelo, entradas.assign(familias=0.5))

    def test_optimos_contra_enumeracion(self):
        """Verifica ambos objetivos contra soluciones enumeradas en instancias pequeñas."""
        for demanda in [(2, 5, 0), (3, 5, 7), (0, 0, 0), (4, 6, 8)]:
            tabla = pd.DataFrame({"centro": ["A", "B", "C"], "demanda_estimada": demanda})
            for oferta in range(sum(demanda) + 2):
                with self.subTest(demanda=demanda, oferta=oferta):
                    def objetivo(solucion):
                        cobertura = min(
                            (Fraction(x, d) for x, d in zip(solucion, demanda) if d),
                            default=Fraction(0),
                        )
                        return cobertura, sum(solucion)

                    esperado = max(
                        objetivo(solucion)
                        for solucion in itertools.product(*(range(d + 1) for d in demanda))
                        if sum(solucion) <= oferta
                    )
                    resultado, resumen = optimizar(tabla, oferta)
                    self.assertEqual(objetivo(resultado.raciones_asignadas), esperado)
                    self.assertTrue(resumen["restricciones_cumplidas"])
                    self.assertTrue(resultado.loc[tabla.demanda_estimada.eq(0), "cobertura_pct"].isna().all())
        with self.assertRaises(ValueError):
            optimizar(pd.DataFrame(), 5)
        with self.assertRaises(ValueError):
            optimizar(tabla, -1)

    def test_evaluacion_escenarios_y_mae(self):
        detalle, metricas, escenarios = evaluar(self.modelo, self.pruebas)
        self.assertEqual(len(detalle), 30)
        self.assertEqual(metricas["mae"], detalle.error_absoluto.mean())
        self.assertEqual(metricas["mae_referencia"], detalle.error_demanda_anterior.mean())
        self.assertAlmostEqual(metricas["mejora_mae"], metricas["mae_referencia"] - metricas["mae"])
        self.assertTrue({"id_registro", *VARIABLES}.issubset(detalle.columns))
        self.assertEqual(UMBRAL_MAE, 20)
        self.assertEqual(metricas["estado"], "Dentro del límite")
        self.assertEqual(len(escenarios), 18)
        self.assertTrue(escenarios.restricciones_cumplidas.all())
        self.assertTrue((escenarios.distribuidas <= escenarios.disponibles).all())
        self.assertTrue((escenarios.distribuidas <= escenarios.demanda).all())
        self.assertTrue((escenarios.loc[escenarios.escenario.eq("Excedente"), "restantes"] > 0).all())

    def test_tamanos_variables_y_semanas_incompletas(self):
        extendido = pd.concat([
            self.datos, self.datos.assign(centro="Anexo " + self.datos.centro, id_registro="A" + self.datos.id_registro)
        ], ignore_index=True)
        parcial = self.datos.query("semana <= 7 and centro != 'Los Jardines'").drop(index=[0, 10], errors="ignore")
        for candidato in [extendido, parcial]:
            with self.subTest(filas=len(candidato)):
                limpio, errores = validar(candidato)
                self.assertFalse(errores)
                base, reserva = dividir(limpio)
                self.assertEqual(len(base) + len(reserva), len(candidato))
                self.assertLess(base.semana.max(), reserva.semana.min())
                self.assertEqual(base.semana.nunique(), 3 * limpio.semana.nunique() // 4)
                detalle, metricas, escenarios = evaluar(entrenar(base), reserva)
                self.assertEqual(len(detalle), len(reserva))
                self.assertEqual(metricas["registros"], len(reserva))
                self.assertEqual(len(escenarios), 3 * reserva.semana.nunique())

    def test_prediccion_de_archivo_con_y_sin_demanda_real(self):
        from unittest.mock import patch
        from streamlit.testing.v1 import AppTest

        with patch("datos.guardar_division"), patch("modelo.guardar_modelo"), patch("evaluacion.guardar_evaluacion"):
            app = AppTest.from_file("app.py").run()

            def pulsar(nombre):
                next(boton for boton in app.button if boton.label == nombre).click().run()
                self.assertFalse(app.exception)

            pulsar("Entrenar")
            app.radio[0].set_value("Dataset de ejemplo").run()
            pulsar("Entrenar modelo")
            pulsar("Predecir")
            app.radio[0].set_value("Importar dataset de prueba").run()
            for con_real in [True, False]:
                with self.subTest(con_real=con_real):
                    datos = self.pruebas if con_real else self.pruebas.drop(columns="demanda_real")
                    archivo = datos.to_csv(index=False).encode("utf-8")
                    app.get("file_uploader")[0].set_value(("reserva.csv", archivo, "text/csv"))
                    pulsar("Predecir demanda")
                    self.assertEqual(len(app.session_state.predicciones), 30)
                    self.assertEqual(app.session_state.prueba is not None, con_real)
                    self.assertEqual(app.session_state.evaluacion is not None, not con_real)
                    self.assertEqual(len(app.get("plotly_chart")), 2)

            pulsar("Prueba")
            self.assertFalse(app.get("file_uploader"))
            self.assertFalse(app.radio)
            detalle, metricas = app.session_state.prueba_reservada
            self.assertEqual(detalle.id_registro.tolist(), self.pruebas.id_registro.tolist())
            self.assertEqual(metricas["mae"], detalle.error_absoluto.mean())
            self.assertEqual(len(app.get("plotly_chart")), 2)
            self.assertTrue(any("250 a 650" in texto.value for texto in app.caption))
            self.assertTrue(any("Dentro del límite" in mensaje.value for mensaje in app.success))

            pulsar("Predecir")
            app.radio[0].set_value("Importar dataset de prueba").run()
            caso = self.pruebas.iloc[:1].assign(demanda_real=10_000)
            app.get("file_uploader")[0].set_value(("error_alto.csv", caso.to_csv(index=False).encode(), "text/csv"))
            pulsar("Predecir demanda")
            self.assertTrue(any("Revisar" in mensaje.value for mensaje in app.warning))
            self.assertGreater(app.session_state.prueba[1]["mae"], UMBRAL_MAE)

    def test_importar_solo_valida_hasta_confirmar_entrenamiento(self):
        from unittest.mock import patch
        from streamlit.testing.v1 import AppTest

        archivo = self.datos.to_csv(index=False).encode("utf-8")
        with (
            patch("modelo.entrenar", wraps=entrenar) as ajuste,
            patch("datos.guardar_division") as guardar_csv,
            patch("modelo.guardar_modelo") as guardar_joblib,
        ):
            app = AppTest.from_file("app.py").run()

            def pulsar(nombre):
                next(boton for boton in app.button if boton.label == nombre).click().run()
                self.assertFalse(app.exception)

            pulsar("Entrenar")
            app.radio[0].set_value("Dataset importado").run()
            app.get("file_uploader")[0].set_value(("ejemplo.csv", archivo, "text/csv"))
            pulsar("Cargar archivo")
            self.assertEqual(len(app.session_state.dataset), 120)
            self.assertIsNone(app.session_state.modelo)
            self.assertNotIn("Mostrar detalle del entrenamiento", [boton.label for boton in app.button])
            pulsar("Entrenar")
            self.assertEqual(app.radio[0].value, "Dataset importado")
            self.assertNotIn("Mostrar detalle del entrenamiento", [boton.label for boton in app.button])
            ajuste.assert_not_called()
            guardar_csv.assert_not_called()
            guardar_joblib.assert_not_called()

            pulsar("Entrenar modelo")
            ajuste.assert_called_once()
            guardar_csv.assert_called_once()
            guardar_joblib.assert_called_once()
            self.assertIsNotNone(app.session_state.modelo)
            self.assertFalse(app.dataframe)
            pulsar("Mostrar detalle del entrenamiento")
            self.assertEqual(len(app.dataframe[0].value), 90)
            pulsar("Ocultar detalle del entrenamiento")
            self.assertFalse(app.dataframe)
            pulsar("Mostrar detalle del entrenamiento")
            self.assertEqual(len(app.dataframe[0].value), 90)

            pulsar("Entrenar")
            app.radio[0].set_value("Dataset importado").run()
            app.get("file_uploader")[0].set_value(("otro.csv", archivo, "text/csv"))
            pulsar("Cargar archivo")
            self.assertIsNone(app.session_state.modelo)
            self.assertNotIn("Mostrar detalle del entrenamiento", [boton.label for boton in app.button])
            ajuste.assert_called_once()
            guardar_csv.assert_called_once()
            guardar_joblib.assert_called_once()



if __name__ == "__main__":
    unittest.main()
