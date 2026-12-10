# NutriDistribución

Proyecto final del grupo 4, tema 19, de Laboratorio de Inteligencia Artificial de UTESA. La aplicación estima la demanda semanal de raciones de los centros comunitarios y optimiza el reparto de las donaciones disponibles.

## Instalación en Windows

Instale Python 3.13 y abra una terminal en esta carpeta. Las versiones de las dependencias se fijaron a las utilizadas para verificar el proyecto. La instalación inicial requiere acceso a los paquetes de Python. La aplicación funciona por completo en el equipo una vez instalados.

```bash
pip install -r requirements.txt
streamlit run app.py
```

También puede ejecutar `iniciar.bat`. La aplicación se sirve en la interfaz local del equipo. La dirección habitual es `http://127.0.0.1:8501`.

## Uso

La pantalla principal reúne **Entrenar**, **Predecir** y **Limpiar**. Entrenamiento y predicción muestran sus propios datos. Usa los botones **Mostrar** y **Ocultar** para plegar el detalle del entrenamiento, la tabla de centros o los resultados. **Limpiar** restablece la sesión. Las tablas de detalle permiten buscar por centro, semana o cualquier valor.

1. **Entrenar.** Usa el formulario manual, el ejemplo incluido o selecciona **Dataset importado** para cargar un CSV o XLSX. Se validan las siete columnas del ejemplo y al menos dos semanas distintas. El modelo se ajusta al pulsar **Entrenar modelo** con el primer 75 % de las semanas observadas, redondeado hacia abajo. El resto se reserva para evaluar.
2. **Predecir.** Llena el formulario de **Un centro** o usa **Varios centros** para guardar cada centro con sus cantidades. La X oculta un centro y la lista permite recuperarlo. También puedes elegir **Importar dataset de prueba** y subir un CSV o XLSX con `centro`, `beneficiarios`, `familias` y `demanda_anterior`.
3. **Métricas y donaciones.** Si incluyes `demanda_real`, se calculan métricas para las filas que la tienen. Si falta, se muestran las métricas del modelo sobre las semanas reservadas. En **Distribuir donaciones** selecciona los centros e ingresa el total de raciones. **Exportar resultados** descarga las tablas disponibles en CSV o Excel.

## Archivos

| Ruta | Contenido |
| --- | --- |
| `app.py` | Interfaz Streamlit, estado de sesión, gráficos y exportaciones |
| `generar_dataset.py`, `datos.py` | Simulación con semilla 19, importación, validación y división |
| `modelo.py`, `optimizacion.py`, `evaluacion.py` | Regresión, optimización entera y pruebas reservadas |
| `datasets/` | Ejemplo y separación cronológica en CSV |
| `modelos/` | Modelo de ejemplo, reproducible con el entrenamiento desde la interfaz |
| `resultados/` | CSV y JSON de referencia, reemplazados al ejecutar las acciones correspondientes |
| `pruebas/` | Pruebas automatizadas |
| `documentacion/Informe_Tecnico.pdf` | Informe técnico actualizado con resultados y capturas de la pantalla única y el formulario manual |

Los CSV de la división se guardan al entrenar. Los archivos persistentes guardan la última operación exitosa de cada tipo. La interfaz trabaja con los resultados de la sesión actual y no recupera automáticamente artefactos de sesiones anteriores. Si se desea conservar una ejecución, conviene exportarla antes de cargar otro archivo.

## Reproducción y pruebas

```bash
python generar_dataset.py
python -m unittest discover -s pruebas -v
```

El ejemplo incluido se evaluó con un MAE de **10,47 raciones** sobre 30 observaciones reservadas. Su escala observada completa fue de 228 a 785 raciones por centro y semana. La distribución entregada se generó con los cinco centros de la tabla precargada de Predicción y una oferta de 1.600 raciones.
