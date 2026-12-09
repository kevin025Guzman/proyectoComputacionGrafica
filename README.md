# Clasificador de Calidad de Cafe Oro (Vision + Aprendizaje Automatico)

Sistema web en Python y Streamlit para el analisis automatizado de muestras de cafe oro (verde), reemplazando el conteo manual grano por grano.

## Categorias de clasificacion

- **bueno**: color verde azulado o verde amarillento uniforme y forma ovalada completa.
- **negro**: intensidad (`V` en HSV) muy baja en casi toda la superficie del grano.
- **brocado**: presencia de orificios oscuros circulares causados por broca.
- **quebrado**: grano incompleto o fragmentado (baja solidez o menor area relativa).
- **manchado**: manchas oscuras o pardas localizadas sin ennegrecer todo el grano.

## Alcance implementado

### Nucleo obligatorio
- Captura controlada con deteccion automatica de referencia de escala (`24 mm`) y calibracion manual en `px/mm`.
- Segmentacion con umbralizacion de **Otsu** y **morfologia matematica** (apertura y cierre).
- Separacion de granos pegados con **transformada de distancia** y **watershed**.
- Medicion por grano: area (`px²` y `mm²`), eje mayor y menor, circularidad, solidez, color en **HSV** y deteccion de perforaciones.
- Clasificacion por **reglas explicitas** justificadas con histogramas.
- Reporte descargable por muestra en **CSV**.

### Nivel avanzado
- Banco etiquetado de **600 granos** (`120` por categoria, `>= 500`) en `data/banco_granos_features.csv`.
- Modelos **k-NN** y **Random Forest** en `scikit-learn` con validacion cruzada estratificada (`StratifiedKFold`), matrices de confusion y reporte por clase.
- Comparativa directa entre las **reglas del nucleo** y los modelos de aprendizaje automatico.
- Descriptores de textura con **matriz de coocurrencia (GLCM)** integrados al vector de caracteristicas.
- Interfaz web en **Streamlit** y descarga de reporte multi-hoja en **Excel (`.xlsx`)**.

## Configuracion con `.env`

Edita `.env` (o parte de `.env.example`) para ajustar rutas, referencia de escala en milimetros, kernels morfologicos, umbrales de reglas e hiperparametros de ML.

## Ejecucion local

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

## Pruebas automatizadas

```powershell
.\.venv\Scripts\python.exe -m pytest
```
