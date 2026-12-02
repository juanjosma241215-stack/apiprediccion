import os
import pickle

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

RUTA_MODELO = "modelo_consumo_agua.pkl"

app = FastAPI(
    title="API Predicción de Consumo de Agua",
    description="API REST basada en regresión lineal según el número de habitantes",
    version="1.0.0",
)

# 1. Datos, entrenamiento/guardado en .pkl y carga del modelo
datos = {
    "habitantes": [1, 2, 3, 4, 5, 6, 7, 8],
    "consumo": [5, 9, 13, 16, 21, 24, 29, 32],
}

df = pd.DataFrame(datos)
X = df[["habitantes"]]
y = df["consumo"]

if os.path.exists(RUTA_MODELO):
    with open(RUTA_MODELO, "rb") as archivo:
        modelo = pickle.load(archivo)
else:
    modelo = LinearRegression()
    modelo.fit(X, y)
    with open(RUTA_MODELO, "wb") as archivo:
        pickle.dump(modelo, archivo)

y_predicho = modelo.predict(X)
mae = float(mean_absolute_error(y, y_predicho))
r2 = float(modelo.score(X, y))
pendiente = float(modelo.coef_[0])
intercepto = float(modelo.intercept_)


# 2. Esquema de entrada para POST
class PrediccionRequest(BaseModel):
    habitantes: int = Field(..., gt=0, description="Número de habitantes en la vivienda")


# 3. Endpoints
@app.get("/", include_in_schema=False)
def ir_a_swagger():
    return RedirectResponse(url="/docs")


@app.get("/metricas")
def obtener_metricas():
    return {
        "pendiente": pendiente,
        "intercepto": intercepto,
        "error_absoluto_medio_mae": mae,
        "coeficiente_r2": r2,
    }


@app.get("/predecir")
def predecir_get(habitantes: int):
    if habitantes <= 0:
        return {"error": "El número de habitantes debe ser mayor que 0"}

    entrada = pd.DataFrame({"habitantes": [habitantes]})
    prediccion = float(modelo.predict(entrada)[0])

    return {
        "habitantes": habitantes,
        "consumo_estimado": round(prediccion, 2),
    }


@app.post("/predecir")
def predecir_post(payload: PrediccionRequest):
    entrada = pd.DataFrame({"habitantes": [payload.habitantes]})
    prediccion = float(modelo.predict(entrada)[0])

    return {
        "habitantes": payload.habitantes,
        "consumo_estimado": round(prediccion, 2),
    }