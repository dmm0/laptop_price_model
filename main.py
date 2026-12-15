from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

# Permitir peticiones desde el frontend (HTML/JS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cargar el pipeline entrenado UNA sola vez al arrancar el servidor
modelo = joblib.load(r"modelo\modelo_laptops.joblib")

# Definir exactamente los campos que espera tu pipeline
class LaptopInput(BaseModel):
    Company: str
    TypeName: str
    Inches: float
    resolution_width: int
    resolution_height: int
    touchscreen: int
    IPS_panel: int
    cpu_brand: str
    cpu_name: str
    cpu_speed: float
    Ram: int
    memory_type: str
    primary_storage_gb: int
    gpu_brand: str
    gpu_name: str
    OpSys: str
    Weight: float

@app.post("/predecir")
def predecir_precio(datos: LaptopInput):
    # Convertir el JSON recibido a un DataFrame de 1 fila
    df_entrada = pd.DataFrame([datos.model_dump()])
    
    # Ejecutar predicción (el pipeline aplica escalado y One-Hot solo)
    prediccion = modelo.predict(df_entrada)[0]
    
    return {"precio_usd": round(float(prediccion), 2)}