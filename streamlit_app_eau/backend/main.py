from pathlib import Path
from typing import Dict
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

app = FastAPI(title="Water Potability Local Backend")

ROOT = Path(__file__).resolve().parent.parent
DATA_PATHS = [
    ROOT / "storage" / "preprocessed_water_potability.csv",
    ROOT / "storage" / "preprocessed_data.csv",
    ROOT / "storage" / "data.csv",
]

FEATURES = [
    "Ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
]

class WaterMetrics(BaseModel):
    Ph: float
    Hardness: float
    Solids: float
    Chloramines: float
    Sulfate: float
    Conductivity: float
    Organic_carbon: float
    Trihalomethanes: float
    Turbidity: float

def load_data() -> pd.DataFrame:
    for path in DATA_PATHS:
        if path.exists():
            return pd.read_csv(path)
    raise FileNotFoundError("No CSV found in storage folder.")

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for c in df.columns:
        clean = c.strip()
        if clean.lower() == "ph":
            rename[c] = "Ph"
        elif clean.lower() == "organic_carbon":
            rename[c] = "Organic_carbon"
    return df.rename(columns=rename)

def train_model():
    df = normalize_columns(load_data()).dropna()
    if "Potability" not in df.columns:
        raise ValueError("Potability target column not found.")
    X = df[FEATURES]
    y = df["Potability"]
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model, df

model, df_cache = train_model()

@app.get("/")
def read_root():
    return {"message": "Water Potability local API is running."}

@app.get("/get_entities/{entity_id}")
def get_entities(entity_id: str):
    rows = df_cache[FEATURES].dropna().reset_index(drop=True)

    try:
        number = int(entity_id.split(":")[-1])
    except:
        number = 1

    index = (number - 1) % len(rows)

    sample = rows.iloc[index].to_dict()
    sample["id"] = entity_id
    sample["type"] = "WaterPotabilityMetrics"
    return sample

#def get_entities(entity_id: str) -> Dict:
    #sample = df_cache[FEATURES].dropna().iloc[0].to_dict()
    #sample["id"] = entity_id
    #sample["type"] = "WaterPotabilityMetrics"
    #return sample

@app.post("/prediction")
def get_potability(data: WaterMetrics):
    row = [[
        data.Ph, data.Hardness, data.Solids, data.Chloramines, data.Sulfate,
        data.Conductivity, data.Organic_carbon, data.Trihalomethanes, data.Turbidity
    ]]
    pred = int(model.predict(row)[0])
    return "Potable" if pred == 1 else "Not Potable"

@app.patch("/prediction/{entity_id}/{potability}")
def notify_prediction(entity_id: str, potability: str):
    return {"id": entity_id, "updated_potability": potability, "status": "ok"}