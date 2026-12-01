import os

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from model_pipeline import load_model

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")

app = FastAPI(title="Adult Income Prediction API", version="0.1.0")

try:
    model = load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
except Exception as e:
    model = None
    print(f"Erreur de chargement du modèle ({MODEL_PATH}) : {e}")

FEATURES = [
    "education-num", "relationship", "age", "hours-per-week",
    "capital-gain", "sex", "marital-status", "capital-loss",
]


class Features(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "education-num": 1.1347771179337267,
                "relationship": -0.2778636396191247,
                "age": 0.03038994794459854,
                "hours-per-week": -0.035663739369528685,
                "capital-gain": 0.14829174453194868,
                "sex": 0.703019565701338,
                "marital-status": 0.9218574525043721,
                "capital-loss": -0.21674317109092342,
            }
        },
    )

    education_num: float = Field(alias="education-num")
    relationship: float
    age: float
    hours_per_week: float = Field(alias="hours-per-week")
    capital_gain: float = Field(alias="capital-gain")
    sex: float
    marital_status: float = Field(alias="marital-status")
    capital_loss: float = Field(alias="capital-loss")


def predict(features: Features):
    if model is None:
        raise RuntimeError(f"Modèle non chargé. Vérifiez MODEL_PATH = {MODEL_PATH}")
    data = features.model_dump(by_alias=True)
    X = np.array([[data[name] for name in FEATURES]])
    pred = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0][pred])
    return pred, proba


@app.get("/")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict_route(features: Features):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.

    Args:
        features (dict): Un dictionnaire contenant les caractéristiques.
    Returns:
        dict: Un dictionnaire avec la prédiction du modèle.
    Raises:
        HTTPException: Si une erreur survient pendant la prédiction.
    """
    try:
        pred, proba = predict(features)
        return {"prediction": pred, "probability": round(proba, 4)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {e}")
