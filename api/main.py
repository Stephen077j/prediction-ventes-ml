"""API de prévision des ventes — sert le modèle entraîné."""
import sys
from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent.parent / "ml"))
MODEL_PATH = Path(__file__).parent.parent / "ml" / "model.joblib"

app = FastAPI(title="Prédiction Ventes ML")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_bundle = None


def get_model():
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            from train import train  # entraîne à la volée si nécessaire
            train()
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


class PredictionIn(BaseModel):
    date_debut: date = Field(description="Premier jour à prédire")
    nb_jours: int = Field(7, ge=1, le=90, description="Nombre de jours à prédire")
    promotion: bool = Field(False, description="Promotion prévue sur la période")


def features_for(d: date, promotion: bool) -> dict:
    return {
        "date_ordinal": d.toordinal(),
        "jour_semaine": d.weekday(),
        "jour_annee": d.timetuple().tm_yday,
        "mois": d.month,
        "promotion": int(promotion),
        "pluie": 0,  # inconnu à l'avance — hypothèse neutre
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "model_ready": MODEL_PATH.exists()}


@app.get("/api/metrics")
def metrics():
    metrics_path = MODEL_PATH.parent / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(404, "Modèle pas encore entraîné — lancer ml/train.py")
    import json
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@app.post("/api/predict")
def predict(body: PredictionIn):
    bundle = get_model()
    days = [body.date_debut + timedelta(days=i) for i in range(body.nb_jours)]
    X = pd.DataFrame([features_for(d, body.promotion) for d in days])[bundle["features"]]
    preds = bundle["model"].predict(X)
    previsions = [
        {"date": d.isoformat(), "ventes_prevues_ar": round(float(p))}
        for d, p in zip(days, preds)
    ]
    return {
        "previsions": previsions,
        "total_periode_ar": sum(p["ventes_prevues_ar"] for p in previsions),
    }
