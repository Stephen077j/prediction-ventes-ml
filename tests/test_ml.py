import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "ml"))

from fastapi.testclient import TestClient

from generate_data import generate
from train import train, FEATURES
from api.main import app

client = TestClient(app)


def test_generated_data_is_realistic():
    df = generate(days=400)
    assert len(df) == 400
    assert (df["ventes_ar"] > 0).all()
    # le week-end vend plus que le milieu de semaine
    weekend = df[df["jour_semaine"] >= 5]["ventes_ar"].mean()
    midweek = df[df["jour_semaine"] <= 2]["ventes_ar"].mean()
    assert weekend > midweek


def test_training_beats_baseline_and_saves_model():
    metrics = train()
    assert metrics["modele_retenu"] == "gradient_boosting"
    gb = metrics["resultats"]["gradient_boosting"]
    lr = metrics["resultats"]["regression_lineaire"]
    assert gb["mae_ariary"] < lr["mae_ariary"]  # le boosting bat la baseline
    assert gb["r2"] > 0.7


def test_api_predict():
    r = client.post("/api/predict", json={"date_debut": "2026-07-08", "nb_jours": 7})
    assert r.status_code == 200
    data = r.json()
    assert len(data["previsions"]) == 7
    assert all(p["ventes_prevues_ar"] > 0 for p in data["previsions"])
    assert data["total_periode_ar"] == sum(p["ventes_prevues_ar"] for p in data["previsions"])


def test_api_promotion_increases_sales():
    base = client.post("/api/predict", json={"date_debut": "2026-07-08", "nb_jours": 14}).json()
    promo = client.post("/api/predict", json={"date_debut": "2026-07-08", "nb_jours": 14, "promotion": True}).json()
    assert promo["total_periode_ar"] > base["total_periode_ar"]


def test_api_validation():
    r = client.post("/api/predict", json={"date_debut": "2026-07-08", "nb_jours": 500})
    assert r.status_code == 422
