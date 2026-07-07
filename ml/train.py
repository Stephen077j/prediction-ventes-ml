"""Entraîne le modèle de prévision des ventes et sauvegarde le meilleur.

Compare une régression linéaire (baseline) à un Gradient Boosting,
évalue sur les 90 derniers jours (validation temporelle, pas de fuite
de données), puis sauvegarde le meilleur modèle avec ses métriques.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

from generate_data import DATA_PATH, generate

MODEL_PATH = Path(__file__).parent / "model.joblib"
METRICS_PATH = Path(__file__).parent / "metrics.json"

FEATURES = ["date_ordinal", "jour_semaine", "jour_annee", "mois", "promotion", "pluie"]
TARGET = "ventes_ar"


def load_data() -> pd.DataFrame:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH, parse_dates=["date"])
    return generate()


def train() -> dict:
    df = load_data()

    # validation temporelle : on prédit les 90 derniers jours
    train_df, test_df = df.iloc[:-90], df.iloc[-90:]
    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]

    candidates = {
        "regression_lineaire": LinearRegression(),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
    }

    results = {}
    best_name, best_model, best_mae = None, None, float("inf")
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, pred)
        results[name] = {
            "mae_ariary": round(mae),
            "r2": round(r2_score(y_test, pred), 3),
        }
        if mae < best_mae:
            best_name, best_model, best_mae = name, model, mae

    metrics = {"modele_retenu": best_name, "resultats": results}
    joblib.dump({"model": best_model, "features": FEATURES}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    m = train()
    print(json.dumps(m, indent=2, ensure_ascii=False))
