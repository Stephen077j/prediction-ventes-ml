"""Génère un jeu de données synthétique de ventes journalières d'un commerce.

Le dataset simule 3 ans de ventes avec des motifs réalistes :
saisonnalité hebdomadaire (pics le week-end), saisonnalité annuelle
(fêtes de fin d'année), tendance de croissance, effet promotions et pluie.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).parent / "data" / "ventes.csv"


def generate(days: int = 365 * 3, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end="2026-06-30", periods=days, freq="D")

    day_of_week = dates.dayofweek
    day_of_year = dates.dayofyear

    base = 300_000  # Ariary / jour
    trend = np.linspace(0, 120_000, days)  # croissance du commerce
    weekly = np.where(day_of_week >= 5, 90_000, 0) + np.where(day_of_week == 4, 40_000, 0)
    yearly = 80_000 * np.exp(-0.5 * ((day_of_year - 358) / 12) ** 2)  # fêtes de fin d'année

    promo = rng.random(days) < 0.1
    promo_effect = np.where(promo, 70_000, 0)

    rain = rng.random(days) < 0.25
    rain_effect = np.where(rain, -50_000, 0)

    noise = rng.normal(0, 30_000, days)

    sales = np.maximum(base + trend + weekly + yearly + promo_effect + rain_effect + noise, 50_000)

    return pd.DataFrame({
        "date": dates,
        "date_ordinal": dates.map(pd.Timestamp.toordinal),
        "jour_semaine": day_of_week,
        "jour_annee": day_of_year,
        "mois": dates.month,
        "promotion": promo.astype(int),
        "pluie": rain.astype(int),
        "ventes_ar": sales.round(0),
    })


if __name__ == "__main__":
    DATA_PATH.parent.mkdir(exist_ok=True)
    df = generate()
    df.to_csv(DATA_PATH, index=False)
    print(f"{len(df)} jours de ventes générés -> {DATA_PATH}")
