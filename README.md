# 🔮 Prédiction des Ventes — Machine Learning + Dashboard Vite

[![CI](https://github.com/Stephen077j/prediction-ventes-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Stephen077j/prediction-ventes-ml/actions)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E)
![Vite](https://img.shields.io/badge/Vite-6-646CFF)
![React](https://img.shields.io/badge/React-18-61DAFB)
![License](https://img.shields.io/badge/license-MIT-green)

**FR** — Système de prévision des ventes pour commerces : un modèle de Machine Learning apprend les habitudes de vente (week-ends, fêtes, promotions, météo) et prédit le chiffre d'affaires des jours à venir. Dashboard interactif en **Vite + React**.

**EN** — Sales forecasting system for retail: an ML model learns sales patterns (weekends, holidays, promotions, weather) and predicts upcoming revenue. Interactive **Vite + React** dashboard.

---

## ✨ Ce que ça démontre

- 📊 **Pipeline ML complet** : génération de données → features engineering → entraînement → évaluation → serving
- ⏱️ **Validation temporelle** rigoureuse (on prédit les 90 derniers jours, jamais de fuite de données)
- 🥊 **Comparaison de modèles** : Gradient Boosting vs régression linéaire (baseline) — le meilleur est retenu automatiquement
- 🎯 Résultats : **R² 0.70, erreur moyenne ~25 700 Ar/jour** sur données de test
- ⚡ **API FastAPI** de prédiction + **dashboard Vite/React** avec graphique interactif (recharts)
- 🧪 Testé de bout en bout (données → modèle → API)

## 📸 Aperçu

Le modèle a appris tout seul les pics du week-end — visibles sur la prévision à 14 jours :

![Dashboard de prédiction des ventes](docs/screenshots/dashboard.png)

## 🚀 Démarrage rapide

```bash
git clone https://github.com/Stephen077j/prediction-ventes-ml.git
cd prediction-ventes-ml

# 1. Entraîner le modèle
pip install -r requirements.txt
python ml/generate_data.py
python ml/train.py

# 2. Lancer l'API
uvicorn api.main:app --reload   # http://localhost:8000

# 3. Lancer le dashboard (autre terminal)
cd frontend && npm install && npm run dev   # http://localhost:5173
```

## 🧪 Tests

```bash
pytest -v
```

## 🏗️ Architecture

```
ml/generate_data.py  →  ml/train.py  →  model.joblib
                                            │
Dashboard Vite/React  ←──  API FastAPI  ←───┘
   (graphique 7/14/30 j)    POST /api/predict
```

| Étape | Techno |
|---|---|
| Données & features | pandas, numpy (saisonnalité hebdo/annuelle, promos, pluie, tendance) |
| Modèles | scikit-learn — GradientBoostingRegressor vs LinearRegression |
| Serving | FastAPI (`/api/predict`, `/api/metrics`) |
| Dashboard | Vite + React + recharts |
| CI | GitHub Actions (pipeline ML + build frontend) |

## 📡 Exemple d'appel API

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"date_debut": "2026-07-08", "nb_jours": 7, "promotion": true}'
```

---

## 💼 Vous voulez prédire vos ventes, votre stock ou votre demande ?

J'adapte ce système à vos données réelles (historique de caisse, Excel, base de données) : prévision de ventes, de stock, détection d'anomalies.

**Joel Stephen** — Développeur Full-Stack & IA/ML
📧 bertin.andry@gmail.com · 🐙 [github.com/Stephen077j](https://github.com/Stephen077j)
