# NEXUS AI – retail supply-chain forecasting & live delivery tracking

Trains real models on Walmart M5 sales (or a labelled synthetic stand-in), then uses them inside a live simulation:
demand forecasts set reorder points, an ETA regressor and a delay classifier update every truck on the map each tick.

## Run (Windows, Python 3.12, VS Code terminal)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_m5.py      # optional: real M5 data (needs Kaggle API key), else put 3 CSVs in data/raw
python -m nexus.train              # trains + saves models/ on YOUR machine (1-3 min); also auto-runs on first start
python run.py                      # open http://127.0.0.1:8000
pytest
```
Without M5 files the app uses synthetic data and says so in the UI. Data needed in `data/raw`: `calendar.csv`, `sell_prices.csv`, `sales_train_evaluation.csv`.

## What is real
- **Demand models** (naive, linear, random forest, tuned HistGradientBoosting, LightGBM): lag/rolling/price/SNAP/event features, chronological train/val/test split, no target leakage, WAPE/MAE/RMSE/SMAPE/RMSSE/bias/R², q10–q90 intervals, permutation importance, automatic best-model choice.
- **ETA regressor + delay classifier**: trained on *simulated* logistics data (no public truck telemetry exists). The simulator uses the same physics, so the scores show the pipeline works, not real-world accuracy.
- **Live tracking**: simulated trucks on a Leaflet map, WebSocket updates, ETA and delay risk recomputed by the models every tick. Straight-line×1.25 distance is used instead of road routing.
- **Persistence**: shipments, events and state in SQLite (`data/nexus.db`), restored on restart.
- **Controls**: scenarios (festival, storm, traffic, supplier failure, DC shutdown, fuel), speed, pause/reset, AI vs reactive replenishment, one-click retrain.

## Tabs
Live Operations · Sales Performance (24 stores, regions, categories, profit ranking) · Warehouses & Suppliers (capacity, category stock, days of cover, supplier outages) · Market Predictor (28-day recursive demand forecast per state, seasonality, event/SNAP uplift, price what-if) · AI Models.
10 stores come from M5; 14 more are **simulated** (demand scaled from the M5 average). Warehouse/supplier numbers are simulated.

## Not built yet
Auth/roles, PostgreSQL, Docker, MLflow, LSTM/TFT/GNN/RL, OR-Tools routing, SHAP, drift monitoring, 500-store scale.

## Layout
`nexus/data.py` loading · `nexus/train.py` training · `nexus/sim.py` simulation · `nexus/api.py` FastAPI + WebSocket · `static/index.html` UI
