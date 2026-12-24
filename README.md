# Multi-Source Supply Chain & Freight Delay Simulator

Five modular layers:
1. Corridor synthesis & base trips
2. External signal ingestion (weather, calendar, hub congestion)
3. Probabilistic delay models (LightGBM classifier + quantile regressors)
4. Cost-vs-SLA Monte Carlo dispatch optimization
5. Interactive Streamlit dashboard

## Setup

```bash
pip install -r requirements.txt
```

## Build data and models

```bash
python scripts/build_data.py
python scripts/train_models.py
```

## Run dashboard

```bash
streamlit run dashboard/app.py
```

## Structure

- `config.py` - corridors, SLA/cost assumptions
- `data/` - corridor synthesis, trip generation, weather ingestion, features
- `models/` - training and inference
- `optimization/` - Monte Carlo engine
- `dashboard/` - Streamlit app
- `scripts/` - build/train entrypoints
