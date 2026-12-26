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

## Live mode

| Signal | Source | Key |
|---|---|---|
| Weather (optional, preferred) | OpenWeather current weather | free key, `OPENWEATHER_API_KEY` |
| Weather | Open-Meteo, then MET Norway as backup | none |
| Traffic (truck routing) | TomTom Routing API | free, from https://developer.tomtom.com |

Set the key as an environment variable, never in the code:

```bash
export TOMTOM_API_KEY=your_key        # Windows PowerShell: $env:TOMTOM_API_KEY="your_key"
```

On Streamlit Community Cloud, add `TOMTOM_API_KEY = "your_key"` under the app's secrets.
On Render, add it as an environment variable.

The **Live road** view shows rain, wind, fog, clouds and traffic for the chosen road. Its light
follows India time (morning, afternoon, evening, night), with buttons to preview each one, and
scrolling over it switches between the Side, Driver and Drone views.

Limitations: the delay models are trained on synthetic shipment history, loading and toll
delays are user-set estimates, and only fixed-date national holidays apply in live mode.

## Deploy on Render

`render.yaml` is included. In Render choose **New > Blueprint**, pick this repository and
enter your TomTom key when asked. Netlify cannot run this app: it needs a running Python server.

## Tests

```bash
pip install pytest
pytest
```

## Run dashboard

```bash
streamlit run dashboard/app.py
```
