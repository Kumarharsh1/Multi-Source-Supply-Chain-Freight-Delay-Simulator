"""Inference helpers."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, joblib
from config import ARTIFACTS_DIR

def load_models():
    clf = joblib.load(ARTIFACTS_DIR/"clf.joblib")
    q50 = joblib.load(ARTIFACTS_DIR/"q50.joblib")
    q90 = joblib.load(ARTIFACTS_DIR/"q90.joblib")
    q99 = joblib.load(ARTIFACTS_DIR/"q99.joblib")
    features = joblib.load(ARTIFACTS_DIR/"features.joblib")
    veh_map = joblib.load(ARTIFACTS_DIR/"veh_map.joblib")
    return clf, {"0.5":q50,"0.9":q90,"0.99":q99}, features, veh_map

def prepare_input(df, features, veh_map):
    df = df.copy()
    df["vehicle_code"] = df["vehicle_type"].map(veh_map).fillna(0).astype(int)
    for c in features:
        if c not in df.columns:
            df[c] = 0.0
    return df[features]

def predict(df):
    clf, qmodels, features, veh_map = load_models()
    X = prepare_input(df, features, veh_map)
    prob = clf.predict_proba(X)[:,1]
    q50 = qmodels["0.5"].predict(X)
    q90 = qmodels["0.9"].predict(X)
    q99 = qmodels["0.99"].predict(X)
    # separately trained quantile models can cross; keep q50 <= q90 <= q99
    q90 = np.maximum(q90, q50)
    q99 = np.maximum(q99, q90)
    out = df.copy()
    out["breach_prob"] = prob
    out["q50"] = q50
    out["q90"] = q90
    out["q99"] = q99
    return out
