"""Train probabilistic delay models: classifier (SLA breach) + quantile regressors."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, mean_absolute_error
from config import DATA_DIR, ARTIFACTS_DIR, RANDOM_SEED

FEATURES = [
    "distance_km","base_duration_hr","sla_hours","loading_queue_hr","toll_delay_hr",
    "overnight_penalty_hr","monsoon_mult","festival_mult","is_holiday","hub_congestion",
    "precip_6h","wind_6h","vis_6h","precip_24h","wind_24h","vis_24h","temp_2m",
    "hour","dow","month","is_weekend","hub_cong_12h","vehicle_code",
]
TARGET_CLS = "sla_breach"
TARGET_REG = "actual_hours"


def prepare(df):
    df = df.copy()
    # vehicle code
    veh_map = {v:i for i,v in enumerate(sorted(df["vehicle_type"].unique()))}
    df["vehicle_code"] = df["vehicle_type"].map(veh_map)
    # ensure features exist
    for c in FEATURES:
        if c not in df.columns:
            df[c] = 0.0
    df = df.sort_values("dispatch_time").reset_index(drop=True)
    return df, veh_map


def time_split(df, train_frac=0.7, val_frac=0.15):
    n = len(df)
    tr = int(n*train_frac); va = int(n*(train_frac+val_frac))
    return df.iloc[:tr], df.iloc[tr:va], df.iloc[va:]


def train(df):
    df, veh_map = prepare(df)
    tr, va, te = time_split(df)
    Xtr = tr[FEATURES]; Xva = va[FEATURES]; Xte = te[FEATURES]
    ytr_c = tr[TARGET_CLS]; yva_c = va[TARGET_CLS]; yte_c = te[TARGET_CLS]
    ytr_r = tr[TARGET_REG]; yva_r = va[TARGET_REG]; yte_r = te[TARGET_REG]

    # classifier
    clf = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_SEED, verbose=-1)
    clf.fit(Xtr, ytr_c, eval_set=[(Xva, yva_c)], callbacks=[lgb.early_stopping(30, verbose=False)])
    proba = clf.predict_proba(Xte)[:,1]
    auc = roc_auc_score(yte_c, proba)
    print("classifier AUC:", round(auc,4))

    # quantile regressors
    quantiles = [0.5, 0.9, 0.99]
    q_models = {}
    for q in quantiles:
        m = lgb.LGBMRegressor(
            objective="quantile", alpha=q,
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_SEED, verbose=-1)
        m.fit(Xtr, ytr_r, eval_set=[(Xva, yva_r)], callbacks=[lgb.early_stopping(30, verbose=False)])
        pred = m.predict(Xte)
        pinball = np.mean(np.where(yte_r >= pred, q*(yte_r-pred), (1-q)*(pred-yte_r)))
        print(f"quantile {q} pinball: {pinball:.3f}")
        q_models[q] = m

    # save
    joblib.dump(clf, ARTIFACTS_DIR/"clf.joblib")
    for q,m in q_models.items():
        joblib.dump(m, ARTIFACTS_DIR/f"q{int(q*100)}.joblib")
    joblib.dump(veh_map, ARTIFACTS_DIR/"veh_map.joblib")
    joblib.dump(FEATURES, ARTIFACTS_DIR/"features.joblib")
    # save test set for eval
    te.to_parquet(DATA_DIR/"test_set.parquet", index=False)
    print("models saved")
    return clf, q_models, veh_map, FEATURES


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data.features import build_features
    from data.generate_trips import generate_trips
    df = generate_trips(22000)
    df = build_features(df)
    train(df)
