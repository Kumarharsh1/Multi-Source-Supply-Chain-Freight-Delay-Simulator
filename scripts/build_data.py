"""Build trips + features and save."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.generate_trips import generate_trips, save_trips
from data.features import build_features
from config import DATA_DIR

def main():
    df = generate_trips(22000)
    df = build_features(df)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DATA_DIR/"trips_features.parquet", index=False)
    print("saved", len(df), "rows")
    print(df["sla_breach"].value_counts().to_dict())

if __name__ == "__main__":
    main()
