"""Train models on built data."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from config import DATA_DIR
from models.train import train

def main():
    df = pd.read_parquet(DATA_DIR/"trips_features.parquet")
    train(df)

if __name__ == "__main__":
    main()
