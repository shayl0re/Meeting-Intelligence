import pandas as pd
from pathlib import Path

data_dir = Path(r"D:\Meeting-Intelligence\data\samsum")

for name in ["train", "validation", "test"]:
    df = pd.read_csv(data_dir / f"{name}.csv")

    print(f"\n===== {name.upper()} =====")
    print("Rows:", len(df))
    print("Missing values:", df.isnull().sum().to_dict())
    print("Duplicate IDs:", df["id"].duplicated().sum())
    print("Average dialogue words:", round(df["dialogue"].str.split().str.len().mean(), 1))
    print("Average summary words:", round(df["summary"].str.split().str.len().mean(), 1))
