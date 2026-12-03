import pandas as pd
import ast
from pathlib import Path

folder = Path(r"D:\Meeting-Intelligence\data\samsum\processed")

for split in ["train", "validation", "test"]:
    path = folder / f"{split}.csv"
    df = pd.read_csv(path)

    print(f"\n===== {split.upper()} =====")
    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())

    sample = df.iloc[0]

    input_ids = ast.literal_eval(sample["input_ids"])
    attention_mask = ast.literal_eval(sample["attention_mask"])
    labels = ast.literal_eval(sample["labels"])

    print("Input token length:", len(input_ids))
    print("Attention mask length:", len(attention_mask))
    print("Label token length:", len(labels))
    print("Ignored label padding:", labels.count(-100))

    assert len(input_ids) == 384
    assert len(attention_mask) == 384
    assert len(labels) == 64
    assert len(input_ids) == len(attention_mask)

print("\nAll processed datasets passed verification.")
