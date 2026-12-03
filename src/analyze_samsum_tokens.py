import pandas as pd
from pathlib import Path
from transformers import AutoTokenizer

DATA_DIR = Path(r"D:\Meeting-Intelligence\data\samsum")
MODEL_NAME = "google-t5/t5-small"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    cache_dir=r"D:\ML-Cache\huggingface\hub"
)

train = pd.read_csv(DATA_DIR / "train.csv")

dialogue_lengths = []
summary_lengths = []

for _, row in train.iterrows():
    dialogue = "summarize: " + str(row["dialogue"])
    summary = str(row["summary"])

    dialogue_lengths.append(
        len(tokenizer.encode(dialogue, truncation=False))
    )
    summary_lengths.append(
        len(tokenizer.encode(summary, truncation=False))
    )

print("===== TOKEN LENGTH ANALYSIS =====")
print("Training examples:", len(train))

for name, values in [
    ("Dialogue", dialogue_lengths),
    ("Summary", summary_lengths)
]:
    series = pd.Series(values)
    print(f"\n{name}:")
    print("Average:", round(series.mean(), 1))
    print("Median:", int(series.median()))
    print("90th percentile:", int(series.quantile(0.90)))
    print("95th percentile:", int(series.quantile(0.95)))
    print("Maximum:", int(series.max()))

print("\n===== SAMPLE TRAINING EXAMPLE =====")
print("\nDialogue:")
print(train.iloc[0]["dialogue"])
print("\nReference summary:")
print(train.iloc[0]["summary"])
