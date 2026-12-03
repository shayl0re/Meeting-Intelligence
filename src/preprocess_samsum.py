import pandas as pd
from pathlib import Path
from transformers import AutoTokenizer

DATA_DIR = Path(r"D:\Meeting-Intelligence\data\samsum")
OUTPUT_DIR = Path(r"D:\Meeting-Intelligence\data\samsum\processed")
CACHE_DIR = r"D:\ML-Cache\huggingface\hub"

MODEL_NAME = "google-t5/t5-small"
MAX_INPUT_LENGTH = 384
MAX_TARGET_LENGTH = 64

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    cache_dir=CACHE_DIR
)

for split in ["train", "validation", "test"]:
    print(f"\nProcessing {split}...")

    df = pd.read_csv(DATA_DIR / f"{split}.csv")

    inputs = [
        "summarize: " + str(dialogue)
        for dialogue in df["dialogue"]
    ]

    targets = df["summary"].astype(str).tolist()

    tokenized_inputs = tokenizer(
        inputs,
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        padding="max_length"
    )

    tokenized_targets = tokenizer(
        text_target=targets,
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
        padding="max_length"
    )

    records = []

    for i in range(len(df)):
        labels = tokenized_targets["input_ids"][i]

        # Ignore padding tokens when calculating training loss.
        labels = [
            token if token != tokenizer.pad_token_id else -100
            for token in labels
        ]

        records.append({
            "id": str(df.iloc[i]["id"]),
            "input_ids": tokenized_inputs["input_ids"][i],
            "attention_mask": tokenized_inputs["attention_mask"][i],
            "labels": labels
        })

    output_file = OUTPUT_DIR / f"{split}.csv"
    pd.DataFrame(records).to_csv(output_file, index=False)

    print("Examples:", len(records))
    print("Saved:", output_file)

print("\nSAMSum preprocessing completed.")
