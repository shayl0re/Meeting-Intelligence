import json
from pathlib import Path

CHUNK_DIR = Path(r"D:\Meeting-Intelligence\outputs\transcriptions\ES2004d_chunks")
OUTPUT_FILE = Path(r"D:\Meeting-Intelligence\outputs\transcriptions\ES2004d_whisper.json")

all_segments = []
all_text = []
languages = []

chunk_files = sorted(CHUNK_DIR.glob("ES2004d_chunk_*.json"))

if len(chunk_files) != 8:
    raise ValueError(f"Expected 8 chunk files, found {len(chunk_files)}")

for chunk_file in chunk_files:
    print(f"Reading {chunk_file.name}...")

    with open(chunk_file, "r", encoding="utf-8") as file:
        result = json.load(file)

    all_segments.extend(result["segments"])
    all_text.append(result["text"].strip())

    if result.get("language"):
        languages.append(result["language"])

all_segments.sort(key=lambda segment: segment["start"])

merged_result = {
    "text": " ".join(text for text in all_text if text),
    "segments": all_segments,
    "language": languages[0] if languages else "en"
}

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(merged_result, file, indent=2, ensure_ascii=False)

print("\nMerge completed.")
print(f"Chunks merged: {len(chunk_files)}")
print(f"Total segments: {len(all_segments)}")
print(f"Total characters: {len(merged_result['text'])}")
print(f"Saved: {OUTPUT_FILE}")
