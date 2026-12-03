import json
from pathlib import Path
from transformers import AutoTokenizer

MODEL_PATH = r"D:\Meeting-Intelligence\models\fine_tuned_t5"
INPUT_DIR = Path(r"D:\Meeting-Intelligence\outputs\transcriptions")
OUTPUT_DIR = Path(r"D:\Meeting-Intelligence\data\ami\processed\transcript_chunks")

MAX_TOKENS = 300

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

for meeting in ["ES2004a", "ES2004b", "ES2004c", "ES2004d"]:

    input_file = INPUT_DIR / f"{meeting}_whisper.json"

    with open(input_file, "r", encoding="utf-8") as file:
        transcript = json.load(file)

    chunks = []
    current_segments = []
    current_text = ""

    for segment in transcript["segments"]:

        segment_text = segment["text"].strip()

        if not segment_text:
            continue

        candidate = (current_text + " " + segment_text).strip()

        token_count = len(
            tokenizer(
                "summarize: " + candidate,
                add_special_tokens=True
            )["input_ids"]
        )

        if current_segments and token_count > MAX_TOKENS:

            chunks.append({
                "chunk_number": len(chunks) + 1,
                "start": current_segments[0]["start"],
                "end": current_segments[-1]["end"],
                "text": current_text,
                "token_count": len(
                    tokenizer(
                        "summarize: " + current_text
                    )["input_ids"]
                )
            })

            current_segments = [segment]
            current_text = segment_text

        else:
            current_segments.append(segment)
            current_text = candidate

    if current_segments:
        chunks.append({
            "chunk_number": len(chunks) + 1,
            "start": current_segments[0]["start"],
            "end": current_segments[-1]["end"],
            "text": current_text,
            "token_count": len(
                tokenizer(
                    "summarize: " + current_text
                )["input_ids"]
            )
        })

    output_file = OUTPUT_DIR / f"{meeting}_chunks.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=2, ensure_ascii=False)

    print(
        f"{meeting}: {len(chunks)} chunks | "
        f"Maximum chunk tokens: {max(c['token_count'] for c in chunks)}"
    )

    print(f"Saved: {output_file}")

print("\nAMI transcript chunking completed.")
