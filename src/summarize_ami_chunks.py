import json
import torch
import time
from pathlib import Path
from transformers import AutoTokenizer, T5ForConditionalGeneration

MODEL_PATH = r"D:\Meeting-Intelligence\models\fine_tuned_t5"

INPUT_DIR = Path(
    r"D:\Meeting-Intelligence\data\ami\processed\transcript_chunks"
)

OUTPUT_DIR = Path(
    r"D:\Meeting-Intelligence\outputs\summaries\ami_chunks"
)

MAX_INPUT_TOKENS = 384
MAX_NEW_TOKENS = 128

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(4)

print("Loading tokenizer...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

print("Loading fine-tuned T5 model...", flush=True)
model = T5ForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model.eval()
model.generation_config.max_length = None

meetings = ["ES2004a", "ES2004b", "ES2004c", "ES2004d"]

for meeting in meetings:

    input_file = INPUT_DIR / f"{meeting}_chunks.json"
    output_file = OUTPUT_DIR / f"{meeting}_summaries.json"

    with open(input_file, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if output_file.exists():
        with open(output_file, "r", encoding="utf-8") as file:
            results = json.load(file)
    else:
        results = []

    completed = {item["chunk_number"] for item in results}

    print(f"\n===== {meeting} =====", flush=True)
    print(f"Total chunks: {len(chunks)}", flush=True)
    print(f"Already completed: {len(completed)}", flush=True)

    for chunk in chunks:

        number = chunk["chunk_number"]

        if number in completed:
            continue

        print(f"\nSummarizing chunk {number}/{len(chunks)}...", flush=True)

        start_time = time.time()

        inputs = tokenizer(
            "summarize: " + chunk["text"],
            return_tensors="pt",
            truncation=True,
            max_length=MAX_INPUT_TOKENS
        )

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=4,
                length_penalty=1.5,
                do_sample=False
            )

        summary = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        result = {
            "meeting": meeting,
            "chunk_number": number,
            "start": chunk["start"],
            "end": chunk["end"],
            "source_text": chunk["text"],
            "summary": summary,
            "status": "UNVERIFIED",
            "generation_time_seconds": round(
                time.time() - start_time, 2
            )
        }

        results.append(result)
        results.sort(key=lambda item: item["chunk_number"])

        temporary_file = output_file.with_suffix(".tmp")

        with open(temporary_file, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2, ensure_ascii=False)

        temporary_file.replace(output_file)

        print("Summary:", summary, flush=True)
        print(
            f"Saved. Time: {result['generation_time_seconds']} seconds",
            flush=True
        )

    print(f"\nCompleted: {meeting}", flush=True)

print("\nAll AMI chunk summarization completed.", flush=True)
