
import whisper
import json
import gc
import time
from pathlib import Path

MODEL_DIR = r"D:\Meeting-Intelligence\models\whisper"
AUDIO_DIR = Path(r"D:\Meeting-Intelligence\data\ami\amicorpus")
OUTPUT_DIR = Path(r"D:\Meeting-Intelligence\outputs\transcriptions")

meetings = ["ES2004b", "ES2004c", "ES2004d"]

print("Loading Whisper small model...", flush=True)
model = whisper.load_model("small", download_root=MODEL_DIR)

for meeting in meetings:
    audio_path = AUDIO_DIR / meeting / "audio" / f"{meeting}.Mix-Headset.wav"
    output_path = OUTPUT_DIR / f"{meeting}_whisper.json"

    if output_path.exists():
        print(f"\nSkipping {meeting}: output already exists.", flush=True)
        continue

    print(f"\nStarting {meeting}...", flush=True)
    start_time = time.time()

    try:
        result = model.transcribe(
            str(audio_path),
            language="en",
            task="transcribe",
            fp16=False,
            verbose=False
        )

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(result, file, indent=4, ensure_ascii=False)

        print(f"Completed: {meeting}", flush=True)
        print(f"Segments: {len(result['segments'])}", flush=True)
        print(f"Characters: {len(result['text'])}", flush=True)
        print(f"Time: {(time.time() - start_time) / 60:.2f} minutes", flush=True)

        del result
        gc.collect()

    except Exception as error:
        print(f"ERROR processing {meeting}: {error}", flush=True)
        raise

print("\nTranscription batch completed.", flush=True)
