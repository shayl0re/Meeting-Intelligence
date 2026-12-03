
import whisper
import soundfile as sf
import json
import gc
import time
from pathlib import Path

AUDIO_PATH = Path(
    r"D:\Meeting-Intelligence\data\ami\amicorpus\ES2004d\audio\ES2004d.Mix-Headset.wav"
)

OUTPUT_DIR = Path(
    r"D:\Meeting-Intelligence\outputs\transcriptions\ES2004d_chunks"
)

MODEL_DIR = r"D:\Meeting-Intelligence\models\whisper"

CHUNK_SECONDS = 300

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading Whisper small model...", flush=True)

model = whisper.load_model(
    "small",
    download_root=MODEL_DIR
)

print("Whisper model loaded.", flush=True)

with sf.SoundFile(str(AUDIO_PATH)) as audio:

    sample_rate = audio.samplerate
    total_frames = len(audio)
    chunk_frames = CHUNK_SECONDS * sample_rate

    total_chunks = (
        total_frames + chunk_frames - 1
    ) // chunk_frames

    print(f"Audio duration: {total_frames / sample_rate / 60:.2f} minutes", flush=True)
    print(f"Total chunks: {total_chunks}", flush=True)

    for chunk_index in range(total_chunks):

        chunk_number = chunk_index + 1

        output_path = OUTPUT_DIR / f"ES2004d_chunk_{chunk_number:02d}.json"

        if output_path.exists():
            print(f"Skipping completed chunk {chunk_number}/{total_chunks}", flush=True)
            continue

        start_frame = chunk_index * chunk_frames
        end_frame = min(start_frame + chunk_frames, total_frames)

        start_seconds = start_frame / sample_rate

        print(
            f"\nProcessing chunk {chunk_number}/{total_chunks}",
            flush=True
        )

        print(
            f"Audio time: {start_seconds:.1f}s to {end_frame / sample_rate:.1f}s",
            flush=True
        )

        start_time = time.time()

        audio.seek(start_frame)
        chunk_audio = audio.read(
            end_frame - start_frame,
            dtype="float32"
        )

        try:
            result = model.transcribe(
                chunk_audio,
                language="en",
                task="transcribe",
                fp16=False,
                verbose=False
            )

            # Convert chunk-relative timestamps to original audio timestamps.
            for segment in result["segments"]:
                segment["start"] += start_seconds
                segment["end"] += start_seconds

            result["text"] = result["text"].strip()
            result["audio_start"] = start_seconds
            result["audio_end"] = end_frame / sample_rate
            result["chunk_number"] = chunk_number

            # Write atomically to avoid treating incomplete files as finished.
            temporary_path = output_path.with_suffix(".tmp")

            with open(temporary_path, "w", encoding="utf-8") as file:
                json.dump(result, file, indent=2, ensure_ascii=False)

            temporary_path.replace(output_path)

            print(f"Saved: {output_path.name}", flush=True)
            print(f"Segments: {len(result['segments'])}", flush=True)
            print(f"Time taken: {(time.time() - start_time) / 60:.2f} minutes", flush=True)

            del result, chunk_audio
            gc.collect()

        except Exception as error:
            print(f"ERROR in chunk {chunk_number}: {error}", flush=True)
            raise

print("\nES2004d chunk transcription completed.", flush=True)
