import json
import whisper
import gc
from pathlib import Path


MODEL_DIR = str(Path(__file__).resolve().parents[1] / "models/whisper")

_model = None


def load_whisper_model():
    """Load Whisper once and reuse the model."""

    global _model

    if _model is None:
        print("Loading Whisper small model...", flush=True)

        _model = whisper.load_model(
            "small",
            download_root=MODEL_DIR
        )

    return _model


def transcribe_audio(audio_path, output_path=None):
    """Transcribe audio and optionally save the result as JSON."""

    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    model = load_whisper_model()

    result = model.transcribe(
        str(audio_path),
        language="en",
        task="transcribe",
        fp16=False,
        verbose=False
    )

    data = {
        "audio_file": audio_path.name,
        "text": result["text"],
        "language": result["language"],
        "segments": result["segments"],
        "num_segments": len(result["segments"])
    }

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False)

        print(f"Transcription saved: {output_path}")

    return data