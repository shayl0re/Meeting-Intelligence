import json
import torch
import huggingface_hub
from pathlib import Path
from torch.torch_version import TorchVersion
from pyannote.audio.core.task import Specifications, Problem, Resolution
from pyannote.audio import Pipeline


_pipeline = None


def load_diarization_pipeline():
    """Load and cache the pyannote pipeline."""

    global _pipeline

    if _pipeline is None:

        torch.serialization.add_safe_globals([
            TorchVersion,
            Specifications,
            Problem,
            Resolution
        ])

        # Compatibility patch for newer huggingface_hub
        original_download = huggingface_hub.hf_hub_download

        def compatible_download(*args, **kwargs):
            if "use_auth_token" in kwargs:
                kwargs["token"] = kwargs.pop("use_auth_token")

            return original_download(*args, **kwargs)

        import pyannote.audio.core.pipeline as pipeline_module
        import pyannote.audio.core.model as model_module

        pipeline_module.hf_hub_download = compatible_download
        model_module.hf_hub_download = compatible_download

        _pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=True
        )

        _pipeline.to(torch.device("cpu"))

    return _pipeline


def diarize_audio(audio_path, output_path=None):
    """Detect speaker turns in an audio file."""

    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    pipeline = load_diarization_pipeline()
    diarization = pipeline(str(audio_path))

    results = []

    for turn, _, speaker in diarization.itertracks(
        yield_label=True
    ):
        results.append({
            "start": round(turn.start, 3),
            "end": round(turn.end, 3),
            "speaker": speaker
        })

    data = {
        "audio_file": audio_path.name,
        "duration_seconds": round(
        __import__("soundfile").info(str(audio_path)).duration, 3
        ),
        "num_speakers": len(
            set(item["speaker"] for item in results)
        ),
        "num_segments": len(results),
        "segments": results
    }

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output_path.open(
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(data, file, indent=4)

        print(f"Diarization saved: {output_path}")

    return data