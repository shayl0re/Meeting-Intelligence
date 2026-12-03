import json
import torch
from pathlib import Path
from torch.torch_version import TorchVersion
from pyannote.audio.core.task import Specifications, Problem, Resolution
from pyannote.audio import Pipeline

torch.serialization.add_safe_globals([
    TorchVersion, Specifications, Problem, Resolution
])

audio_path = Path(r"D:\Meeting-Intelligence\outputs\ES2004a_test_60s.wav")
output_path = Path(r"D:\Meeting-Intelligence\outputs\diarization\ES2004a_diarization.json")

pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    use_auth_token=True
)
pipeline.to(torch.device("cpu"))

diarization = pipeline(str(audio_path))

results = []

for turn, _, speaker in diarization.itertracks(yield_label=True):
    results.append({
        "start": round(turn.start, 3),
        "end": round(turn.end, 3),
        "speaker": speaker
    })

data = {
    "audio_file": audio_path.name,
    "duration_seconds": 60,
    "num_speakers": len(set(item["speaker"] for item in results)),
    "num_segments": len(results),
    "segments": results
}

output_path.parent.mkdir(parents=True, exist_ok=True)

with output_path.open("w", encoding="utf-8") as file:
    json.dump(data, file, indent=4)

print(f"Diarization saved: {output_path}")
print(f"Speakers detected: {data['num_speakers']}")
print(f"Segments detected: {data['num_segments']}")
