import json
from pathlib import Path

transcription_path = Path(
    r"D:\Meeting-Intelligence\outputs\transcriptions\ES2004a_test_60s_whisper.json"
)

diarization_path = Path(
    r"D:\Meeting-Intelligence\outputs\diarization\ES2004a_diarization.json"
)

output_path = Path(
    r"D:\Meeting-Intelligence\outputs\speaker_transcripts\ES2004a_test_60s_speaker_transcript.json"
)

with transcription_path.open("r", encoding="utf-8") as f:
    transcription = json.load(f)

with diarization_path.open("r", encoding="utf-8") as f:
    diarization = json.load(f)

speaker_segments = diarization["segments"]
combined_segments = []

for segment in transcription["segments"]:
    start = segment["start"]
    end = segment["end"]

    overlaps = {}

    for speaker_segment in speaker_segments:
        overlap = max(
            0,
            min(end, speaker_segment["end"])
            - max(start, speaker_segment["start"])
        )

        if overlap > 0:
            speaker = speaker_segment["speaker"]
            overlaps[speaker] = overlaps.get(speaker, 0) + overlap

    speaker = max(overlaps, key=overlaps.get) if overlaps else "UNKNOWN"

    combined_segments.append({
        "start": start,
        "end": end,
        "speaker": speaker,
        "text": segment["text"]
    })

output_path.parent.mkdir(parents=True, exist_ok=True)

result = {
    "audio_file": "ES2004a_test_60s.wav",
    "transcription_model": "Whisper small",
    "diarization_model": "pyannote speaker-diarization-3.1",
    "segments": combined_segments
}

with output_path.open("w", encoding="utf-8") as f:
    json.dump(result, f, indent=4, ensure_ascii=False)

print(f"Speaker transcript saved: {output_path}")
print(f"Total transcript segments: {len(combined_segments)}")
print("\nFirst 15 segments:")

for segment in combined_segments[:15]:
    print(
        f"[{segment['start']:.2f} - {segment['end']:.2f}] "
        f"{segment['speaker']}: {segment['text']}"
    )
