import json
from pathlib import Path

transcription_path = Path(
    r"D:\Meeting-Intelligence\outputs\transcriptions\ES2004a_test_60s_word_timestamps.json"
)

diarization_path = Path(
    r"D:\Meeting-Intelligence\outputs\diarization\ES2004a_diarization.json"
)

output_path = Path(
    r"D:\Meeting-Intelligence\outputs\speaker_transcripts\ES2004a_test_60s_word_speakers.json"
)

with transcription_path.open("r", encoding="utf-8") as f:
    transcription = json.load(f)

with diarization_path.open("r", encoding="utf-8") as f:
    diarization = json.load(f)

speaker_segments = diarization["segments"]
word_results = []

for segment in transcription["segments"]:
    for word_data in segment.get("words", []):
        start = word_data.get("start")
        end = word_data.get("end")

        if start is None or end is None:
            continue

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

        word_results.append({
            "start": round(start, 3),
            "end": round(end, 3),
            "word": word_data["word"].strip(),
            "speaker": speaker
        })

output_path.parent.mkdir(parents=True, exist_ok=True)

result = {
    "audio_file": "ES2004a_test_60s.wav",
    "transcription_model": "Whisper small",
    "diarization_model": "pyannote speaker-diarization-3.1",
    "total_words": len(word_results),
    "words": word_results
}

with output_path.open("w", encoding="utf-8") as f:
    json.dump(result, f, indent=4, ensure_ascii=False)

print("Word-level speaker transcript saved:", output_path)
print("Total words:", len(word_results))
print("\nFirst 20 words:")

for item in word_results[:20]:
    print(
        f"[{item['start']:.2f}-{item['end']:.2f}] "
        f"{item['speaker']}: {item['word']}"
    )
