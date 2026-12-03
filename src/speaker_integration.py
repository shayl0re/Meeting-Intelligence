import json
from pathlib import Path


def assign_speakers(transcription, diarization):
    """Assign the most overlapping speaker to each transcript segment."""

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

                overlaps[speaker] = (
                    overlaps.get(speaker, 0) + overlap
                )

        speaker = (
            max(overlaps, key=overlaps.get)
            if overlaps
            else "UNKNOWN"
        )

        combined_segments.append({
            "start": start,
            "end": end,
            "speaker": speaker,
            "text": segment["text"]
        })

    return {
        "audio_file": transcription["audio_file"],
        "transcription_model": "Whisper small",
        "diarization_model": "pyannote speaker-diarization-3.1",
        "segments": combined_segments
    }


def save_speaker_transcript(data, output_path):
    """Save the combined speaker transcript as JSON."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    print(f"Speaker transcript saved: {output_path}")

    return output_path