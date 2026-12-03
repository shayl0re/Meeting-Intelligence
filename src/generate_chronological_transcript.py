import json
from pathlib import Path

input_path = Path(
    r"D:\Meeting-Intelligence\outputs\speaker_transcripts\ES2004a_test_60s_word_speakers.json"
)

output_path = Path(
    r"D:\Meeting-Intelligence\outputs\speaker_transcripts\ES2004a_test_60s_chronological.txt"
)

with input_path.open("r", encoding="utf-8") as f:
    data = json.load(f)

words = sorted(data["words"], key=lambda x: x["start"])

turns = []
current_turn = None

for word in words:
    if current_turn is None:
        current_turn = {
            "speaker": word["speaker"],
            "start": word["start"],
            "end": word["end"],
            "words": [word["word"]]
        }
        continue

    gap = word["start"] - current_turn["end"]

    if word["speaker"] == current_turn["speaker"] and gap <= 1.0:
        current_turn["words"].append(word["word"])
        current_turn["end"] = word["end"]
    else:
        turns.append(current_turn)
        current_turn = {
            "speaker": word["speaker"],
            "start": word["start"],
            "end": word["end"],
            "words": [word["word"]]
        }

if current_turn:
    turns.append(current_turn)

with output_path.open("w", encoding="utf-8") as f:
    f.write("CHRONOLOGICAL MEETING TRANSCRIPT\n")
    f.write("================================\n\n")

    for turn in turns:
        text = " ".join(turn["words"])
        f.write(
            f"[{turn['start']:.2f}s - {turn['end']:.2f}s] "
            f"{turn['speaker']}: {text}\n"
        )

print("Chronological transcript saved:", output_path)
print("Speaker turns:", len(turns))
print("\nTranscript preview:\n")

with output_path.open("r", encoding="utf-8") as f:
    print(f.read())
