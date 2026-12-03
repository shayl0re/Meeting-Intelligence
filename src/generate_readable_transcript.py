import json
from pathlib import Path
from collections import defaultdict

input_path = Path(
    r"D:\Meeting-Intelligence\outputs\speaker_transcripts\ES2004a_test_60s_word_speakers.json"
)

output_path = Path(
    r"D:\Meeting-Intelligence\outputs\speaker_transcripts\ES2004a_test_60s_readable_transcript.txt"
)

with input_path.open("r", encoding="utf-8") as f:
    data = json.load(f)

groups = defaultdict(list)

for item in data["words"]:
    groups[item["speaker"]].append(item)

with output_path.open("w", encoding="utf-8") as f:
    f.write("MEETING TRANSCRIPT\n")
    f.write("==================\n\n")

    for speaker, words in groups.items():
        start = words[0]["start"]
        end = words[-1]["end"]
        text = " ".join(item["word"] for item in words)

        f.write(f"{speaker} ({start:.2f}s - {end:.2f}s)\n")
        f.write(text + "\n\n")

print("Readable transcript saved:", output_path)
print("\nTranscript preview:\n")

with output_path.open("r", encoding="utf-8") as f:
    print(f.read())
