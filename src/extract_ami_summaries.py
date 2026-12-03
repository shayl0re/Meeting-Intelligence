
import json
import xml.etree.ElementTree as ET
from pathlib import Path

ANNOTATION_DIR = Path(
    r"D:\Meeting-Intelligence\data\ami\annotations\abstractive"
)

OUTPUT_DIR = Path(r"D:\Meeting-Intelligence\data\ami\processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MEETINGS = ["ES2004a", "ES2004b", "ES2004c", "ES2004d"]

results = []

for meeting in MEETINGS:
    xml_path = ANNOTATION_DIR / f"{meeting}.abssumm.xml"

    root = ET.parse(xml_path).getroot()

    for abstract in root.iter():
        if abstract.tag.split("}")[-1] != "abstract":
            continue

        annotator_id = abstract.attrib.get(
            "{http://nite.sourceforge.net/}id", ""
        )

        sentences = [
            sentence.text.strip()
            for sentence in abstract.iter()
            if sentence.tag.split("}")[-1] == "sentence"
            and sentence.text
            and sentence.text.strip()
        ]

        results.append({
            "meeting_id": meeting,
            "annotator_id": annotator_id,
            "reference_summary": " ".join(sentences),
            "sentences": sentences
        })

output_path = OUTPUT_DIR / "ami_reference_summaries.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)

print("AMI reference-summary extraction completed.")
print("Meetings processed:", len(results))

for item in results:
    print(
        f"{item['meeting_id']}: "
        f"{len(item['sentences'])} sentences, "
        f"{len(item['reference_summary'].split())} words"
    )

print("Saved:", output_path)
