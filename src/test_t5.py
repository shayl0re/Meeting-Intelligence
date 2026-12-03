import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "google-t5/t5-small"
CACHE_DIR = r"D:\ML-Cache\huggingface\hub"

print("Loading T5-small tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    cache_dir=CACHE_DIR
)

print("Loading T5-small model...")
model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME,
    cache_dir=CACHE_DIR
)

model.eval()

text = """summarize: John: Are we meeting tomorrow?
Mary: Yes, at 10 AM.
John: I will prepare the presentation.
Mary: I will send the meeting notes."""

inputs = tokenizer(
    text,
    return_tensors="pt",
    max_length=512,
    truncation=True
)

print("Generating summary...")
with torch.no_grad():
    output = model.generate(
        **inputs,
        max_new_tokens=60,
        num_beams=4
    )

print("\nGenerated summary:")
print(tokenizer.decode(output[0], skip_special_tokens=True))
print("\nT5-small test completed successfully.")
