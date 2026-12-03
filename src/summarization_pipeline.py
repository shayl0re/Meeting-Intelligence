from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


MODEL_DIR = str(Path(__file__).resolve().parents[1] / "models/fine_tuned_t5")

_tokenizer = None
_model = None


def load_summarization_model():
    global _tokenizer, _model

    if _model is None:
        print("Loading fine-tuned T5 model...", flush=True)

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)

        _model.to("cpu")
        _model.eval()

        _model.generation_config.max_length = None

        print("T5 model loaded successfully!", flush=True)

    return _tokenizer, _model


def summarize_chunk(text, max_output_length=120):
    tokenizer, model = load_summarization_model()

    inputs = tokenizer(
        text,
        max_length=512,
        truncation=True,
        return_tensors="pt"
    )

    with torch.no_grad():
        summary_ids = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_output_length,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3
        )

    return tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )


def split_into_chunks(text, chunk_size=400):
    """Split text into chunks based on tokenizer tokens."""

    tokenizer, _ = load_summarization_model()

    tokens = tokenizer.convert_tokens_to_ids(
    tokenizer.tokenize(text)
)
    chunks = []

    for i in range(0, len(tokens), chunk_size):
        chunk_tokens = tokens[i:i + chunk_size]

        chunk_text = tokenizer.decode(
            chunk_tokens,
            skip_special_tokens=True
        )

        chunks.append(chunk_text)

    return chunks


def summarize_text(text, max_output_length=150):
    """Summarize long transcripts using chunk-based summarization."""

    if not text or not text.strip():
        raise ValueError("Transcript text cannot be empty.")

    chunks = split_into_chunks(text)

    print(f"Total transcript chunks: {len(chunks)}")

    chunk_summaries = []

    for index, chunk in enumerate(chunks, start=1):
        print(f"Summarizing chunk {index}/{len(chunks)}...")

        summary = summarize_chunk(chunk, max_output_length=100)

        if summary.strip():
            chunk_summaries.append(summary)

    combined_summary = " ".join(chunk_summaries)

    if len(chunk_summaries) == 1:
        return combined_summary

    print("Generating final summary...")

    return summarize_chunk(
        combined_summary,
        max_output_length=max_output_length
    )
