Meeting Intelligence
====================

A local Python application for transcribing recordings, separating speakers and summarizing conversations. I built this project to explore how speech recognition and dialogue summarization can be combined into a single meeting analysis pipeline.

The application uses Whisper, pyannote and a T5 model fine-tuned on SAMSum. It runs through Streamlit and supports recording uploads and accessible YouTube URLs.

Features
--------

- Audio and video upload interface and YouTube audio extraction
- English transcription with segment timestamps
- Anonymous speaker labels and timestamp-based speaker alignment
- Conversation summarization using fine-tuned T5
- Chunk-based processing of long transcripts
- JSON export of speaker-labelled transcripts
- Local CPU inference

System architecture
-------------------

```mermaid
flowchart TD
    A[Recording upload] --> C[Audio input]
    B[YouTube URL] --> D[yt-dlp and FFmpeg]
    D --> C
    C --> E[Whisper]
    C --> F[pyannote]
    E --> G[Timestamp alignment]
    F --> G
    G --> H[Speaker-labelled transcript]
    H --> I[Token chunks]
    I --> J[Fine-tuned T5]
    J --> K[Final summary]
    H --> L[Streamlit]
    K --> L
    L --> M[JSON transcript export]
```

Technology stack
----------------

| Technology | Use |
|---|---|
| Python, PyTorch | Development and model inference |
| Whisper Small | Speech recognition |
| pyannote.audio | Speaker diarization |
| T5, Hugging Face Transformers | Text summarization and fine-tuning |
| Hugging Face Datasets, Pandas, NumPy | Dataset preparation |
| FFmpeg, yt-dlp | Audio extraction |
| Streamlit | Application interface |
| ROUGE | Summarization evaluation |

Datasets
--------

**AMI Meeting Corpus**

Four meetings (ES2004a, ES2004b, ES2004c and ES2004d) were used for transcription, diarization experiments and meeting summarization evaluation. The corpus includes recorded meetings, speaker annotations, transcripts and reference summaries.

Dataset: https://groups.inf.ed.ac.uk/ami/corpus/

**SAMSum**

SAMSum was used to fine-tune T5 for dialogue summarization. It contains chat conversations and human-written summaries rather than formal meeting transcripts.

| Split | Samples |
|---|---:|
| Training | 14,731 |
| Validation | 818 |
| Test | 819 |
| Total | 16,368 |

Publicly accessible YouTube conversations were also used to test the application, but were not part of model training.

Implementation
--------------

1. **Audio acquisition:** The application accepts a recording or downloads audio from a YouTube URL using yt-dlp and FFmpeg.
2. **Transcription:** Whisper Small produces English text with start and end timestamps for each segment.
3. **Diarization:** The pretrained pyannote speaker-diarization-3.1 pipeline detects speaker turns and assigns anonymous speaker labels.
4. **Alignment:** Each transcription segment is assigned to the speaker with the largest cumulative temporal overlap. Unmatched segments are labelled `UNKNOWN`.
5. **Summarization:** T5 is fine-tuned on SAMSum. During inference, transcripts are divided into chunks of approximately 400 tokens to accommodate the 512-token input limit. Individual chunk summaries are combined and summarized again when needed.
6. **Output:** Streamlit displays the generated summary and speaker-labelled transcript, with an option to download the transcript as JSON.

Example transcript format:

```text
[40.00 - 44.00] SPEAKER_00:
Mari, this is our neighbor Sharon and her son Joey.
```

Speaker labels are estimated clusters, not verified identities.

Application screenshots
-----------------------

**Main dashboard**

![Main dashboard](screenshots/dashboard.jpeg)

**YouTube input**

![YouTube input](screenshots/youtube_input.jpeg)

**Meeting summary**

![Meeting summary](screenshots/meeting_summary.jpeg)

**Speaker-labelled transcript**

![Speaker transcript](screenshots/speaker_transcript.jpeg)

Model evaluation
----------------

**SAMSum test set**

| Metric | Pretrained T5 | Fine-tuned T5 |
|---|---:|---:|
| Test loss | 2.8191 | 1.8165 |
| ROUGE-1 | 23.64% | 41.27% |
| ROUGE-2 | 6.10% | 17.56% |
| ROUGE-L | 18.80% | 34.08% |

Fine-tuning improved all three reported ROUGE scores and reduced test loss.

**SAMSum validation set**

| Metric | Fine-tuned T5 |
|---|---:|
| Validation loss | 1.7993 |
| ROUGE-1 | 41.91% |
| ROUGE-2 | 18.78% |
| ROUGE-L | 35.04% |

**AMI meeting evaluation**

| Meeting | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|
| ES2004a | 23.40% | 5.15% | 11.98% |
| ES2004b | 16.97% | 4.16% | 8.90% |
| ES2004c | 18.56% | 5.91% | 9.83% |
| ES2004d | 13.27% | 3.46% | 7.43% |
| Average | 18.05% | 4.67% | 9.54% |

The lower scores on AMI suggest that training on short chat dialogues does not transfer particularly well to long meetings. These are preliminary results from four meetings. ROUGE measures text overlap, not factual correctness.

Project structure
-----------------

```text
Meeting-Intelligence/
├── app.py
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
├── screenshots/
└── src/
    ├── youtube_downloader.py
    ├── transcription_pipeline.py
    ├── diarization_pipeline.py
    ├── speaker_integration.py
    ├── summarization_pipeline.py
    ├── preprocess_samsum.py
    ├── analyze_samsum_tokens.py
    ├── verify_samsum.py
    ├── extract_ami_summaries.py
    ├── chunk_ami_transcripts.py
    └── summarize_ami_chunks.py
```

Additional experimental scripts are included in `src/`. The `data/`, `models/` and `outputs/` directories are kept locally and excluded from Git.

Installation
------------

The development environment uses Python 3.12 on Windows.

```powershell
git clone https://github.com/shayl0re/Meeting-Intelligence.git
cd Meeting-Intelligence
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Additional setup:

- Install FFmpeg and add it to PATH.
- Install Node.js if needed for YouTube extraction.
- Accept the required pyannote model access conditions on Hugging Face and authenticate using the Hugging Face CLI.
- Obtain the fine-tuned T5 checkpoint separately and place it in `models/fine_tuned_t5/`. It is not included in this repository.

Run the application:

```powershell
streamlit run app.py
```

Open http://localhost:8501 in a browser.

The main application uses project-relative paths, but some experimental scripts still contain development-machine paths. A fresh installation has not yet been verified.

Development environment
-----------------------

AMD Ryzen 7 5700U, approximately 16 GB RAM, integrated AMD Radeon graphics, Windows and Python 3.12. Application inference was tested on CPU without a dedicated NVIDIA GPU.

Limitations and future work
---------------------------

- Long recordings take time to process on CPU.
- Speaker clustering and segment-level alignment can misattribute speech, particularly during overlapping conversations.
- Transcription errors can affect the generated summary.
- T5 can omit important details or introduce incorrect information. The final aggregation step may also truncate intermediate summaries.
- YouTube extraction depends on video accessibility and platform restrictions. Not all upload formats have been verified.
- Full WER, DER and JER evaluation is pending.

The next areas of development are word-level speaker alignment, meeting-specific fine-tuning, recursive summarization, factual consistency checks and evidence-based extraction of decisions, action items, owners and deadlines. PDF reports and speaker analytics are also planned.

This is a working research prototype, not a replacement for verified meeting minutes. Generated summaries should be checked against the transcript.

References
----------

Whisper, pyannote.audio, Google T5, Hugging Face, AMI Meeting Corpus, SAMSum, Streamlit, FFmpeg and yt-dlp.

Author
------

Shivani Ram — [GitHub](https://github.com/shayl0re)
