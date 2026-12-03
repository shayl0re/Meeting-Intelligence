

\# 🎙️ Meeting Intelligence



An AI-powered meeting analysis system that converts audio, video recordings and YouTube conversations into timestamped transcripts, speaker-labelled conversations and automatically generated summaries.



The project integrates automatic speech recognition, speaker diarization and natural language processing into a unified Streamlit application that runs locally on CPU.



\## Features



\- Audio and video file uploads

\- YouTube audio extraction using yt-dlp and FFmpeg

\- Automatic speech recognition using OpenAI Whisper

\- Speaker diarization using pyannote.audio

\- Timestamp-based speaker and transcript integration

\- Fine-tuned T5 dialogue summarization

\- Token-based chunking for long transcripts

\- Interactive Streamlit interface

\- Downloadable speaker transcripts in JSON format

\- Local CPU-based inference



\## System Architecture



```mermaid

flowchart TD

&#x20;   A\[Audio / Video Upload] --> C\[Audio Input]

&#x20;   B\[YouTube URL] --> D\[yt-dlp and FFmpeg]

&#x20;   D --> C

&#x20;   C --> E\[Whisper Speech Recognition]

&#x20;   C --> F\[pyannote Speaker Diarization]

&#x20;   E --> G\[Timestamp-Based Speaker Integration]

&#x20;   F --> G

&#x20;   G --> H\[Speaker-Labelled Transcript]

&#x20;   H --> I\[Token-Based Chunking]

&#x20;   I --> J\[Fine-Tuned T5]

&#x20;   J --> K\[Intermediate Summaries]

&#x20;   K --> L\[Final Summary]

&#x20;   H --> M\[Streamlit Dashboard]

&#x20;   L --> M

&#x20;   M --> N\[Downloadable JSON Transcript]

```



\## Technology Stack



| Technology | Purpose |

|---|---|

| Python | Core programming language |

| PyTorch | Deep learning framework |

| OpenAI Whisper Small | Automatic speech recognition |

| pyannote.audio | Speaker diarization |

| T5 | Abstractive text summarization |

| Hugging Face Transformers | Model training and inference |

| Hugging Face Datasets | Dataset processing |

| Pandas | Data preprocessing |

| NumPy | Numerical operations |

| FFmpeg | Audio extraction and conversion |

| yt-dlp | YouTube audio downloading |

| Streamlit | Interactive web application |

| ROUGE | Summarization evaluation |



\## Datasets



\### 1. AMI Meeting Corpus



The AMI Meeting Corpus contains recorded multi-speaker meetings with associated transcripts, speaker annotations and human-written summaries.



It was used for:



\- Meeting audio transcription

\- Speaker diarization experiments

\- Transcript processing

\- Long-transcript summarization

\- Meeting-domain evaluation



Four meeting recordings were selected:



\- ES2004a

\- ES2004b

\- ES2004c

\- ES2004d



Dataset: https://groups.inf.ed.ac.uk/ami/corpus/



\### 2. SAMSum Dataset



SAMSum is a dialogue summarization dataset containing conversational text paired with human-written summaries.



It was used to fine-tune the T5 summarization model.



| Split | Samples |

|---|---:|

| Training | 14,731 |

| Validation | 818 |

| Testing | 819 |

| Total | 16,368 |



SAMSum contains chat-style dialogues rather than formal meeting transcripts. It was therefore used as auxiliary training data for conversational summarization.



\### 3. YouTube Recordings



Publicly accessible YouTube conversations were used to test the integrated application on external audio inputs.



These recordings were used for application testing, not T5 training.



\## Methodology



\### Stage 1: Audio Acquisition



The system accepts uploaded audio/video recordings or YouTube URLs.



yt-dlp downloads accessible YouTube audio, while FFmpeg converts it into WAV format.



\### Stage 2: Automatic Speech Recognition



OpenAI Whisper Small converts audio into English text.



The transcription includes:



\- Recognized text

\- Segment start timestamps

\- Segment end timestamps

\- Language information



\### Stage 3: Speaker Diarization



The pretrained pyannote speaker-diarization-3.1 pipeline estimates who spoke and when.



Each detected speaker turn contains:



\- Start time

\- End time

\- Anonymous speaker label



Example labels:



\- SPEAKER\_00

\- SPEAKER\_01

\- SPEAKER\_02



Speaker labels represent estimated speaker clusters rather than verified personal identities.



\### Stage 4: Speaker and Transcript Integration



Whisper transcription segments are aligned with pyannote speaker turns using temporal overlap.



For each transcription segment, the speaker with the largest cumulative overlapping duration is assigned.



Segments without a matching speaker turn are labelled UNKNOWN.



Example:



```text

\[40.00 - 44.00] SPEAKER\_00:

Mari, this is our neighbor Sharon and her son Joey.

```



\### Stage 5: T5 Fine-Tuning



A pretrained T5 sequence-to-sequence model was fine-tuned on the SAMSum dialogue summarization dataset.



The model learns to generate shorter natural-language summaries from conversational inputs.



The fine-tuned model is saved locally and reused during application inference.



\### Stage 6: Long-Transcript Summarization



To address the 512-token input limit:



1\. The transcript is tokenized.

2\. Tokens are divided into chunks of approximately 400 tokens.

3\. Each chunk is summarized independently.

4\. Intermediate summaries are combined.

5\. T5 generates a final summary.



This approach allows long transcripts to be processed in multiple stages.



The current final aggregation stage can still truncate intermediate summaries when their combined length exceeds the model input limit.



\### Stage 7: Streamlit Application



The complete pipeline is integrated into an interactive Streamlit interface.



Users can:



\- Upload a recording

\- Enter a YouTube URL

\- Process the selected recording

\- View an AI-generated summary

\- Read timestamped speaker-labelled transcripts

\- Download the speaker transcript as JSON


## Application Screenshots

### Main Dashboard

![Main Dashboard](screenshots/dashboard.jpeg)

### YouTube Input

![YouTube Input](screenshots/youtube_input.jpeg)

### AI-Generated Meeting Summary

![Meeting Summary](screenshots/meeting_summary.jpeg)

### Timestamped Speaker Transcript

![Speaker Transcript](screenshots/speaker_transcript.jpeg)


\## Model Evaluation



\### SAMSum Test Results



The pretrained T5 model was compared against the fine-tuned model using the SAMSum test dataset.



| Metric | Pretrained T5 | Fine-Tuned T5 |

|---|---:|---:|

| Test Loss | 2.8191 | 1.8165 |

| ROUGE-1 | 23.64% | 41.27% |

| ROUGE-2 | 6.10% | 17.56% |

| ROUGE-L | 18.80% | 34.08% |



Fine-tuning improved all reported summarization metrics on SAMSum.



\### Validation Results



| Metric | Fine-Tuned T5 |

|---|---:|

| Validation Loss | 1.7993 |

| ROUGE-1 | 41.91% |

| ROUGE-2 | 18.78% |

| ROUGE-L | 35.04% |



\### AMI Meeting Evaluation



The summarization model was also evaluated on four AMI meetings.



| Meeting | ROUGE-1 | ROUGE-2 | ROUGE-L |

|---|---:|---:|---:|

| ES2004a | 23.40% | 5.15% | 11.98% |

| ES2004b | 16.97% | 4.16% | 8.90% |

| ES2004c | 18.56% | 5.91% | 9.83% |

| ES2004d | 13.27% | 3.46% | 7.43% |

| Average | 18.05% | 4.67% | 9.54% |



These preliminary results highlight the domain gap between short conversational dialogues and long multi-speaker meetings.



ROUGE measures lexical overlap and does not independently establish factual accuracy.



\## Project Structure



```text

Meeting-Intelligence/

│

├── app.py

├── README.md

├── requirements.txt

├── .gitignore

│

├── src/

│   ├── youtube\_downloader.py

│   ├── transcription\_pipeline.py

│   ├── diarization\_pipeline.py

│   ├── speaker\_integration.py

│   ├── summarization\_pipeline.py

│   ├── preprocess\_samsum.py

│   ├── analyze\_samsum\_tokens.py

│   ├── verify\_samsum.py

│   ├── extract\_ami\_summaries.py

│   ├── chunk\_ami\_transcripts.py

│   ├── summarize\_ami\_chunks.py

│   └── Additional experimental scripts

│

├── models/                 # Local model files

│   ├── whisper/

│   └── fine\_tuned\_t5/

│

├── data/                   # Local datasets

│   ├── ami/

│   └── samsum/

│

└── outputs/                # Generated results

&#x20;   ├── downloads/

&#x20;   ├── uploads/

&#x20;   ├── transcriptions/

&#x20;   ├── diarization/

&#x20;   ├── speaker\_transcripts/

&#x20;   └── summaries/

```



Large datasets, model weights, downloaded recordings and generated outputs are excluded from version control.



\## Installation



\### Clone the Repository



```bash

git clone https://github.com/shayl0re/Meeting-Intelligence.git

cd Meeting-Intelligence

```



\### Create a Virtual Environment



```powershell

python -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

```



\### Install Dependencies



```bash

pip install -r requirements.txt

```



\### Additional Setup



\- Install FFmpeg and add it to PATH.

\- Install Node.js if required for YouTube extraction.

\- Create a Hugging Face account.

\- Accept the required pyannote model access conditions.

\- Authenticate using the Hugging Face CLI.

\- Obtain the fine-tuned T5 model checkpoint separately.

\- Configure local paths in the Python scripts.



The current development version uses absolute Windows paths under D:\\Meeting-Intelligence. These paths must be updated when running the project from another location.



\### Run the Application



```bash

streamlit run app.py

```



Open:



http://localhost:8501



\## Hardware Configuration



The application was developed and tested using:



\- AMD Ryzen 7 5700U processor

\- Approximately 16 GB RAM

\- Integrated AMD Radeon graphics

\- Windows

\- Python 3.12

\- CPU-based model inference



No dedicated NVIDIA GPU was required for local application inference.



\## Current Limitations



\- CPU-based inference can be slow for long recordings.

\- Speaker diarization may incorrectly merge or split speakers.

\- Segment-level speaker assignment can mislabel overlapping conversations.

\- Whisper transcription errors can affect downstream processing.

\- T5 may omit important information or generate factually incorrect summaries.

\- SAMSum training data differs from formal meeting conversations.

\- Final summary aggregation may truncate intermediate summaries.

\- YouTube downloading depends on video accessibility and platform restrictions.

\- Some scripts currently use machine-specific absolute paths.

\- Full speaker diarization and transcription benchmark evaluation is pending.



Generated summaries should be reviewed against the original transcript before being used as official meeting minutes.



\## Future Enhancements



\- Source-grounded action-item extraction

\- Automatic decision extraction

\- Action-owner and deadline identification

\- Word-level speaker alignment

\- Improved overlapping-speech handling

\- Recursive hierarchical summarization

\- Meeting-specific summarization fine-tuning

\- Factual consistency verification

\- WER, DER and JER evaluation

\- Downloadable PDF meeting reports

\- Speaker-wise analytics

\- Improved application interface

\- Portable project configuration



\## Acknowledgements



\- OpenAI Whisper

\- pyannote.audio

\- Google T5

\- Hugging Face

\- AMI Meeting Corpus

\- SAMSum Dataset

\- Streamlit

\- FFmpeg

\- yt-dlp



\## Author



\*\*Shivani Ram\*\*



GitHub: https://github.com/shayl0re



\## Project Status



Working research prototype with successful end-to-end audio transcription, speaker diarization and summarization.



Further development focuses on factual accuracy, speaker attribution and structured meeting intelligence.



