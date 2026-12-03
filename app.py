
import streamlit as st
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from youtube_downloader import download_youtube_audio
from transcription_pipeline import transcribe_audio
from diarization_pipeline import diarize_audio
from speaker_integration import assign_speakers, save_speaker_transcript
from summarization_pipeline import summarize_text


st.set_page_config(
    page_title="Meeting Intelligence",
    page_icon="🎙️",
    layout="wide"
)

st.title("🎙️ Meeting Intelligence")
st.caption("AI-powered meeting transcription, speaker identification and summarization")

st.divider()

st.subheader("Upload your meeting")

input_method = st.radio(
    "Choose input method",
    ["Upload Audio / Video", "YouTube URL"],
    horizontal=True
)

# AUDIO / VIDEO UPLOAD
if input_method == "Upload Audio / Video":

    uploaded_file = st.file_uploader(
        "Upload a meeting recording",
        type=["wav", "mp3", "mp4", "m4a", "mpeg", "webm"]
    )

    if uploaded_file:

        upload_dir = Path(str(Path(__file__).resolve().parent / "outputs/uploads"))
        upload_dir.mkdir(parents=True, exist_ok=True)

        audio_path = upload_dir / uploaded_file.name

        with open(audio_path, "wb") as file:
            file.write(uploaded_file.getbuffer())

        st.session_state["audio_path"] = str(audio_path)

        st.success(f"Uploaded successfully: {uploaded_file.name}")
        st.write("**Saved to:**", str(audio_path))


# YOUTUBE DOWNLOAD
else:

    youtube_url = st.text_input(
        "Paste YouTube URL",
        placeholder="https://www.youtube.com/watch?v=..."
    )

    if st.button("Download Audio", type="primary"):

        if not youtube_url.strip():
            st.warning("Please enter a YouTube URL.")

        else:
            try:
                with st.spinner("Downloading and converting audio..."):
                    result = download_youtube_audio(youtube_url)

                st.session_state["audio_path"] = result["audio_path"]

                st.success("Audio downloaded successfully!")
                st.write("**Video:**", result["title"])
                st.write("**Duration:**", f"{result['duration']} seconds")
                st.write("**Audio file:**", result["audio_path"])

            except Exception as error:
                st.error(f"Download failed: {error}")


st.divider()

st.subheader("Meeting Analysis")

col1, col2, col3 = st.columns(3)

col1.metric("Transcription", "Whisper")
col2.metric("Speaker Identification", "pyannote")
col3.metric("Summarization", "T5")


# PROCESS SELECTED AUDIO
selected_audio = st.session_state.get("audio_path")

if selected_audio:
    st.info(f"Selected audio: {selected_audio}")

if st.button("Process Meeting", type="primary"):

    if not selected_audio:
        st.warning("Please upload a recording or download audio first.")

    elif not Path(selected_audio).exists():
        st.error(f"Audio file not found: {selected_audio}")

    else:
        audio_path = Path(selected_audio)

        try:
            with st.spinner("Running Whisper transcription..."):
                transcription = transcribe_audio(
                    audio_path,
                    str(Path(__file__).resolve().parent / "outputs/transcriptions/app_test.json")
                )

            with st.spinner("Running speaker identification..."):
                diarization = diarize_audio(
                    audio_path,
                    str(Path(__file__).resolve().parent / "outputs/diarization/app_test.json")
                )

            with st.spinner("Combining transcript and speakers..."):
                combined = assign_speakers(transcription, diarization)

                save_speaker_transcript(
                    combined,
                    str(Path(__file__).resolve().parent / "outputs/speaker_transcripts/app_test.json")
                )

            # GENERATE MEETING SUMMARY
            with st.spinner("Generating meeting summary..."):
                transcript_text = " ".join(
                    segment["text"] for segment in combined["segments"]
                )

                summary = summarize_text(transcript_text)

            st.session_state["meeting_summary"] = summary
            st.session_state["test_results"] = combined

            st.success("Meeting analysis completed!")

        except Exception as error:
            st.error(f"Analysis failed: {error}")


# DISPLAY RESULTS
if "test_results" in st.session_state:

    results = st.session_state["test_results"]

    if "meeting_summary" in st.session_state:
        st.subheader("Meeting Summary")
        st.write(st.session_state["meeting_summary"])

    st.subheader("Transcription with Speaker Labels")

    for segment in results["segments"]:
        st.write(
            f"**[{segment['start']:.2f} - {segment['end']:.2f}] "
            f"{segment['speaker']}**: {segment['text']}"
        )

    st.download_button(
        "Download Speaker Transcript (JSON)",
        data=json.dumps(
            results,
            indent=4,
            ensure_ascii=False
        ),
        file_name="speaker_transcript.json",
        mime="application/json"
    )
