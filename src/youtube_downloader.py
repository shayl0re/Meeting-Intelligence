from pathlib import Path
import yt_dlp


DOWNLOAD_DIR = Path(str(Path(__file__).resolve().parents[1] / "outputs/downloads"))


def download_youtube_audio(url):
    """Download a publicly accessible YouTube video as WAV audio."""

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    options = {
        "format": "bestaudio/best",
        "outtmpl": str(DOWNLOAD_DIR / "%(id)s.%(ext)s"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],
        "quiet": False,
        "noplaylist": True,
    }

    with yt_dlp.YoutubeDL(options) as downloader:
        info = downloader.extract_info(url, download=True)

    audio_path = DOWNLOAD_DIR / f"{info['id']}.wav"

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Downloaded audio not found: {audio_path}"
        )

    return {
        "title": info.get("title", "Unknown"),
        "duration": info.get("duration"),
        "audio_path": str(audio_path),
    }
