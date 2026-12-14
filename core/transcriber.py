"""Speech-to-text: Groq Whisper (English) or Sarvam (Hinglish -> English)."""

import os
import time

import requests
from groq import Groq
from pydub import AudioSegment

SARVAM_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_PIECE_SECONDS = 25  # Sarvam's sync API accepts <= 30s audio
SARVAM_RETRIES = 3
GROQ_RETRIES = 3


# ---------- Groq Whisper (hosted) ----------

def _transcribe_whisper(chunk_path: str) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing")

    client = Groq(api_key=api_key)
    model = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")

    for attempt in range(1, GROQ_RETRIES + 1):
        try:
            with open(chunk_path, "rb") as f:
                result = client.audio.transcriptions.create(
                    file=(os.path.basename(chunk_path), f.read()),
                    model=model,
                    language="en",
                )
            return result.text.strip()
        except Exception as exc:
            if attempt == GROQ_RETRIES:
                raise RuntimeError(f"Groq transcription failed: {exc}") from exc
            time.sleep(5 * attempt)  # wait longer if rate limited
    return ""


# ---------- Sarvam ----------

def _send_to_sarvam(piece_path: str) -> str:
    """Send one <=30s WAV file to Sarvam; return the English transcript."""
    headers = {"api-subscription-key": os.environ["SARVAM_API_KEY"]}
    data = {
        "model": os.getenv("SARVAM_STT_MODEL", "saaras:v2.5"),
        "with_diarization": "false",
    }

    for attempt in range(1, SARVAM_RETRIES + 1):
        try:
            with open(piece_path, "rb") as f:
                files = {"file": (os.path.basename(piece_path), f, "audio/wav")}
                response = requests.post(
                    SARVAM_URL, headers=headers, files=files, data=data, timeout=120
                )
            response.raise_for_status()
            return response.json().get("transcript", "")
        except requests.RequestException as exc:
            if attempt == SARVAM_RETRIES:
                raise RuntimeError(f"Sarvam request failed: {exc}") from exc
            time.sleep(2 ** attempt)  # 2s, 4s backoff
    return ""


def _transcribe_sarvam(chunk_path: str) -> str:
    if not os.getenv("SARVAM_API_KEY"):
        raise RuntimeError("SARVAM_API_KEY is missing")

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000
    starts = range(0, len(audio), piece_ms)
    texts = []

    for i, start in enumerate(starts, 1):
        piece_path = f"{chunk_path}_sv_{i}.wav"
        audio[start:start + piece_ms].export(piece_path, format="wav")
        try:
            print(f"  -> Sarvam piece {i}/{len(starts)} ...")
            texts.append(_send_to_sarvam(piece_path).strip())
        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)

    return " ".join(t for t in texts if t)


# ---------- Public API ----------

def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    if language.lower() == "hinglish":
        return _transcribe_sarvam(chunk_path)
    return _transcribe_whisper(chunk_path)


def transcribe_all(chunks: list[str], language: str = "english") -> str:
    engine = "Sarvam AI" if language.lower() == "hinglish" else "Groq Whisper"
    print(f"Using {engine} for transcription.")

    texts = []
    for i, chunk in enumerate(chunks, 1):
        print(f"Transcribing chunk {i}/{len(chunks)}...")
        texts.append(transcribe_chunk(chunk, language))

    print("Transcription complete.")
    return " ".join(t for t in texts if t).strip()