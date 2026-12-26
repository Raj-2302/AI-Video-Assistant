import whisper
import os
import requests
from pydub import AudioSegment


WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

_model = None


def load_model():
    global _model

    if _model is None:
        print(f"Loading Whisper model: {WHISPER_MODEL} ...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded.")

    return _model


def transcribe_chunk_whisper(
    chunk_path: str,
    language: str = "english"
) -> str:

    model = load_model()

    # Whisper uses ISO language codes.
    language_code = {
        "english": "en",
        "nepali": "ne",
    }.get(language.lower(), None)

    result = model.transcribe(
        chunk_path,
        language=language_code,
        task="transcribe",
        fp16=False
    )

    return result["text"].strip()


def transcribe_chunk(
    chunk_path: str,
    language: str = "english"
) -> str:

    return transcribe_chunk_whisper(
        chunk_path,
        language=language
    )


def transcribe_all(chunks: list, language: str = "english") -> str:

    full_transcript = ""

    print(f"Using Whisper for {language} transcription.")

    for i, chunk in enumerate(chunks):

        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")

        text = transcribe_chunk(chunk, language=language)

        full_transcript += text + " "

    print("Transcription complete.")

    return full_transcript.strip()
