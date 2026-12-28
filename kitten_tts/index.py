
from pathlib import Path
from io import BytesIO
from pydoc import text

import re
import numpy as np


import soundfile as sf
from kittenml import KittenTTS
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Finnish Text to Speech")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

print("Loading KittenTTS model...")
model = KittenTTS("KittenML/kitten-tts-2-mini")
print("KittenTTS model loaded!")


class TTSRequest(BaseModel):
    text: str


@app.get("/", response_class=HTMLResponse)
def home():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

@app.post("/tts")
async def generate_speech(request: TTSRequest):
    text = request.text.strip()

    if not text:
        raise HTTPException(status_code=400, detail="Please enter some text.")

    if len(text) > 5000:
        raise HTTPException(
            status_code=400,
            detail="Text is too long. Maximum 5000 characters."
        )

    try:
        # Split text around language and pause markers
        pattern = r"(\[EN\]|\[FI\]|\[Pause\s+\d+(?:\.\d+)?\s+seconds?\])"

        parts = re.split(pattern, text, flags=re.IGNORECASE)

        current_language = "FI"
        audio_parts = []

        for part in parts:

            part = part.strip()

            if not part:
                continue

            # Language selection
            if part.upper() == "[EN]":
                current_language = "EN"
                continue

            if part.upper() == "[FI]":
                current_language = "FI"
                continue

            # Pause handling
            pause_match = re.fullmatch(
                r"\[Pause\s+(\d+(?:\.\d+)?)\s+seconds?\]",
                part,
                flags=re.IGNORECASE
            )

            if pause_match:
                seconds = float(pause_match.group(1))

                if seconds > 10:
                    raise HTTPException(
                        status_code=400,
                        detail="Maximum pause is 10 seconds."
                    )

                audio_parts.append(
                    np.zeros(int(24000 * seconds), dtype=np.float32)
                )
                continue

            # Select voice
            voice = "Ville" if current_language == "FI" else "Danny"

            audio = await run_in_threadpool(
                model.generate,
                part,
                voice=voice
            )

            audio_parts.append(np.asarray(audio, dtype=np.float32))

        if not audio_parts:
            raise HTTPException(status_code=400, detail="No speech text found.")

        final_audio = np.concatenate(audio_parts)

        audio_buffer = BytesIO()
        sf.write(audio_buffer, final_audio, 24000, format="WAV")

        return Response(
            content=audio_buffer.getvalue(),
            media_type="audio/wav",
            headers={
                "Content-Disposition": 'attachment; filename="mixed_speech.wav"'
            }
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
