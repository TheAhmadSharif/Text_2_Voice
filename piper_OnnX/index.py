
import io
import wave
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

# Support both older and newer Piper package versions
try:
    from piper_tts import PiperVoice
except ImportError:
    from piper import PiperVoice


# ----------------------------------
# Configuration
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Available voice models
VOICE_MODELS = {}

for model_path in BASE_DIR.glob("*.onnx"):
    config_path = Path(str(model_path) + ".json")

    if config_path.exists():
        voice_id = model_path.stem

        VOICE_MODELS[voice_id] = {
            "id": voice_id,
            "name": voice_id.replace("_", " "),
            "language": "Finnish",
            "model_path": model_path
        }

# Loaded models are kept in memory
LOADED_VOICES = {}


# ----------------------------------
# Load models at application startup
# ----------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    for voice_id, details in VOICE_MODELS.items():
        logger.info(f"Loading voice: {voice_id}")

        LOADED_VOICES[voice_id] = await run_in_threadpool(
            PiperVoice.load,
            str(details["model_path"])
        )

        logger.info(f"Loaded: {voice_id}")

    yield

    LOADED_VOICES.clear()


app = FastAPI(
    title="Finnish Text-to-Speech API",
    description="Local Finnish TTS powered by Piper",
    version="1.0.0",
    lifespan=lifespan
)


# CORS (useful when frontend is hosted separately)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


# ----------------------------------
# Request schema
# ----------------------------------

class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    voice: str = "fi_FI-harri-medium"


# ----------------------------------
# Homepage
# ----------------------------------

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")


# ----------------------------------
# GET /voices
# ----------------------------------

@app.get("/voices")
def get_voices():

    voices = []

    for voice_id, details in VOICE_MODELS.items():
        voices.append({
            "id": voice_id,
            "name": details["name"],
            "language": details["language"],
            "loaded": voice_id in LOADED_VOICES
        })

    return {
        "total": len(voices),
        "voices": voices
    }


# ----------------------------------
# POST /tts
# ----------------------------------

def generate_audio(text, voice_id):

    voice = LOADED_VOICES[voice_id]

    audio_buffer = io.BytesIO()

    with wave.open(audio_buffer, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)

    audio_buffer.seek(0)

    return audio_buffer


@app.post("/tts")
async def text_to_speech(request: TTSRequest):

    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Please enter some text."
        )

    voice_id = request.voice

    if voice_id not in LOADED_VOICES:
        raise HTTPException(
            status_code=400,
            detail="Voice not found or not loaded."
        )

    try:
        audio_buffer = await run_in_threadpool(
            generate_audio,
            text,
            voice_id
        )

        return StreamingResponse(
            audio_buffer,
            media_type="audio/wav",
            headers={
                "Content-Disposition":
                    'attachment; filename="finnish_speech.wav"'
            }
        )

    except Exception as error:
        logger.exception("TTS generation failed")

        raise HTTPException(
            status_code=500,
            detail=f"Speech generation failed: {str(error)}"
        )
