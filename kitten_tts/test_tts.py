
from kittenml import KittenTTS
import soundfile as sf

print("Loading KittenTTS...")
model = KittenTTS("KittenML/kitten-tts-2-mini")

text = """
Hei! Nimeni on Ahmad.
Asun Tampereella Suomessa.
Opiskelen suomea ja haluan puhua suomea paremmin.
Tänään on hyvä päivä harjoitella suomen kieltä.
"""

voices = ["Aino", "Helmi", "Eero", "Juho", "Ville"]

for voice in voices:
    print(f"Generating {voice}...")
    audio = model.generate(text, voice=voice)
    sf.write(f"{voice.lower()}.wav", audio, 24000)

print("All five Finnish voices generated!")
