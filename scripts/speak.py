"""Optional speech helpers. Soft-fail when optional packages are missing."""

from __future__ import annotations

import os

import requests
from config import Config

cfg = Config()

try:
    from playsound import playsound
except ImportError:  # pragma: no cover - optional dependency
    playsound = None

try:
    import gtts
except ImportError:  # pragma: no cover - optional dependency
    gtts = None


voices = ["ErXwobaYiN019PkySvjV", "EXAVITQu4vr4xnSDxMaL"]

tts_headers = {
    "Content-Type": "application/json",
    "xi-api-key": cfg.elevenlabs_api_key,
}


def eleven_labs_speech(text, voice_index=0):
    """Speak text using elevenlabs.io's API (optional; not required for local runs)."""
    if playsound is None:
        print("playsound is not installed; skipping ElevenLabs speech.")
        return False
    tts_url = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}".format(
        voice_id=voices[voice_index]
    )
    formatted_message = {"text": text}
    response = requests.post(tts_url, headers=tts_headers, json=formatted_message)

    if response.status_code == 200:
        with open("speech.mpeg", "wb") as f:
            f.write(response.content)
        playsound("speech.mpeg")
        os.remove("speech.mpeg")
        return True
    print("Request failed with status code:", response.status_code)
    print("Response content:", response.content)
    return False


def gtts_speech(text):
    if gtts is None or playsound is None:
        print("gTTS/playsound not installed; skipping speech.")
        return
    tts = gtts.gTTS(text)
    tts.save("speech.mp3")
    playsound("speech.mp3")
    os.remove("speech.mp3")


def macos_tts_speech(text):
    os.system(f'say "{text}"')


def say_text(text, voice_index=0):
    if not cfg.elevenlabs_api_key:
        if cfg.use_mac_os_tts == "True":
            macos_tts_speech(text)
        else:
            gtts_speech(text)
    else:
        success = eleven_labs_speech(text, voice_index)
        if not success:
            gtts_speech(text)
