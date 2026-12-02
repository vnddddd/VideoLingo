from pathlib import Path
import requests
import json
from core.utils import load_key, except_handler, load_timeout, get_http_session

BASE_URL = "https://api.302.ai/v1/audio/speech"
VOICE_LIST = ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]
# voice options: alloy, echo, fable, onyx, nova, and shimmer
# refer to: https://platform.openai.com/docs/guides/text-to-speech/quickstart
@except_handler("Failed to generate audio using OpenAI TTS", retry=3, delay=1)
def openai_tts(text, save_path, voice_cfg=None):
    """OpenAI (302.ai) TTS.

    voice_cfg: optional dict from the C4 speaker router. When provided and
    ``voice_cfg["voice"]`` is truthy, it overrides the global
    ``openai_tts.voice`` config. Voice still must be in VOICE_LIST.
    """
    API_KEY = load_key("openai_tts.api_key")
    if voice_cfg and voice_cfg.get("voice"):
        voice = voice_cfg["voice"]
    else:
        voice = load_key("openai_tts.voice")
    payload = json.dumps({
        "model": "tts-1",
        "input": text,
        "voice": voice,
        "response_format": "wav"
    })
    
    if voice not in VOICE_LIST:
        raise ValueError(f"Invalid voice: {voice}. Please choose from {VOICE_LIST}")
    headers = {'Authorization': f"Bearer {API_KEY}", 'Content-Type': 'application/json'}
    
    speech_file_path = Path(save_path)
    speech_file_path.parent.mkdir(parents=True, exist_ok=True)
    
    response = get_http_session().post(BASE_URL, headers=headers, data=payload, timeout=load_timeout("tts", 60))
    
    if response.status_code == 200:
        with open(speech_file_path, 'wb') as f:
            f.write(response.content)
        print(f"Audio saved to {speech_file_path}")
    else:
        raise RuntimeError(f"OpenAI TTS API error {response.status_code}: {response.text[:500]}")

if __name__ == "__main__":
    openai_tts("Hi! Welcome to VideoLingo!", "test.wav")