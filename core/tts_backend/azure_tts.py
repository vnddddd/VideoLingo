from pathlib import Path
from xml.sax.saxutils import escape as xml_escape
import requests
from core.utils import load_key, load_timeout, except_handler, get_http_session

@except_handler("Failed to generate audio using Azure TTS", retry=3, delay=1)
def azure_tts(text: str, save_path: str, voice_cfg: dict = None) -> None:
    """Azure (302.ai) TTS.

    voice_cfg: optional dict from the C4 speaker router. When provided and
    ``voice_cfg["voice"]`` is truthy, it overrides the global
    ``azure_tts.voice`` config (per-speaker multi-voice). Falsy / missing
    keeps the legacy single-voice behaviour.
    """
    url = "https://api.302.ai/cognitiveservices/v1"

    API_KEY = load_key("azure_tts.api_key")
    if voice_cfg and voice_cfg.get("voice"):
        voice = voice_cfg["voice"]
    else:
        voice = load_key("azure_tts.voice")

    safe_voice = xml_escape(str(voice), {"'": "&apos;", '"': "&quot;"})
    safe_text = xml_escape(str(text))
    payload = f"<speak version='1.0' xml:lang='zh-CN'><voice name='{safe_voice}'>{safe_text}</voice></speak>"
    headers = {
       'Authorization': f'Bearer {API_KEY}',
       'X-Microsoft-OutputFormat': 'riff-16khz-16bit-mono-pcm',
       'Content-Type': 'application/ssml+xml'
    }

    response = get_http_session().post(
        url,
        headers=headers,
        data=payload.encode("utf-8"),
        timeout=load_timeout("tts", 60),
    )
    if response.status_code != 200:
        raise RuntimeError(f"Azure TTS API error {response.status_code}: {response.text[:500]}")

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as f:
        f.write(response.content)
    print(f"Audio saved to {out_path}")

if __name__ == "__main__":
    azure_tts("Hi! Welcome to VideoLingo!", "test.wav")