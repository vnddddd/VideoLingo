from pathlib import Path
import subprocess
from pydub import AudioSegment
from core.utils import *

# Available voices can be listed using edge-tts --list-voices command
# Common English voices:
# en-US-JennyNeural - Female
# en-US-GuyNeural - Male
# en-GB-SoniaNeural - Female British
# Common Chinese voices:
# zh-CN-XiaoxiaoNeural - Female
# zh-CN-YunxiNeural - Male
# zh-CN-XiaoyiNeural - Female
def edge_tts(text, save_path, voice_cfg=None):
    """Edge-TTS.

    voice_cfg: optional dict from the C4 speaker router. When provided and
    ``voice_cfg["voice"]`` is truthy, it overrides the global
    ``edge_tts.voice`` config.
    """
    # Load settings from config file
    edge_set = load_key("edge_tts")
    if voice_cfg and voice_cfg.get("voice"):
        voice = voice_cfg["voice"]
    else:
        voice = edge_set.get("voice", "en-US-JennyNeural")

    # Create output directory if it doesn't exist
    speech_file_path = Path(save_path)
    speech_file_path.parent.mkdir(parents=True, exist_ok=True)

    # edge-tts always outputs MP3 bytes regardless of the file extension, whereas
    # the downstream pipeline validates clips with Python's `wave` module.
    raw_mp3_path = speech_file_path.with_suffix(".edge_tmp.mp3")
    try:
        cmd = ["edge-tts", "--voice", voice, "--text", text, "--write-media", str(raw_mp3_path)]
        subprocess.run(cmd, check=True, timeout=load_timeout("tts", 60))
        seg = AudioSegment.from_file(str(raw_mp3_path))
        seg.export(str(speech_file_path), format="wav")
    finally:
        raw_mp3_path.unlink(missing_ok=True)
    print(f"Audio saved to {speech_file_path}")

if __name__ == "__main__":
    edge_tts("Today is a good day!", "edge_tts.wav")
