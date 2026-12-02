import http.client
import json
import os
import threading
from pathlib import Path
import requests
from pydub import AudioSegment
from core.asr_backend.audio_preprocess import normalize_audio_volume
from core.utils import *
from core.utils.models import *

UPLOADED_REFER_URL = None
_REFER_URL_LOCK = threading.Lock()

def upload_file_to_302(file_path):
    api_key = load_key("f5tts.302_api")
    url = "https://api.302.ai/302/upload-file"

    headers = {'Authorization': f'Bearer {api_key}'}
    with open(file_path, 'rb') as fp:
        files = [('file', (os.path.basename(file_path), fp, 'application/octet-stream'))]
        response = requests.post(url, headers=headers, data={}, files=files, timeout=load_timeout("tts", 60))

    if response.status_code == 200:
        response_data = response.json()
        if response_data.get('code') == 200:
            return response_data.get('data')
    raise RuntimeError(f"302.ai file upload failed ({response.status_code}): {response.text[:300]}")

def _f5_tts(text: str, refer_url: str, save_path: str) -> bool:
    api_key = load_key("f5tts.302_api")
    conn = http.client.HTTPSConnection("api.302.ai", timeout=load_timeout("tts", 60))
    payload = json.dumps({"gen_text": text, "ref_audio_url": refer_url, "model_type": "F5-TTS"})
    headers = {'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}

    try:
        conn.request("POST", "/302/submit/f5-tts", payload, headers)
        res = conn.getresponse()
        data = json.loads(res.read().decode("utf-8"))
    finally:
        conn.close()

    if "audio_url" in data and "url" in data["audio_url"]:
        audio_url = data["audio_url"]["url"]
        audio_resp = requests.get(audio_url, timeout=load_timeout("tts", 60))
        audio_resp.raise_for_status()
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(audio_resp.content)
        print(f"Audio file saved to {out_path}")
        return True

    raise RuntimeError(f"302.ai F5-TTS request failed: {data}")

def _merge_audio(files, output: str) -> bool:
    """Merge audio files, add a brief silence"""
    try:
        # Create an empty audio segment
        combined = AudioSegment.empty()
        silence = AudioSegment.silent(duration=100)  # 100ms silence
        
        # Add audio files one by one
        for file in files:
            audio = AudioSegment.from_wav(file)
            combined += audio + silence
        combined += silence
        combined.export(output, format="wav", parameters=["-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1"])
        
        if os.path.getsize(output) == 0:
            rprint(f"[red]Output file size is 0")
            return False
            
        rprint(f"[green]Successfully merged audio files")
        return True
        
    except Exception as e:
        rprint(f"[red]Failed to merge audio: {str(e)}")
        return False
    
def _get_ref_audio(task_df, min_duration=8, max_duration=14.5) -> str:
    """Get reference audio, ensuring the combined audio duration is > min_duration and < max_duration"""
    rprint(f"[blue]🎯 Starting reference audio selection process...")
    
    duration = 0
    selected = []
    
    for _, row in task_df.iterrows():
        current_duration = row['duration']
        
        # Skip if adding this segment would exceed max duration
        if current_duration + duration > max_duration:
            continue
            
        # Add segments until we exceed min duration
        selected.append(row)
        duration += current_duration
        
        # Once we exceed min duration and are under max, we're done
        if duration > min_duration and duration < max_duration:
            break
    
    if not selected:
        rprint(f"[red]❌ No valid segments found (could not reach minimum {min_duration}s duration)")
        return None
        
    rprint(f"[blue]📊 Selected {len(selected)} segments, total duration: {duration:.2f}s")
    
    audio_files = [f"{_AUDIO_REFERS_DIR}/{row['number']}.wav" for row in selected]
    rprint(f"[yellow]🎵 Audio files to merge: {audio_files}")
    
    combined_audio = f"{_AUDIO_REFERS_DIR}/refer.wav"
    success = _merge_audio(audio_files, combined_audio)
    
    if not success:
        rprint(f"[red]❌ Error: Failed to merge audio files")
        return False
    
    rprint(f"[green]✅ Successfully created combined audio: {combined_audio}")
    
    return combined_audio

# Per-speaker clone reference URL cache (separate from the default
# UPLOADED_REFER_URL to avoid the multi-speaker URL-collision bug).
_CLONE_REFER_URLS = {}


def f5_tts_for_videolingo(text: str, save_as: str, number: int, task_df, voice_cfg=None):
    global UPLOADED_REFER_URL

    # Multi-speaker clone path: cache one URL per ref_wav source so
    # different speakers don't overwrite each other's reference.
    if voice_cfg and voice_cfg.get("is_clone") and voice_cfg.get("ref_wav"):
        ref_wav = voice_cfg["ref_wav"]
        with _REFER_URL_LOCK:
            if ref_wav not in _CLONE_REFER_URLS:
                normalized = normalize_audio_volume(
                    ref_wav,
                    f"{_AUDIO_REFERS_DIR}/refer_normalized_clone_{Path(ref_wav).stem}.wav",
                )
                _CLONE_REFER_URLS[ref_wav] = upload_file_to_302(normalized)
                rprint(f"[green]✅ Clone reference uploaded for {ref_wav}")
            refer_url = _CLONE_REFER_URLS[ref_wav]
    else:
        # Default path: merged refer from task_df (shared cache).
        with _REFER_URL_LOCK:
            if UPLOADED_REFER_URL is None:
                refer_path = _get_ref_audio(task_df)
                if not refer_path:
                    raise RuntimeError("F5-TTS: could not build reference audio")
                normalized_refer_path = normalize_audio_volume(refer_path, f"{_AUDIO_REFERS_DIR}/refer_normalized.wav")
                UPLOADED_REFER_URL = upload_file_to_302(normalized_refer_path)
                rprint(f"[green]✅ Reference audio uploaded, URL cached for reuse")
            refer_url = UPLOADED_REFER_URL

    return _f5_tts(text=text, refer_url=refer_url, save_path=save_as)

if __name__ == "__main__":
    test_refer_url = "https://file.302.ai/gpt/imgs/20250226/717e574dc8e440e3b6f8cb4b3acb40e0.mp3"
    test_text = "Hello, world!"
    test_save_as = "test_f5_tts.wav"
    success = _f5_tts(text=test_text, refer_url=test_refer_url, save_path=test_save_as)
    print(f"Test result: {success}")