import os
import json
import time
import requests
import tempfile
import librosa
import soundfile as sf
from rich import print as rprint
from core.utils import *

# ----------------------------------------
# ISO 639-2 to 1
# ----------------------------------------

iso_639_2_to_1 = {
    "eng": "en",
    "fra": "fr", 
    "deu": "de",
    "ita": "it",
    "spa": "es",
    "rus": "ru",
    "kor": "ko",
    "jpn": "ja",
    "zho": "zh",
    "yue": "zh"
}

# ----------------------------
# elevenlabs format to whisper format
# ----------------------------

SPLIT_GAP = 1
def elev2whisper(elev_json, word_level_timestamp=True):
    raw_words = elev_json.get("words", [])
    # Keep actual spoken tokens; ElevenLabs also emits type="spacing" entries
    # that lack meaningful word text or timestamps.
    words = [
        w for w in raw_words
        if isinstance(w, dict)
        and w.get("type", "word") != "spacing"
        and str(w.get("text", "")).strip()
        and "start" in w
        and "end" in w
    ]
    if not words:
        return {"segments": []}

    segments, seg = [], {
        "text": "",                     # accumulated text
        "start": words[0]["start"],     # seg start time
        "end": words[0]["end"],         # seg end time (updates)
        "speaker_id": words[0].get("speaker_id"),
        "words": []                       # optional per-word info
    }

    for prev, nxt in zip(words, words[1:] + [None]):  # pairwise with sentinel
        seg["text"] += (" " if seg["text"] else "") + prev["text"].strip()
        seg["end"] = prev["end"]
        if word_level_timestamp:
            seg["words"].append({"word": prev["text"].strip(), "start": prev["start"], "end": prev["end"]})
        # decide whether to break the segment
        if nxt is None or (nxt["start"] - prev["end"] > SPLIT_GAP) or (nxt.get("speaker_id") != seg["speaker_id"]):
            seg["text"] = seg["text"].strip()
            if not word_level_timestamp:
                seg.pop("words")
            segments.append(seg)
            if nxt is not None:  # seed next segment
                seg = {
                    "text": "",
                    "start": nxt["start"],
                    "end": nxt["end"],
                    "speaker_id": nxt.get("speaker_id"),
                    "words": []
                }
    return {"segments": segments}

def transcribe_audio_elevenlabs(raw_audio_path, vocal_audio_path, start = None, end = None):
    rprint(f"[cyan]🎤 Processing audio transcription, file path: {vocal_audio_path}[/cyan]")
    LOG_FILE = f"output/log/elevenlabs_transcribe_{start}_{end}.json"
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    # Decode only the requested slice
    offset = float(start) if start is not None else 0.0
    slice_duration = max(0.0, float(end) - offset) if end is not None else None
    y_slice, sr = librosa.load(vocal_audio_path, sr=16000, offset=offset, duration=slice_duration)
    start = offset

    # Create temporary file for the sliced audio
    with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as temp_file:
        temp_filepath = temp_file.name
    sf.write(temp_filepath, y_slice, sr, format='MP3')

    try:
        api_key = load_key("whisper.elevenlabs_api_key")
        base_url = "https://api.elevenlabs.io/v1/speech-to-text"
        headers = {"xi-api-key": api_key}

        cfg_lang = load_key("whisper.language")
        data = {
            "model_id": "scribe_v1",
            "timestamps_granularity": "word",
            "diarize": True,
            "num_speakers": None,
            "tag_audio_events": False
        }
        if cfg_lang and cfg_lang != "auto":
            data["language_code"] = cfg_lang

        with open(temp_filepath, 'rb') as audio_file:
            files = {"file": (os.path.basename(temp_filepath), audio_file, 'audio/mpeg')}
            start_time = time.time()
            response = requests.post(base_url, headers=headers, data=data, files=files, timeout=load_timeout("asr_upload", 180))

        rprint(f"[yellow]API request sent, status code: {response.status_code}[/yellow]")
        response.raise_for_status()
        result = response.json()

        # save detected language
        raw_lang = result.get("language_code")
        if raw_lang:
            detected_language = iso_639_2_to_1.get(raw_lang, raw_lang)
            update_key("whisper.detected_language", detected_language)

        # Adjust timestamps for all words by adding the start time
        if start and 'words' in result:
            for word in result['words']:
                if 'start' in word and word['start'] is not None:
                    word['start'] += start
                if 'end' in word and word['end'] is not None:
                    word['end'] += start

        rprint(f"[green]✓ Transcription completed in {time.time() - start_time:.2f} seconds[/green]")
        parsed_result = elev2whisper(result, word_level_timestamp=True)
        os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
        with open(LOG_FILE, "w", encoding="utf-8") as f:
            json.dump(parsed_result, f, indent=4, ensure_ascii=False)
        return parsed_result
    finally:
        # Clean up the temporary file
        if os.path.exists(temp_filepath):
            os.remove(temp_filepath)

if __name__ == "__main__":
    file_path = input("Enter local audio file path (mp3 format): ")
    language = input("Enter language code for transcription (en or zh or other...): ")
    result = transcribe_audio_elevenlabs(file_path, language_code=language)
    print(result)
    
    # Save result to file
    with open("output/transcript.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)
