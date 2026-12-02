import ast
import os
import wave
import pandas as pd
import numpy as np
from pydub import AudioSegment
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.console import Console
from core.utils import *
from core.utils.loudness import normalize_audio_file
from core.utils.output_names import export_output_file
from core.utils.models import *
console = Console()

DUB_VOCAL_FILE = 'output/dub.mp3'
DUB_NORMALIZED_FILE = 'output/dub_loudnorm.mp3'

DUB_SUB_FILE = 'output/dub.srt'
OUTPUT_FILE_TEMPLATE = f"{_AUDIO_SEGS_DIR}/{{}}.wav"

def _parse_cell_list(value):
    if not isinstance(value, str):
        return value
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        # Backward compatibility for older xlsx cells written with numpy 2.x np.float64(...) repr
        return eval(value, {"__builtins__": {}}, {"np": np})


def load_and_flatten_data(excel_file):
    """Load and flatten Excel data"""
    df = pd.read_excel(excel_file)
    lines = [_parse_cell_list(line) for line in df['lines'].tolist()]
    lines = [item for sublist in lines for item in sublist]

    new_sub_times = [_parse_cell_list(time) for time in df['new_sub_times'].tolist()]
    new_sub_times = [item for sublist in new_sub_times for item in sublist]

    return df, lines, new_sub_times

def get_audio_files(df):
    """Generate a list of audio file paths"""
    audios = []
    for index, row in df.iterrows():
        number = row['number']
        line_count = len(_parse_cell_list(row['lines']))
        for line_index in range(line_count):
            temp_file = OUTPUT_FILE_TEMPLATE.format(f"{number}_{line_index}")
            audios.append(temp_file)
    return audios

def process_audio_segment(audio_file, fallback_duration_ms=100):
    """Process one WAV segment, tolerating zero-frame files from ultra-short subtitles."""
    try:
        with wave.open(audio_file, 'rb') as wav_file:
            frames = wav_file.getnframes()
            frame_rate = wav_file.getframerate()
            if frames <= 0 or frame_rate <= 0:
                rprint(f"[yellow]Empty audio segment detected, using silence: {audio_file}[/yellow]")
                return AudioSegment.silent(duration=fallback_duration_ms, frame_rate=16000)
    except (wave.Error, EOFError, FileNotFoundError) as exc:
        raise RuntimeError(f"Invalid audio segment {audio_file}: {exc}") from exc

    # Decode the wav directly with pydub.  The previous detour
    # (ffmpeg wav -> temp.mp3, then AudioSegment.from_mp3) blew up on
    # very short clips: the 50ms silent fallback produced by VAD / the
    # empty-or-single-char-text branch encoded to a <1KB mp3, and
    # ffmpeg's mp3 demuxer then aborted with
    # "Failed to read frame size: Could not seek to 1026 / Invalid argument".
    # pydub's wav reader handles 1-frame files just fine, and the final
    # `merged_audio.export(format="mp3", parameters=["-b:a","64k"])`
    # below already re-encodes everything to the same target format,
    # so the intermediate mp3 was pure waste anyway.
    audio_segment = (
        AudioSegment.from_wav(audio_file)
        .set_frame_rate(16000)
        .set_channels(1)
    )
    return audio_segment

def merge_audio_segments(audios, new_sub_times, sample_rate):
    # Assemble raw 16-bit mono PCM chunks in a list and join once at the end:
    # avoids O(N^2) buffer copies of AudioSegment.__iadd__ and keeps absolute
    # sample-accurate alignment (so skipped/short clips never drift later cues).
    sample_width = 2
    pcm_chunks: list[bytes] = []
    current_samples = 0

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), BarColumn(), TaskProgressColumn()) as progress:
        merge_task = progress.add_task("Merging audio segments...", total=len(audios))

        for audio_file, time_range in zip(audios, new_sub_times):
            if not os.path.exists(audio_file):
                console.print(f"[bold yellow]Warning: File {audio_file} does not exist, skipping...[/bold yellow]")
                progress.advance(merge_task)
                continue

            audio_segment = (
                process_audio_segment(audio_file)
                .set_frame_rate(sample_rate)
                .set_channels(1)
                .set_sample_width(sample_width)
            )
            start_time, _end_time = time_range
            target_samples = max(0, int(round(float(start_time) * sample_rate)))

            if target_samples > current_samples:
                silence_samples = target_samples - current_samples
                pcm_chunks.append(b"\x00" * (silence_samples * sample_width))
                current_samples = target_samples

            raw = audio_segment.raw_data
            pcm_chunks.append(raw)
            current_samples += len(raw) // sample_width
            progress.advance(merge_task)

    return AudioSegment(
        data=b"".join(pcm_chunks),
        sample_width=sample_width,
        frame_rate=sample_rate,
        channels=1,
    )

def create_srt_subtitle():
    df, lines, new_sub_times = load_and_flatten_data(_8_1_AUDIO_TASK)
    
    with open(DUB_SUB_FILE, 'w', encoding='utf-8') as f:
        for i, ((start_time, end_time), line) in enumerate(zip(new_sub_times, lines), 1):
            start_str = f"{int(start_time//3600):02d}:{int((start_time%3600)//60):02d}:{int(start_time%60):02d},{int((start_time*1000)%1000):03d}"
            end_str = f"{int(end_time//3600):02d}:{int((end_time%3600)//60):02d}:{int(end_time%60):02d},{int((end_time*1000)%1000):03d}"
            
            f.write(f"{i}\n")
            f.write(f"{start_str} --> {end_str}\n")
            f.write(f"{line}\n\n")
    
    exported_subtitle = export_output_file(DUB_SUB_FILE)
    rprint(f"[bold green]OK: Subtitle file created: {exported_subtitle}[/bold green]")


def normalize_dub_audio():
    """Create the loudness-balanced dub used by the Web UI."""
    console.print("[bold cyan]Normalizing final dubbed audio...[/bold cyan]")
    measured_lufs, sample_rate, audio_filter = normalize_audio_file(
        DUB_VOCAL_FILE,
        DUB_NORMALIZED_FILE,
        bitrate="96k",
    )
    console.print(
        f"[bold green]OK: Dub loudness measured {measured_lufs:.1f} LUFS; "
        f"normalized at {sample_rate} Hz with {audio_filter}[/bold green]"
    )
    exported_audio = export_output_file(DUB_NORMALIZED_FILE)
    export_output_file(DUB_SUB_FILE)
    console.print(f"[bold green]Output file: {exported_audio}[/bold green]")
    return DUB_NORMALIZED_FILE

def merge_full_audio():
    """Main function: Process the complete audio merging process"""
    console.print("\n[bold cyan]Starting audio merging process...[/bold cyan]")
    
    with console.status("[bold cyan]Loading data from Excel...[/bold cyan]"):
        df, lines, new_sub_times = load_and_flatten_data(_8_1_AUDIO_TASK)
    console.print("[bold green]OK: Data loaded successfully[/bold green]")
    
    with console.status("[bold cyan]Getting audio file list...[/bold cyan]"):
        audios = get_audio_files(df)
    console.print(f"[bold green]OK: Found {len(audios)} audio segments[/bold green]")
    
    with console.status("[bold cyan]Generating subtitle file...[/bold cyan]"):
        create_srt_subtitle()
    
    if not audios:
        raise ValueError("No audio segments found in tts_tasks.xlsx")
    if not os.path.exists(audios[0]):
        raise FileNotFoundError(f"First audio segment does not exist: {audios[0]}")
    
    sample_rate = 16000
    console.print(f"[bold green]OK: Sample rate: {sample_rate}Hz[/bold green]")

    console.print("[bold cyan]Starting audio merge process...[/bold cyan]")
    merged_audio = merge_audio_segments(audios, new_sub_times, sample_rate)
    
    with console.status("[bold cyan]Exporting final audio file...[/bold cyan]"):
        merged_audio = merged_audio.set_frame_rate(16000).set_channels(1)
        merged_audio.export(DUB_VOCAL_FILE, format="mp3", parameters=["-b:a", "64k"])
    console.print(f"[bold green]OK: Audio file successfully merged![/bold green]")
    exported_audio = export_output_file(DUB_VOCAL_FILE)
    console.print(f"[bold green]Output file: {exported_audio}[/bold green]")

if __name__ == "__main__":
    merge_full_audio()
