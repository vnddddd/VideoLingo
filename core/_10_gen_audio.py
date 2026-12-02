import ast
import os
import re
import time
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from pydub import AudioSegment
from rich.console import Console
from rich.progress import Progress
from concurrent.futures import ThreadPoolExecutor, as_completed

from core.utils import *
from core.utils.models import *
from core.asr_backend.audio_preprocess import get_audio_duration
from core.prompts import get_subtitle_trim_prompt
from core.tts_backend.tts_main import BadTTSAudioError, tts_main

console = Console()

TEMP_FILE_TEMPLATE = f"{_AUDIO_TMP_DIR}/{{}}_temp.wav"
OUTPUT_FILE_TEMPLATE = f"{_AUDIO_SEGS_DIR}/{{}}.wav"
# Warm up 1 row serially to validate credentials, load VAD, and register any
# cloned voice before fanning out across tts_max_workers. Using 5 rows used to
# serialize half of a short video and add ~15-25s of idle wait.
WARMUP_SIZE = 1
SAFE_TIMELINE_OVERRUN_SECONDS = 1.0
# Length of the silent clip that replaces a line whose TTS never came back at a
# speakable length. Kept at the minimum segment so the chunk still fits.
BAD_TTS_FALLBACK_MS = 300
from core.tts_backend.tts_vad import (
    MIN_SEGMENT_DURATION_MS,
    ensure_non_empty_wav as _ensure_non_empty_wav,
)
from core.tts_backend.soniox_tts import (
    clamp_speed as _clamp_soniox_speed,
    configured_speed as _soniox_configured_speed,
)

# Backend whose TTS can render a line at a chosen speaking rate. ffmpeg atempo
# stretches an already-rendered wav and degrades as the factor grows, so when a
# line does not fit we would rather re-render it faster than stretch it harder.
NATIVE_SPEED_TTS_METHOD = 'soniox_tts'

# Soniox allows only 3 concurrent REST requests, while the chunk-adjust stage
# runs with ffmpeg_max_workers (12 by default). Gate the TTS calls alone so
# ffmpeg keeps its parallelism and we never trip the provider's limit.
NATIVE_SPEED_MAX_CONCURRENCY = 3
_native_speed_semaphore = threading.Semaphore(NATIVE_SPEED_MAX_CONCURRENCY)


def native_speed_enabled() -> bool:
    """True when the configured backend can render at a chosen speaking rate."""
    return load_key("tts_method") == NATIVE_SPEED_TTS_METHOD


def render_line_at_native_speed(
    text: str,
    temp_file: str,
    output_file: str,
    speed_factor: float,
    number,
    tasks_df: pd.DataFrame,
    speaker_id,
) -> bool:
    """Re-render a line at the target speaking rate instead of atempo-stretching it.

    ffmpeg atempo resamples already-rendered audio and its artefacts grow with
    the factor; asking the model to speak at that rate instead yields natural
    speech. When the rate needed is beyond what the backend accepts, the backend
    takes what it can and ffmpeg covers the small remainder.

    Costs one extra TTS call per adjusted line, so callers should only reach for
    it when the backend actually supports it.

    Returns False when there is nothing the backend can do, leaving the caller
    to fall back to ffmpeg.
    """
    if abs(speed_factor - 1.0) < 0.001:
        return False

    base_speed = _soniox_configured_speed()
    native_speed = _clamp_soniox_speed(base_speed * speed_factor)
    # Clamped straight back to the baseline: nothing gained by re-rendering.
    if native_speed is None or abs(native_speed - base_speed) < 0.001:
        return False

    # What plain ffmpeg would have produced from the take we already have.
    target_duration = get_audio_duration(temp_file) / speed_factor
    if target_duration <= 0:
        return False

    # tts_main treats an existing file as a finished resume artefact and returns
    # without regenerating, so clear it before asking for a new rate.
    if os.path.exists(output_file):
        os.remove(output_file)
    with _native_speed_semaphore:
        tts_main(text, output_file, number, tasks_df, speaker_id=speaker_id, speed=native_speed)
    _ensure_non_empty_wav(output_file)

    # Rate control tracks the ratio closely (measured 1.325x for speed 1.3), but
    # each render varies by a few percent, and anything past the backend's cap
    # is only partly covered by the rate anyway. So measure what came back
    # rather than trusting the ratio, and let ffmpeg close the gap. Coming up
    # short is fine -- the timeline is built from measured durations either way.
    actual = get_audio_duration(output_file)
    if actual > target_duration:
        residual_file = f"{output_file}.residual.tmp.wav"
        try:
            adjust_audio_speed(output_file, residual_file, actual / target_duration)
            os.replace(residual_file, output_file)
        finally:
            if os.path.exists(residual_file):
                os.remove(residual_file)
    return True


class AudioFitTooFastError(Exception):
    """Raised when fitting audio would exceed speed_factor.max."""

    def __init__(self, input_file: str, needed_speed: float, max_speed: float):
        super().__init__(
            f"Cannot fit audio segment {input_file}: needs speed factor "
            f"{needed_speed:.3f}, configured max is {max_speed:.3f}"
        )
        self.input_file = input_file
        self.needed_speed = needed_speed
        self.max_speed = max_speed

def parse_df_srt_time(time_str: str) -> float:
    """Convert SRT time format to seconds"""
    hours, minutes, seconds = time_str.strip().split(':')
    seconds, milliseconds = seconds.split('.')
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(milliseconds) / 1000

def _build_atempo_filter(speed_factor: float) -> str:
    """Build a valid ffmpeg atempo filter chain for any positive speed factor.

    Older ffmpeg builds reject a single atempo outside [0.5, 2.0]; chaining
    keeps every stage within [0.5, 2.0] while preserving the exact ratio.
    """
    if speed_factor <= 0:
        raise ValueError(f"speed_factor must be positive, got {speed_factor}")
    factors = []
    remaining = float(speed_factor)
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={f:.6f}".rstrip("0").rstrip(".") for f in factors)


def adjust_audio_speed(input_file: str, output_file: str, speed_factor: float) -> None:
    """Adjust audio speed and handle edge cases"""
    # If the speed factor is close to 1, directly copy the file
    if abs(speed_factor - 1.0) < 0.001:
        shutil.copy2(input_file, output_file)
        _ensure_non_empty_wav(output_file)
        return

    atempo_filter = _build_atempo_filter(speed_factor)
    cmd = ['ffmpeg', '-i', input_file, '-filter:a', atempo_filter, '-y', output_file]
    input_duration = get_audio_duration(input_file)
    max_retries = 2
    for attempt in range(max_retries):
        try:
            subprocess.run(cmd, check=True, stderr=subprocess.PIPE)
            _ensure_non_empty_wav(output_file)
            output_duration = get_audio_duration(output_file)
            expected_duration = input_duration / speed_factor
            diff = output_duration - expected_duration
            # If ffmpeg leaves a short clip slightly long, retry with a refined
            # speed factor. Do not hard-trim the tail; that can cut speech.
            if output_duration >= expected_duration * 1.02 and input_duration < 3 and diff <= 0.1:
                refined_speed_factor = speed_factor * (output_duration / expected_duration)
                refined_cmd = ['ffmpeg', '-i', input_file, '-filter:a', _build_atempo_filter(refined_speed_factor), '-y', output_file]
                subprocess.run(refined_cmd, check=True, stderr=subprocess.PIPE)
                _ensure_non_empty_wav(output_file)
                print(f"Refined speed adjustment to expected duration: {expected_duration:.2f} seconds")
                return
            elif output_duration >= expected_duration * 1.02:
                raise Exception(f"Audio duration abnormal: input file={input_file}, output file={output_file}, speed factor={speed_factor}, input duration={input_duration:.2f}s, output duration={output_duration:.2f}s")
            return
        except subprocess.CalledProcessError as e:
            if attempt < max_retries - 1:
                rprint(f"[yellow]Warning: Audio speed adjustment failed, retrying in 1s ({attempt + 1}/{max_retries})[/yellow]")
                time.sleep(1)
            else:
                rprint(f"[red]Error: Audio speed adjustment failed, max retries reached ({max_retries})[/red]")
                raise e

def fit_audio_to_duration(input_file: str, target_duration: float, current_speed_factor: float) -> float:
    """Speed up one generated segment so the chunk can fit its target timeline."""
    min_duration = MIN_SEGMENT_DURATION_MS / 1000
    if target_duration <= min_duration:
        raise Exception(
            f"Cannot fit audio segment {input_file}: target duration "
            f"{target_duration:.3f}s is too short"
        )

    original_duration = get_audio_duration(input_file)
    if original_duration <= target_duration:
        return original_duration

    extra_speed_factor = original_duration / target_duration
    max_speed_factor = float(load_key("speed_factor.max"))
    effective_speed_factor = current_speed_factor * extra_speed_factor
    if effective_speed_factor > max_speed_factor:
        raise AudioFitTooFastError(input_file, effective_speed_factor, max_speed_factor)

    temp_file = f"{input_file}.fit.tmp.wav"
    try:
        adjust_audio_speed(input_file, temp_file, extra_speed_factor)
        os.replace(temp_file, input_file)
        _ensure_non_empty_wav(input_file)
        return get_audio_duration(input_file)
    finally:
        if os.path.exists(temp_file):
            os.remove(temp_file)


def parse_lines_value(lines):
    if isinstance(lines, str):
        return ast.literal_eval(lines)
    return list(lines)


def get_row_speaker_id(row: pd.Series):
    if 'speaker_id' not in row.index:
        return None
    speaker_id = row['speaker_id']
    if speaker_id is None or (isinstance(speaker_id, float) and pd.isna(speaker_id)):
        return None
    return speaker_id


def shorten_text_for_audio_fit(text: str, target_duration: float) -> str:
    rprint(
        f"[yellow]Audio still needs more than speed_factor.max; asking LLM to "
        f"shorten subtitle for {target_duration:.2f}s raw TTS[/yellow]"
    )
    prompt = get_subtitle_trim_prompt(text, target_duration)

    def valid_trim(response):
        if 'result' not in response or not str(response['result']).strip():
            return {'status': 'error', 'message': 'No result in response'}
        return {'status': 'success', 'message': ''}

    try:
        response = ask_gpt(prompt, resp_type='json', log_title='audio_fit_sub_trim', valid_def=valid_trim)
        shortened_text = str(response['result']).strip()
    except Exception:
        rprint("[bold red]LLM shortening failed; falling back to punctuation cleanup[/bold red]")
        shortened_text = re.sub(r'[,.!?;:，。！？；：]', ' ', text).strip()

    rprint(f"[green]Subtitle shortened for audio fit:[/green] {text} -> {shortened_text}")
    return shortened_text or text


def is_short_unshrinkable_text(text: str) -> bool:
    compact = re.sub(r'[^\w\u4e00-\u9fff]', '', str(text))
    return len(compact) <= 6


def regenerate_adjusted_line(tasks_df: pd.DataFrame, row_index: int, line_index: int, text: str, speed_factor: float, speed: Optional[float] = None) -> str:
    row = tasks_df.iloc[row_index]
    number = row['number']
    temp_file = TEMP_FILE_TEMPLATE.format(f"{number}_{line_index}")
    output_file = OUTPUT_FILE_TEMPLATE.format(f"{number}_{line_index}")
    for path in (temp_file, output_file):
        if os.path.exists(path):
            os.remove(path)

    tts_main(text, temp_file, number, tasks_df, speaker_id=get_row_speaker_id(row), speed=speed)
    _ensure_non_empty_wav(temp_file)
    adjust_audio_speed(temp_file, output_file, speed_factor)

    lines = parse_lines_value(tasks_df.at[row_index, 'lines'])
    real_dur = 0
    for idx in range(len(lines)):
        line_temp_file = TEMP_FILE_TEMPLATE.format(f"{number}_{idx}")
        if os.path.exists(line_temp_file):
            real_dur += get_audio_duration(line_temp_file)
    tasks_df.at[row_index, 'real_dur'] = real_dur
    return output_file


def try_native_speed_refit(
    tasks_df: pd.DataFrame,
    row_index: int,
    line_index: int,
    output_file: str,
    target_duration: float,
    speed_factor: float,
) -> Optional[str]:
    """Re-render one line at a faster native TTS rate instead of stretching it.

    Only worth doing when ffmpeg alone cannot reach the target within
    speed_factor.max: the alternative there is an LLM rewrite that drops words,
    whereas re-rendering keeps the line intact.

    The native rate is deliberately NOT counted against speed_factor.max. That
    budget exists to bound ffmpeg atempo, which resamples an already-rendered
    wav and adds artefacts as it grows; asking the model to simply speak faster
    produces natural speech with none of that. Folding the two together would
    keep the end-to-end ratio constant and make this refit a no-op.

    Returns the re-rendered output file, or None when the backend has no native
    rate control or has no headroom left.
    """
    if load_key("tts_method") != NATIVE_SPEED_TTS_METHOD:
        return None

    duration = get_audio_duration(output_file)
    if duration <= target_duration:
        return None

    base_speed = _soniox_configured_speed()
    native_speed = _clamp_soniox_speed(base_speed * (duration / target_duration))
    # Already at the backend's cap, or the configured baseline sits above it.
    if native_speed is None or native_speed <= base_speed + 0.001:
        return None

    lines = parse_lines_value(tasks_df.at[row_index, 'lines'])
    rprint(
        f"[cyan]Re-rendering line at native TTS speed {native_speed:.2f} "
        f"(baseline {base_speed:.2f}) to fit {target_duration:.2f}s[/cyan]"
    )
    return regenerate_adjusted_line(
        tasks_df,
        row_index,
        line_index,
        str(lines[line_index]),
        speed_factor,
        speed=native_speed,
    )


def fit_or_shorten_line(
    tasks_df: pd.DataFrame,
    row_index: int,
    line_index: int,
    output_file: str,
    target_duration: float,
    speed_factor: float,
    max_rewrites: int = 2,
    allow_overrun: bool = True,
) -> float:
    max_speed_factor = float(load_key("speed_factor.max"))
    min_duration = MIN_SEGMENT_DURATION_MS / 1000
    lines = parse_lines_value(tasks_df.at[row_index, 'lines'])
    current_text = str(lines[line_index])
    duration = get_audio_duration(output_file)
    overrun = duration - target_duration

    if target_duration <= min_duration:
        if allow_overrun and overrun <= SAFE_TIMELINE_OVERRUN_SECONDS:
            rprint(
                f"[yellow]Audio target is too short ({target_duration:.3f}s); keeping current audio "
                f"and allowing {overrun:.3f}s overrun: {current_text}[/yellow]"
            )
            return duration
        raise Exception(
            f"Cannot fit audio segment {output_file}: target duration "
            f"{target_duration:.3f}s is too short and overrun {overrun:.3f}s exceeds "
            f"{SAFE_TIMELINE_OVERRUN_SECONDS:.3f}s"
        )

    raw_target_duration = target_duration * max_speed_factor * 0.95

    # Give native rate control first refusal, but only once ffmpeg alone is out
    # of reach: it costs an extra TTS call, so lines that already fit must not
    # pay for it. On success the line keeps every word that an LLM rewrite would
    # otherwise have dropped.
    if duration > target_duration and speed_factor * (duration / target_duration) > max_speed_factor:
        refit_file = try_native_speed_refit(
            tasks_df, row_index, line_index, output_file, target_duration, speed_factor
        )
        if refit_file is not None:
            output_file = refit_file

    for rewrite_attempt in range(max_rewrites + 1):
        try:
            return fit_audio_to_duration(output_file, target_duration, speed_factor)
        except AudioFitTooFastError:
            duration = get_audio_duration(output_file)
            overrun = duration - target_duration
            if allow_overrun and overrun <= SAFE_TIMELINE_OVERRUN_SECONDS:
                rprint(
                    f"[yellow]Audio exceeds target by {overrun:.3f}s; keeping current audio "
                    f"and allowing timeline overrun: {current_text}[/yellow]"
                )
                return duration

            if rewrite_attempt >= max_rewrites:
                raise

            shortened_text = shorten_text_for_audio_fit(current_text, raw_target_duration)
            if shortened_text == current_text:
                if allow_overrun and is_short_unshrinkable_text(current_text):
                    rprint(
                        f"[yellow]Short subtitle cannot be shortened safely; keeping current audio "
                        f"and allowing {overrun:.3f}s overrun: {current_text}[/yellow]"
                    )
                    return duration
                raise

            current_text = shortened_text
            lines[line_index] = shortened_text
            tasks_df.at[row_index, 'lines'] = lines
            tasks_df.at[row_index, 'text'] = ' '.join(str(line) for line in lines)
            output_file = regenerate_adjusted_line(
                tasks_df,
                row_index,
                line_index,
                shortened_text,
                speed_factor,
            )

    return get_audio_duration(output_file)


# Lines that never got usable audio, surfaced at the end of the run instead of
# being buried in a 100k-line log.
_UNVOICED_LINES: list[tuple] = []
_unvoiced_lock = threading.Lock()


def _write_fallback_silence(path: str) -> None:
    """Hold the cue's slot on the timeline when no audio could be produced."""
    segment = AudioSegment.silent(duration=BAD_TTS_FALLBACK_MS)
    segment.set_frame_rate(16000).set_channels(1).set_sample_width(2).export(path, format="wav")


def _record_unvoiced(number, line_index, text, exc) -> None:
    with _unvoiced_lock:
        _UNVOICED_LINES.append((number, line_index, text, str(exc)))


def print_unvoiced_summary() -> None:
    """Print the unvoiced lines once, so a defect cannot hide behind a long run."""
    with _unvoiced_lock:
        rows = list(_UNVOICED_LINES)
    if not rows:
        return
    body = "\n".join(
        f"  {number}_{line_index}  {text[:60]}" for number, line_index, text, _ in rows
    )
    rprint(
        f"[bold red]\n{len(rows)} line(s) could NOT be dubbed. They keep their "
        f"subtitle but play no voice:\n{body}\n"
        f"Full report: output/log/tts_failures.jsonl\n"
        f"Re-run to retry just these lines, or split the subtitle before dubbing.[/bold red]"
    )


def process_row(row: pd.Series, tasks_df: pd.DataFrame) -> Tuple[int, float]:
    """Helper function for processing single row data"""
    number = row['number']
    lines = parse_lines_value(row['lines'])
    # 🎙️ multi-speaker (plan_multispeaker C4-S3): forward per-row speaker_id to
    # tts_main so the router can pick the right voice/method. Column is created
    # by _8_1_audio_task.py from the sidecar; absent or NaN ⇒ legacy single-voice.
    speaker_id = get_row_speaker_id(row)
    real_dur = 0
    for line_index, line in enumerate(lines):
        temp_file = TEMP_FILE_TEMPLATE.format(f"{number}_{line_index}")
        try:
            tts_main(line, temp_file, number, tasks_df, speaker_id=speaker_id)
        except BadTTSAudioError as exc:
            # Nothing intelligible came back and even the leading speech could
            # not be salvaged. Keep the cue on the timeline (so timings stay
            # aligned) but record it loudly: an unvoiced line is a real defect
            # the user must see, never a silent, invisible substitution.
            rprint(
                f"[bold red][UNVOICED LINE] {number}_{line_index} has no usable audio "
                f"({exc}); its subtitle stays on screen but is NOT dubbed. "
                f"Listed in output/log/tts_failures.jsonl[/bold red]"
            )
            _write_fallback_silence(temp_file)
            _record_unvoiced(number, line_index, str(line), exc)
        # tts_main applies the mandatory silero-vad post-trim only after
        # raw-output BadTTS duration/retry/fallback decisions have completed.
        # The duration recorded here is the post-VAD duration used by merge_chunks
        # to calculate ffmpeg speed adjustment later.
        _ensure_non_empty_wav(temp_file)
        real_dur += get_audio_duration(temp_file)
    return number, real_dur

# Cached per-line wavs live in _AUDIO_TMP_DIR and are keyed by line number
# only -- the filename carries no record of which backend produced it. Since
# tts_main returns early whenever the file already exists, switching TTS method
# and re-running would silently reuse the previous backend's audio. This marker
# records which method filled the cache; a mismatch clears it.
_TTS_CACHE_MARKER = f"{_AUDIO_TMP_DIR}/.tts_method"


def _invalidate_stale_tts_cache(current_method: str) -> None:
    """Drop cached per-line wavs (and derived segments) when the TTS method changed.

    Without this, re-running a video after switching backends appears to succeed
    while quietly serving the old backend's clips -- the cache key is the line
    number, not (line number, method).
    """
    marker = Path(_TTS_CACHE_MARKER)
    try:
        previous = marker.read_text(encoding="utf-8").strip()
    except Exception:
        previous = ""

    if previous and previous != current_method:
        tmp_dir = Path(_AUDIO_TMP_DIR)
        stale = list(tmp_dir.glob("*.wav")) if tmp_dir.is_dir() else []
        if stale:
            rprint(
                f"[yellow]TTS method changed ({previous} -> {current_method}); "
                f"discarding {len(stale)} cached clip(s) so the new backend is "
                f"actually used[/yellow]"
            )
            for f in stale:
                try:
                    f.unlink()
                except Exception:
                    pass
        # Segments are speed-adjusted copies of those clips, so they are stale too.
        segs = Path(_AUDIO_SEGS_DIR)
        if segs.is_dir():
            for f in segs.glob("*.wav"):
                try:
                    f.unlink()
                except Exception:
                    pass

    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(current_method, encoding="utf-8")
    except Exception:
        pass


def generate_tts_audio(tasks_df: pd.DataFrame, on_row_done=None) -> pd.DataFrame:
    """Generate TTS audio and calculate actual duration.

    When ``on_row_done`` is provided, it is invoked on the main thread right
    after each row's ``real_dur`` is recorded in ``tasks_df``. Callers use this
    to start ffmpeg speed adjustment on completed chunks while later rows are
    still waiting on cloud TTS APIs (true streaming overlap with zero races).
    """
    tasks_df['real_dur'] = 0.0
    rprint("[bold green]Starting TTS audio generation...[/bold green]")

    # Backend-specific housekeeping, run once before any line is generated.
    current_method = load_key("tts_method")
    _invalidate_stale_tts_cache(current_method)

    # Fish Audio creates a persistent voice model per distinct reference clip and
    # the account has a small slot allowance, so prune this project's own older
    # models before generating. Non-fatal and a no-op for every other backend.
    if current_method == "fish_audio_tts":
        try:
            from core.tts_backend.fish_audio_tts import prepare_for_run
            prepare_for_run()
        except Exception as e:  # noqa: BLE001 - housekeeping must not stop a run
            rprint(f"[yellow]Fish Audio pre-run housekeeping skipped: {e}[/yellow]")


    with Progress() as progress:
        task = progress.add_task("[cyan]Generating TTS audio...", total=len(tasks_df))

        # warm up for first 5 rows
        warmup_size = min(WARMUP_SIZE, len(tasks_df))
        for _, row in tasks_df.head(warmup_size).iterrows():
            try:
                number, real_dur = process_row(row, tasks_df)
                tasks_df.loc[tasks_df['number'] == number, 'real_dur'] = real_dur
                if on_row_done is not None:
                    on_row_done(number)
                progress.advance(task)
            except Exception as e:
                rprint(f"[red]Error: Error in warmup: {str(e)}[/red]")
                raise e

        # for gpt_sovits, do not use parallel to avoid mistakes
        max_workers = load_positive_int("tts_max_workers", fallback_key="max_workers", default=1) if load_key("tts_method") != "gpt_sovits" else 1
        # parallel processing for remaining tasks
        if len(tasks_df) > warmup_size:
            remaining_tasks = tasks_df.iloc[warmup_size:]
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(process_row, row, tasks_df)
                    for _, row in remaining_tasks.iterrows()
                ]

                for future in as_completed(futures):
                    try:
                        number, real_dur = future.result()
                        tasks_df.loc[tasks_df['number'] == number, 'real_dur'] = real_dur
                        if on_row_done is not None:
                            on_row_done(number)
                        progress.advance(task)
                    except Exception as e:
                        rprint(f"[red]Error: Error: {str(e)}[/red]")
                        raise e

    rprint("[bold green]TTS audio generation completed![/bold green]")
    return tasks_df

def process_chunk(chunk_df: pd.DataFrame, accept: float, min_speed: float) -> tuple[float, bool]:
    """Process audio chunk and calculate speed factor"""
    chunk_durs = chunk_df['real_dur'].sum()
    tol_durs = chunk_df['tol_dur'].sum()
    durations = tol_durs - chunk_df.iloc[-1]['tolerance']
    all_gaps = chunk_df['gap'].sum() - chunk_df.iloc[-1]['gap']

    keep_gaps = True
    speed_var_error = 0.1
    eff_durations = max(durations - speed_var_error, durations * 0.5, 0.05)
    eff_tol_durs = max(tol_durs - speed_var_error, tol_durs * 0.5, 0.05)

    if (chunk_durs + all_gaps) / accept < durations:
        speed_factor = max(min_speed, (chunk_durs + all_gaps) / eff_durations)
    elif chunk_durs / accept < durations:
        speed_factor = max(min_speed, chunk_durs / eff_durations)
        keep_gaps = False
    elif (chunk_durs + all_gaps) / accept < tol_durs:
        speed_factor = max(min_speed, (chunk_durs + all_gaps) / eff_tol_durs)
    else:
        speed_factor = max(min_speed, chunk_durs / eff_tol_durs)
        keep_gaps = False

    max_speed = float(load_key("speed_factor.max"))
    speed_factor = min(speed_factor, max_speed)
    return round(speed_factor, 3), keep_gaps

def fit_chunk_audio(tasks_df, start_index, end_index, durations, available_duration, speed_factor, keep_gaps):
    """Share a chunk's time deficit across its clips, longest first."""
    chunk = tasks_df.iloc[start_index:end_index + 1]
    segments = [
        (row_index, line_index, (row['number'], line_index))
        for row_index, row in chunk.iterrows()
        for line_index in range(len(parse_lines_value(row['lines'])))
    ]
    audio_duration = sum(durations[key] for _, _, key in segments)
    gap_duration = float(chunk.iloc[:-1]['gap'].clip(lower=0).sum()) / speed_factor if keep_gaps else 0.0
    if audio_duration + gap_duration <= available_duration:
        return keep_gaps

    # Reclaim optional pauses before asking any speech to become shorter.
    keep_gaps = False
    if audio_duration <= available_duration:
        return keep_gaps

    rprint(
        f"[yellow]Chunk {start_index} to {end_index} exceeds its window by "
        f"{audio_duration - available_duration:.3f}s; rebalancing audio durations[/yellow]"
    )
    min_duration = (MIN_SEGMENT_DURATION_MS + 1) / 1000
    segments.sort(key=lambda item: durations[item[2]], reverse=True)
    last_error = None
    for position, (row_index, line_index, key) in enumerate(segments):
        excess = audio_duration - available_duration
        if excess <= 0.001:
            break
        remaining_capacity = sum(
            max(0.0, durations[k] - min_duration)
            for _, _, k in segments[position:]
        )
        duration = durations[key]
        if remaining_capacity <= 0 or duration <= min_duration:
            continue
        reduction = excess * (duration - min_duration) / remaining_capacity
        target_duration = max(min_duration, duration - reduction)
        output_file = OUTPUT_FILE_TEMPLATE.format(f"{key[0]}_{key[1]}")
        try:
            fitted_duration = fit_or_shorten_line(
                tasks_df, row_index, line_index, output_file,
                target_duration, speed_factor, allow_overrun=False,
            )
        except AudioFitTooFastError as exc:
            # A short or unshrinkable line can leave room for another line to help.
            # A failed refit may still have regenerated its WAV, so measure it again.
            last_error = exc
            fitted_duration = get_audio_duration(output_file)
        durations[key] = fitted_duration
        audio_duration += fitted_duration - duration

    overrun = audio_duration - available_duration
    if overrun > SAFE_TIMELINE_OVERRUN_SECONDS + 0.001:
        raise RuntimeError(
            f"Cannot fit audio chunk {start_index} to {end_index}: "
            f"audio takes {audio_duration:.3f}s for a {available_duration:.3f}s window "
            f"after speed adjustment and text shortening; overrun {overrun:.3f}s "
            f"exceeds {SAFE_TIMELINE_OVERRUN_SECONDS:.3f}s."
        ) from last_error
    if overrun > 0.001:
        rprint(f"[yellow]Keeping {overrun:.3f}s overrun for the whole chunk[/yellow]")
    return keep_gaps


def _chunk_ranges(tasks_df: pd.DataFrame) -> list[tuple[int, int]]:
    """Return inclusive (start_idx, end_idx) chunk boundaries defined by cut_off == 1."""
    ranges: list[tuple[int, int]] = []
    if tasks_df.empty:
        return ranges
    chunk_start = 0
    last_idx = len(tasks_df) - 1
    for pos in range(len(tasks_df)):
        if tasks_df.iloc[pos]['cut_off'] == 1 or pos == last_idx:
            ranges.append((chunk_start, pos))
            chunk_start = pos + 1
    return ranges


def _adjust_one_ffmpeg(number, line_index: int, temp_file: str, output_file: str, speed_factor: float):
    adjust_audio_speed(temp_file, output_file, speed_factor)
    return (number, line_index), get_audio_duration(output_file)


def merge_chunks(
    tasks_df: pd.DataFrame,
    *,
    precomputed_plans: Optional[list] = None,
    precomputed_durations: Optional[dict] = None,
) -> pd.DataFrame:
    """Merge audio chunks and adjust timeline.

    Two-pass design (with optional streaming Pass 1 overlapped with TTS):
      Pass 0 (plan): walk tasks_df once, decide chunk boundaries / speed_factor
                     and collect every (temp -> output) ffmpeg job.
      Pass 1 (parallel I/O): run all ``adjust_audio_speed`` +
                     ``get_audio_duration`` calls through a ThreadPoolExecutor
                     and cache durations keyed by (number, line_index). Skipped
                     when Pass 1 already ran incrementally during TTS generation.
      Pass 2 (serial timeline): rebalance overlong chunks using measured clip
                     durations, then build every subtitle timestamp from the
                     final audio. A tolerated overrun reduces the next chunk's
                     available time instead of creating overlapping subtitles.
    """
    rprint("[bold blue]Starting audio chunks processing...[/bold blue]")
    accept = load_key("speed_factor.accept")
    min_speed = load_key("speed_factor.min")

    tasks_df['new_sub_times'] = None

    if precomputed_plans is not None and precomputed_durations is not None:
        chunk_plans = precomputed_plans
        durations = dict(precomputed_durations)
    else:
        # ── Pass 0: plan chunks and enumerate every ffmpeg job up front ─────────
        chunk_plans = []   # [{start_idx, end_idx, chunk_df, speed_factor, keep_gaps}, ...]
        jobs = []          # [(number, line_index, temp_file, output_file, speed_factor, text, speaker_id), ...]
        for chunk_start, index in _chunk_ranges(tasks_df):
            chunk_df = tasks_df.iloc[chunk_start:index + 1].reset_index(drop=True)
            speed_factor, keep_gaps = process_chunk(chunk_df, accept, min_speed)
            chunk_plans.append({
                'start_idx': chunk_start,
                'end_idx': index,
                'chunk_df': chunk_df,
                'speed_factor': speed_factor,
                'keep_gaps': keep_gaps,
            })
            for _, r in chunk_df.iterrows():
                number = r['number']
                lines = parse_lines_value(r['lines'])
                speaker_id = get_row_speaker_id(r)
                for line_index, line in enumerate(lines):
                    jobs.append((
                        number,
                        line_index,
                        TEMP_FILE_TEMPLATE.format(f"{number}_{line_index}"),
                        OUTPUT_FILE_TEMPLATE.format(f"{number}_{line_index}"),
                        speed_factor,
                        str(line),
                        speaker_id,
                    ))

        # ── Pass 1: parallel ffmpeg atempo + duration probe ──────────────────────
        max_workers = load_positive_int(
            "ffmpeg_max_workers", fallback_key="max_workers", default=4
        )
        durations = {}
        use_native_speed = native_speed_enabled()

        def _do_one(job):
            number, line_index, temp_file, output_file, sf, text, speaker_id = job
            handled = False
            if use_native_speed:
                try:
                    handled = render_line_at_native_speed(
                        text, temp_file, output_file, sf, number, tasks_df, speaker_id
                    )
                except Exception as e:  # noqa: BLE001 - never let this break the pipeline
                    rprint(
                        f"[yellow]Native-speed render failed for {number}_{line_index} "
                        f"({type(e).__name__}: {str(e)[:120]}); falling back to ffmpeg[/yellow]"
                    )
                    handled = False
            if not handled:
                adjust_audio_speed(temp_file, output_file, sf)
            ad_dur = get_audio_duration(output_file)
            return (number, line_index), ad_dur

        if jobs:
            how = "native TTS speed" if use_native_speed else "ffmpeg atempo"
            rprint(f"[blue]Adjusting {len(jobs)} audio segment(s) via {how} with {max_workers} parallel worker(s)...[/blue]")
            with Progress() as progress:
                task = progress.add_task("[cyan]Adjusting audio speed...", total=len(jobs))
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [executor.submit(_do_one, j) for j in jobs]
                    for future in as_completed(futures):
                        key, ad_dur = future.result()  # let exceptions surface
                        durations[key] = ad_dur
                        progress.advance(task)

    # ── Pass 2: fit whole chunks, then build the final timeline ─────────────
    previous_end_time = 0.0
    for plan in chunk_plans:
        chunk_start = plan['start_idx']
        index = plan['end_idx']
        chunk_df = plan['chunk_df']
        speed_factor = plan['speed_factor']
        keep_gaps = plan['keep_gaps']

        # Step1: Start processing new timeline
        chunk_start_time = max(parse_df_srt_time(chunk_df.iloc[0]['start_time']), previous_end_time)
        chunk_end_time = parse_df_srt_time(chunk_df.iloc[-1]['end_time']) + chunk_df.iloc[-1]['tolerance']  # 加上tolerance才是这一块的结束
        keep_gaps = fit_chunk_audio(
            tasks_df, chunk_start, index, durations,
            chunk_end_time - chunk_start_time, speed_factor, keep_gaps,
        )
        cur_time = chunk_start_time
        for i, row in chunk_df.iterrows():
            # If i is not 0, which is not the first row of the chunk, cur_time needs to be added with the gap of the previous row, remember to divide by speed_factor
            if i != 0 and keep_gaps:
                cur_time += max(0.0, chunk_df.iloc[i - 1]['gap']) / speed_factor
            new_sub_times = []
            number = row['number']
            lines = parse_lines_value(row['lines'])
            for line_index, _line in enumerate(lines):
                # Step2: Look up the duration produced by Pass 1 (ffmpeg already ran)
                ad_dur = durations[(number, line_index)]
                new_sub_times.append([cur_time, cur_time + ad_dur])
                cur_time += ad_dur
            # Step3: Find corresponding main DataFrame index and update new_sub_times
            main_df_idx = tasks_df[tasks_df['number'] == number].index[0]
            tasks_df.at[main_df_idx, 'new_sub_times'] = new_sub_times
            # Step4: Choose emoji based on speed_factor and accept comparison
            emoji = "FAST" if speed_factor <= accept else "Warning:"
            rprint(f"[cyan]{emoji} Processed chunk {chunk_start} to {index} with speed factor {speed_factor}[/cyan]")
        previous_end_time = cur_time

    rprint("[bold green]OK: Audio chunks processing completed![/bold green]")
    return tasks_df

def _generate_and_stream_adjust(tasks_df: pd.DataFrame) -> tuple[pd.DataFrame, Optional[list], Optional[dict]]:
    """Run TTS generation and stream completed chunks straight to ffmpeg atempo.

    When using a non-native-speed TTS backend, local ffmpeg workers stay idle
    during cloud TTS requests. Each chunk's speed_factor only depends on the
    rows inside that chunk, so as soon as a chunk's last row finishes TTS we
    dispatch its atempo jobs immediately in the background — eliminating almost
    all Pass 1 wall-clock wait with bit-identical chunk speed factors.
    """
    if native_speed_enabled() or tasks_df.empty:
        return generate_tts_audio(tasks_df), None, None

    ranges = _chunk_ranges(tasks_df)
    if not ranges:
        return generate_tts_audio(tasks_df), None, None

    accept = load_key("speed_factor.accept")
    min_speed = load_key("speed_factor.min")
    ffmpeg_workers = load_positive_int("ffmpeg_max_workers", fallback_key="max_workers", default=4)

    number_to_chunk: dict = {}
    remaining_in_chunk: list[int] = []
    for chunk_idx, (start_idx, end_idx) in enumerate(ranges):
        chunk_numbers = tasks_df.iloc[start_idx:end_idx + 1]['number'].tolist()
        remaining_in_chunk.append(len(chunk_numbers))
        for num in chunk_numbers:
            number_to_chunk[num] = chunk_idx

    chunk_plans: list[Optional[dict]] = [None] * len(ranges)
    adjust_futures = []
    durations: dict = {}

    executor = ThreadPoolExecutor(max_workers=ffmpeg_workers)
    try:
        def _on_row_done(number):
            chunk_idx = number_to_chunk.get(number)
            if chunk_idx is None:
                return
            remaining_in_chunk[chunk_idx] -= 1
            if remaining_in_chunk[chunk_idx] != 0:
                return
            start_idx, end_idx = ranges[chunk_idx]
            chunk_df = tasks_df.iloc[start_idx:end_idx + 1].reset_index(drop=True)
            speed_factor, keep_gaps = process_chunk(chunk_df, accept, min_speed)
            chunk_plans[chunk_idx] = {
                'start_idx': start_idx,
                'end_idx': end_idx,
                'chunk_df': chunk_df,
                'speed_factor': speed_factor,
                'keep_gaps': keep_gaps,
            }
            for _, r in chunk_df.iterrows():
                row_num = r['number']
                lines = parse_lines_value(r['lines'])
                for line_index in range(len(lines)):
                    adjust_futures.append(
                        executor.submit(
                            _adjust_one_ffmpeg,
                            row_num,
                            line_index,
                            TEMP_FILE_TEMPLATE.format(f"{row_num}_{line_index}"),
                            OUTPUT_FILE_TEMPLATE.format(f"{row_num}_{line_index}"),
                            speed_factor,
                        )
                    )

        tasks_df = generate_tts_audio(tasks_df, on_row_done=_on_row_done)

        if adjust_futures:
            rprint(f"[blue]Finalizing {len(adjust_futures)} streamed ffmpeg adjustment(s)...[/blue]")
            for future in as_completed(adjust_futures):
                key, ad_dur = future.result()
                durations[key] = ad_dur
    except Exception:
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    if any(plan is None for plan in chunk_plans):
        return tasks_df, None, None
    return tasks_df, chunk_plans, durations


def gen_audio() -> None:
    """Main function: Generate audio and process timeline"""
    with _unvoiced_lock:
        _UNVOICED_LINES.clear()
    rprint("[bold magenta]Starting audio generation process...[/bold magenta]")

    # Step1: Create necessary directories
    os.makedirs(_AUDIO_TMP_DIR, exist_ok=True)
    os.makedirs(_AUDIO_SEGS_DIR, exist_ok=True)

    # Step2: Load task file
    tasks_df = pd.read_excel(_8_1_AUDIO_TASK)
    rprint("[green]Loaded task file successfully[/green]")

    # Step3 & Pass 1: Generate TTS audio while streaming completed chunks to ffmpeg
    tasks_df, precomputed_plans, precomputed_durations = _generate_and_stream_adjust(tasks_df)

    # Step4: Merge audio chunks (Pass 2 timeline fit; skips Pass 1 when streamed)
    tasks_df = merge_chunks(
        tasks_df,
        precomputed_plans=precomputed_plans,
        precomputed_durations=precomputed_durations,
    )
    
    # Surface any line that never got audible speech before the run reports success.
    print_unvoiced_summary()

    # Step4b: Normalize numpy scalars to builtin Python types before writing xlsx.
    # numpy 2.x repr of np.float64(x) is "np.float64(x)" (not plain "x"), which
    # breaks eval(cell) in _11_merge_audio.py if numpy is not imported there.
    # Cleaning at the source keeps xlsx cells portable (e.g. "[[0.24, 1.41]]").
    def _to_builtin(v):
        if isinstance(v, list):
            return [_to_builtin(x) for x in v]
        if isinstance(v, tuple):
            return tuple(_to_builtin(x) for x in v)
        if isinstance(v, np.generic):
            return v.item()
        return v
    for _col in tasks_df.columns:
        if tasks_df[_col].dtype == object:
            tasks_df[_col] = tasks_df[_col].apply(_to_builtin)
    
    # Step5: Save results
    tasks_df.to_excel(_8_1_AUDIO_TASK, index=False)
    rprint("[bold green]Audio generation completed successfully![/bold green]")

if __name__ == "__main__":
    gen_audio()
