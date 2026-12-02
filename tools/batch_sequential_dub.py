#!/usr/bin/env python3
r"""D - run, watch, repeat.

Processes a flat folder of videos one after another in NATURAL FILENAME order
(1.1, 1.2, ... 10.6) so a finished episode can be watched while the next one
renders.

What it deliberately does NOT do: reimplement the pipeline. Every video is
executed by tools/run_full_audio.py, i.e. the exact same chain the Web UI runs:

    prep-audio -> ASR (Soniox, diarized) -> NLP sentence split -> summarise +
    terminology -> 3-step translate/reflect/adapt -> subtitle cut & align ->
    audio tasks & chunks -> per-speaker reference clips -> TTS (Fish Audio) ->
    merge -> loudness normalisation

It stops before core/_12_dub_to_vid.py, so nothing is burned into the video and
the source file is never touched (it is copied into output/ for the run).

What it adds on top:
  * only the two deliverables survive, exported beside the source video:
        <name>.zh-CN.mp3    dubbed audio (loudness-normalised)
        <name>.zh-CN.srt    translated subtitles on the dubbing timeline
  * every intermediate artefact is deleted after each video
  * a video whose deliverables already exist is skipped, so an interrupted run
    resumes exactly where it stopped
  * a failure is quarantined under .failed/<name>/ and the run continues

Usage:
    python tools/batch_sequential_dub.py --root "D:\path\to\folder" [--dry-run]
    python tools/batch_sequential_dub.py --root ... --limit 1
    python tools/batch_sequential_dub.py --root ... --only 3.2
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

OUTPUT = PROJECT_ROOT / "output"
PREFETCH_DIR = PROJECT_ROOT / ".prefetch_next"
RUNNER = PROJECT_ROOT / "tools" / "run_full_audio.py"
FAILED_DIR = PROJECT_ROOT / ".failed"
LOGS = PROJECT_ROOT / "logs"
VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".m4v")

# Provider wording for an exhausted balance, matched case-insensitively.
# Avoid matching bare "402" which can appear in timestamps, line numbers, or byte counts.
QUOTA_MARKERS = (
    "insufficient_user_quota", "insufficient_quota", "quota exceeded",
    "余额不足", "额度不足", "用户额度",
    "http 402", "error 402", "status 402", "402 payment",
)


def log(message: str) -> None:
    stamp = dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


# Separators that carry no meaning for ordering. Filenames in the same course
# use them interchangeably ("AlgoHub - 2.1" vs "AlgoHub _ 2.2"), and letting
# them take part in the comparison makes "-" sort before "_", which pushes 2.1
# behind 2.2. Normalising them to a single space removes that false difference.
_SEPARATOR_RE = re.compile(r"[\s_\-.,@&+]+")


def natural_key(path: Path):
    """Sort 1.2 before 1.10, and both before 2.1.

    Uses the stem for files so the extension cannot skew the comparison, and
    relies on list comparison to place an unnumbered name before its numbered
    siblings: "The Oracle" < "The Oracle (2)" < "The Oracle (7)".
    """
    text = path.stem if path.suffix else path.name
    text = _SEPARATOR_RE.sub(" ", text.lower())
    parts = re.split(r"(\d+)", text)
    return [int(p) if p.isdigit() else p for p in parts]


# A lesson/chapter number that ends the name, optionally in brackets or after a
# dash: "AlgoHub - 1.7", "Algo Trading Course _ AlgoHub - 2.4". This is what
# actually orders a course; the words in front of it are just the course name.
_TRAILING_LESSON_RE = re.compile(r"(\d+)\s*[.\-]\s*(\d+)\s*$")


def lesson_key(path: Path):
    """Order by the trailing "chapter.lesson" number, falling back to the name.

    Courses in one folder are often named inconsistently ("AlgoHub - 1.7" next
    to "Algo Trading Course - AlgoHub - 2.4"), and plain natural sorting then
    puts the whole numeric block in front of the other. Extracting the trailing
    pair first restores chapter 1 before chapter 2 regardless of the prefix.
    Files with no such number (documentaries, single lessons) sort after the
    numbered ones, keeping their own natural order.
    """
    text = path.stem if path.suffix else path.name
    match = _TRAILING_LESSON_RE.search(text.strip())
    if match:
        return (0, int(match.group(1)), int(match.group(2)), natural_key(path))
    return (1, 0, 0, natural_key(path))


def _name_key(name: str):
    """Natural key for a bare folder/file name (never treats dots as suffixes)."""
    text = _SEPARATOR_RE.sub(" ", name.lower())
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"(\d+)", text))


def tree_key(root: Path, video: Path):
    """Order by the FULL sub-folder chain, then by filename inside it.

    Every path component is compared in turn, so "1.INTRO/2.Strong..." sorts
    inside chapter 1 instead of being compared against a top-level "2.THEORY".
    Comparing only the last directory name — the previous behaviour — mixed the
    two chapters together. Without --recursive every file sits in one folder
    and this collapses to sorting on the filename.
    """
    try:
        relative_parent = video.parent.relative_to(root)
    except ValueError:
        relative_parent = Path(".")
    folders = tuple(_name_key(part) for part in relative_parent.parts if part not in (".", ""))
    return (folders, natural_key(video))


def is_playable(video: Path) -> bool:
    """True for a real video file, not an AppleDouble stub.

    macOS copy tools leave 4 KB "._name.mp4" stubs next to every real file.
    They pass the extension filter but are not media, so ffmpeg rejects them
    and the batch wastes a slot on a guaranteed failure. Any hidden file is
    skipped for the same reason.
    """
    if video.name.startswith("."):
        return False
    if not video.is_file():
        return False
    return video.suffix.lower() in VIDEO_EXTS


def safe_stem(video: Path) -> str:
    raw = video.stem
    stem = re.sub(r"[^0-9A-Za-z]+", "_", raw).strip("_")
    # Preserve uniqueness for non-ASCII (e.g. Chinese) titles so failed runs
    # do not collide and overwrite each other under .failed/.
    if not stem or stem != re.sub(r"[\s_\-]+", "_", raw).strip("_"):
        digest = hashlib.md5(str(video).encode("utf-8")).hexdigest()[:6]
        return f"{stem}_{digest}" if stem else f"video_{digest}"
    return stem


def duration(path: Path) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        import json
        return float(json.loads(out.stdout)["format"]["duration"])
    except Exception:
        return 0.0


def deliverable_paths(video: Path) -> tuple[Path, Path]:
    """The two files this runner promises, resolved beside the source video."""
    from core.utils.output_names import output_filename

    audio = video.parent / output_filename(Path("output/dub_loudnorm.mp3"), video)
    dub_sub = video.parent / output_filename(Path("output/dub.srt"), video)
    return audio, dub_sub


def clear_dir(path: Path) -> None:
    """Delete the contents of a directory, keeping the directory itself."""
    if not path.is_dir():
        return
    for child in list(path.iterdir()):
        try:
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink()
        except Exception as exc:  # noqa: BLE001
            log(f"    could not remove {child.name}: {exc}")


def export_deliverables(video: Path) -> list[Path]:
    """Copy the finished audio + subtitles out, using the project's own exporter.

    dub_loudnorm.mp3 -> <name>.zh-CN.mp3    (dubbed, loudness-normalised)
    dub.srt          -> <name>.zh-CN.srt    (translated script, on the dub timeline)

    trans.srt (the same translation on the original timeline) is deliberately
    NOT exported: it duplicates the content of dub.srt and only differs in
    timing, which is not wanted here.
    """
    from core.utils.output_names import export_output_file, output_filename

    written: list[Path] = []
    for name in ("dub_loudnorm.mp3", "dub.srt"):
        source = OUTPUT / name
        if not source.is_file():
            continue
        destination = video.parent / output_filename(Path("output") / name, video)
        if source.resolve() == destination.resolve():
            written.append(destination)
            continue
        exported = export_output_file(source, video_file=video, destination_dir=video.parent)
        if exported is not None:
            written.append(exported)
    return written


def has_quota_error(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in QUOTA_MARKERS)


def prefetch_next_video(video: Path) -> bool:
    """Copy the next episode and extract its raw.mp3 into an isolated folder.

    Runs in the background while the current episode waits on cloud ASR/LLM/TTS
    APIs. Touches neither ``output/`` nor ``config.yaml``, so there is zero
    shared-state contention with the active run.
    """
    try:
        PREFETCH_DIR.mkdir(exist_ok=True)
        clear_dir(PREFETCH_DIR)
        staged_video = PREFETCH_DIR / video.name
        shutil.copy2(video, staged_video)
        raw_audio = PREFETCH_DIR / "audio" / "raw.mp3"
        from core.asr_backend.audio_preprocess import convert_video_to_audio

        convert_video_to_audio(str(staged_video), output_path=str(raw_audio))
        return staged_video.is_file() and raw_audio.is_file() and raw_audio.stat().st_size > 0
    except Exception as exc:  # noqa: BLE001 - prefetch is purely opportunistic
        log(f"    [prefetch] skipped for {video.name}: {exc}")
        clear_dir(PREFETCH_DIR)
        return False


def _stage_into_output(video: Path, prefetched: bool) -> None:
    OUTPUT.mkdir(exist_ok=True)
    clear_dir(OUTPUT)
    if prefetched and (PREFETCH_DIR / video.name).is_file() and (PREFETCH_DIR / "audio" / "raw.mp3").is_file():
        for child in list(PREFETCH_DIR.iterdir()):
            shutil.move(str(child), str(OUTPUT / child.name))
        log("    [prefetch] hit: reused pre-extracted audio and staged video")
        return
    shutil.copy2(video, OUTPUT / video.name)


def run_one_already_staged(video: Path, log_file: Path) -> tuple[bool, float, str]:
    """Run tools/run_full_audio.py assuming ``output/`` already holds ``video``."""
    started = time.time()

    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    tail: list[str] = []
    with open(log_file, "a", encoding="utf-8") as handle:
        handle.write(
            "\n" + "=" * 78 + "\n"
            + f"{dt.datetime.now().isoformat(timespec='seconds')}  {video.name}\n"
            + "=" * 78 + "\n"
        )
        handle.flush()
        proc = subprocess.Popen(
            [sys.executable, "-u", str(RUNNER)],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            handle.write(line)
            handle.flush()
            stripped = line.rstrip()
            if stripped.startswith(">>>") or stripped.startswith("<<<"):
                log(f"    {stripped[3:].strip()}")
            tail.append(stripped)
            if len(tail) > 40:
                tail.pop(0)
        code = proc.wait()

    elapsed = time.time() - started
    ok = code == 0 and (OUTPUT / "dub_loudnorm.mp3").is_file() and (OUTPUT / "dub.srt").is_file()
    return ok, elapsed, "\n".join(tail[-15:])


def run_one(video: Path, log_file: Path, *, prefetched: bool = False) -> tuple[bool, float, str]:
    """Stage ``video`` into ``output/`` and run the full pipeline."""
    _stage_into_output(video, prefetched=prefetched)
    return run_one_already_staged(video, log_file)


def quarantine(video: Path) -> None:
    """Move a failed run's output aside so the next video starts clean."""
    # Remove the copied source video first; the original is untouched in --root,
    # so keeping a multi-hundred-MB copy inside .failed/ only wastes disk space.
    copied_video = OUTPUT / video.name
    if copied_video.is_file():
        try:
            copied_video.unlink()
        except OSError:
            pass
    destination = FAILED_DIR / safe_stem(video)
    try:
        if destination.exists():
            shutil.rmtree(destination, ignore_errors=True)
        FAILED_DIR.mkdir(exist_ok=True)
        shutil.move(str(OUTPUT), str(destination))
        log(f"    failed artefacts kept in {destination.relative_to(PROJECT_ROOT)}/")
    except Exception as exc:  # noqa: BLE001
        log(f"    could not quarantine output/: {exc}")
    OUTPUT.mkdir(exist_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder holding the videos")
    ap.add_argument("--only", default=None, help="substring filter on the filename")
    ap.add_argument("--limit", type=int, default=0, help="stop after N videos (0 = all)")
    ap.add_argument("--start", type=int, default=1, help="1-based position in the sorted list")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run even if deliverables exist")
    ap.add_argument("--recursive", action="store_true",
                    help="also process videos in sub-folders, ordered folder by folder")
    ap.add_argument("--folder-order", default=None,
                    help="comma-separated sub-folder names to run first, in that order; "
                         "any folder not listed follows in natural order")
    ap.add_argument("--no-prefetch", action="store_true",
                    help="disable background staging + audio extraction of the next video")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        log(f"ERROR: not a folder: {root}")
        return 1

    if args.recursive:
        videos = [f for f in root.rglob("*") if is_playable(f)]
        rank = []
        if args.folder_order:
            rank = [name.strip().lower() for name in args.folder_order.split(",") if name.strip()]

        def folder_rank(video: Path) -> int:
            """Folders named on the command line come first, in the given order."""
            try:
                top = video.relative_to(root).parts[0].lower()
            except ValueError:
                return len(rank)
            return rank.index(top) if top in rank else len(rank)

        videos.sort(key=lambda v: (folder_rank(v), tree_key(root, v)))
    else:
        videos = [f for f in root.iterdir() if is_playable(f)]
        videos.sort(key=lesson_key)
    if args.only:
        videos = [v for v in videos if args.only.lower() in v.name.lower()]
    videos = videos[max(0, args.start - 1):]
    if args.limit:
        videos = videos[: args.limit]

    LOGS.mkdir(exist_ok=True)
    log_file = LOGS / f"batch_seq_{dt.datetime.now():%Y%m%d_%H%M%S}.log"

    todo = []
    for video in videos:
        audio, dub_sub = deliverable_paths(video)
        if not args.force and audio.is_file() and dub_sub.is_file():
            log(f"SKIP (already dubbed): {video.name}")
            continue
        todo.append((video, duration(video)))

    total = sum(d for _v, d in todo)
    log(f"{len(todo)} video(s) queued | {total / 3600:.2f} h of footage")
    log(f"Run log: {log_file}")
    if not todo:
        return 0

    done: list[tuple[str, float, float]] = []
    failed: list[str] = []
    stopped = ""
    prefetch_enabled = not args.no_prefetch and not args.dry_run and len(todo) > 1
    prefetch_pool = ThreadPoolExecutor(max_workers=1) if prefetch_enabled else None
    pending_prefetch: tuple[Path, object] | None = None

    try:
        for index, (video, seconds) in enumerate(todo, 1):
            log("=" * 72)
            shown = video.relative_to(root) if video.parent != root else video.name
            log(f"[{index}/{len(todo)}] {shown}  ({seconds / 60:.1f} min)")
            log("=" * 72)
            if args.dry_run:
                log("  [dry] would run the full pipeline and export audio + subtitles")
                continue

            prefetched_ready = False
            if pending_prefetch is not None:
                pf_video, pf_future = pending_prefetch
                pending_prefetch = None
                try:
                    ok_pf = bool(pf_future.result())
                    prefetched_ready = ok_pf and pf_video == video
                except Exception:
                    prefetched_ready = False

            # Stage the current video FIRST, then start background prefetch of the next
            # episode so PREFETCH_DIR is empty before the next prefetch writes into it.
            _stage_into_output(video, prefetched=prefetched_ready)
            if prefetch_pool is not None and index < len(todo):
                next_video = todo[index][0]
                pending_prefetch = (next_video, prefetch_pool.submit(prefetch_next_video, next_video))

            ok, elapsed, tail_text = run_one_already_staged(video, log_file)
            if not ok:
                log(f"  FAILED after {elapsed / 60:.1f} min")
                if has_quota_error(tail_text):
                    log("  translation/TTS quota exhausted -- stopping the whole batch.")
                    quarantine(video)
                    failed.append(f"{video.name} (quota)")
                    stopped = "quota"
                    break
                for line in tail_text.splitlines()[-12:]:
                    log(f"    {line}")
                quarantine(video)
                failed.append(video.name)
                continue

            written = export_deliverables(video)
            log("  exported: " + ", ".join(p.name for p in written))
            clear_dir(OUTPUT)
            done.append((video.name, elapsed, seconds))
            log(f"  OK in {elapsed / 60:.1f} min")
    finally:
        if prefetch_pool is not None:
            if pending_prefetch is not None:
                pending_prefetch[1].cancel()
            prefetch_pool.shutdown(wait=True)
        if PREFETCH_DIR.is_dir():
            shutil.rmtree(PREFETCH_DIR, ignore_errors=True)

    log("")
    log("=" * 72)
    log("SUMMARY")
    log("=" * 72)
    for name, elapsed, seconds in done:
        log(f"  OK    {elapsed / 60:6.1f} min render  {seconds / 60:7.1f} min video  {name}")
    for name in failed:
        log(f"  FAIL  {'':>6}         {name}")
    log(f"\ncompleted {len(done)}, failed {len(failed)}, remaining "
        f"{max(0, len(todo) - len(done) - len(failed))}")
    if stopped:
        log(f"STOPPED: {stopped}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
