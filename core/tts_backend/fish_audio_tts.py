"""Official Fish Audio (fish.audio) Text-to-Speech backend.

Docs: https://docs.fish.audio/api-reference/endpoint/tts

Why this exists alongside `fish_tts.py` and `sf_fishtts.py`
-----------------------------------------------------------
Those two are *resellers*, not Fish Audio itself:

* `fish_tts.py`     -> 302.ai relay, limited to a hardcoded `character_id_dict`
* `sf_fishtts.py`   -> SiliconFlow, pinned to the older `fish-speech-1.4` model

This module talks to the official `api.fish.audio` endpoint and therefore gets
the S3-Pro / S2.1-Pro family, proper voice cloning, and far more voices.

Three modes (mirrors the naming `sf_fish_tts` already uses, so both UIs can
reuse the existing Preset / Refer_stable / Refer_dynamic labels):

* `preset`  - `reference_id` points at a voice in the Fish library. No cloning.
* `custom`  - **ID cloning**: the reference clip is uploaded once as a persistent
  voice model, and later calls send only the returned `_id`. This is the
  bandwidth-friendly path: an inline clone would resend the whole reference clip
  for every single line of dialogue.
* `dynamic` - **instant (zero-shot) cloning**: the reference clip is inlined on
  every request. Simpler, but it re-uploads the clip per line, which saturates
  a slow uplink on long videos. Kept because it needs no server-side setup.

The `custom` flow deliberately reuses the caching / concurrency / reuse design
of `soniox_tts.py`, which already solved the same three problems for the same
pipeline. See `ensure_cloned_voice` below.
"""
from __future__ import annotations

import hashlib
import io
import threading
import time
from pathlib import Path

import requests
from pydub import AudioSegment

from core.utils import load_key, except_handler, load_timeout, rprint, get_http_session
from core.utils.models import _AUDIO_REFERS_DIR

_API_URL = "https://api.fish.audio/v1/tts"
_MODEL_API_URL = "https://api.fish.audio/model"

# `s3-pro-free` is the free tier of S3 Pro: identical model at $0 under
# fair-use limits (without enterprise TTFA/DPA/ZDR guarantees or `latency: low`).
# It replaced `s2.1-pro-free` (which Fish now routes to `s3-pro-free`) and
# supports multi-speaker tagging and zero-shot cloning. Switch to `s3-pro` once
# the account carries paid API credit.
_DEFAULT_MODEL = "s3-pro-free"

# Models accepted by the API. `s1` is deprecated (retiring Dec 31, 2026) and
# intentionally excluded from the default path: it is paid-only and does not
# support S2/S3 multi-speaker tagging.
KNOWN_MODELS = ["s3-pro-free", "s3-pro", "s2.1-pro-free", "s2.1-pro", "s2-pro", "s1"]

# The API records which model a voice model was trained for. A voice built on a
# different model family may not resolve, so the cache key includes the model.
_CLONE_READY_TIMEOUT = 180
_CLONE_POLL_INTERVAL = 3.0

# Fish recommends 10-30s of clean speech for a good clone. Longer references do
# not help and cost upload time, so cap what we send.
REF_MAX_SECONDS = 30.0
PHRASE_GAP_MS = 200

# Dynamic (instant) cloning re-uploads the reference clip on EVERY line, so its
# size multiplies by the line count: a 30s 16kHz mono wav is ~830 KB, which is
# ~800 MB for a 1000-line video. Fish accepts mp3 references and decodes them
# server-side, so sending 64 kbps mono cuts that by ~4x with no audible loss
# on speech. Set to None to send the original wav bytes.
REF_ENCODE_FORMAT = "mp3"
REF_ENCODE_BITRATE = "64k"

# Every voice model this backend creates carries this prefix. Reuse and any
# future cleanup only ever touch these, so voices a user made by hand in the
# Fish Audio studio are never touched by us.
VOICE_NAME_PREFIX = "vl_"

# Cloned voice models are created once and reused across the whole run. The
# content hash of the prepared clip is the name, so re-running the same video —
# or two speakers sharing a reference — reuses the existing model instead of
# creating a duplicate. The lock stops the concurrent TTS workers (see
# `tts_max_workers`) from racing to create the same model.
_clone_cache: dict = {}
_clone_lock = threading.Lock()

# Dynamic mode logs the inline reference size once per distinct clip.
_reference_logged: set = set()
_reference_log_lock = threading.Lock()

# Decoding + re-encoding a reference costs ~55 ms. Dynamic mode needs the
# encoded clip for EVERY line, so without this a 1554-line video spends ~85 s
# producing byte-identical results. Keyed by (path, mtime_ns, size) so editing
# a clip invalidates its entry automatically.
_reference_cache: dict = {}
_reference_cache_lock = threading.Lock()

# Values shipped in config.example.yaml; treat as "not configured".
_PLACEHOLDER_KEYS = {"", "YOUR_API_KEY", "YOUR_FISH_API_KEY", "sk-fish-xxxx"}


def _load_opt(key, default=None):
    """load_key raises KeyError on missing keys; config blocks may be partial."""
    try:
        value = load_key(key)
    except KeyError:
        return default
    return default if value is None else value


def _load_api_key() -> str:
    value = str(_load_opt("fish_audio_tts.api_key", "")).strip()
    if not value or value in _PLACEHOLDER_KEYS:
        raise ValueError(
            "Fish Audio TTS: no API key. Set fish_audio_tts.api_key in config.yaml "
            "(create one at https://fish.audio/app/api-keys)."
        )
    return value


def _load_model() -> str:
    model = str(_load_opt("fish_audio_tts.model", _DEFAULT_MODEL) or "").strip()
    return model or _DEFAULT_MODEL


def _headers(api_key: str, model: str, msgpack: bool = False) -> dict:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/msgpack" if msgpack else "application/json",
        "model": model,
    }


# --------------------------------------------------------------------------- #
# Reference clip preparation
# --------------------------------------------------------------------------- #

def _select_best_phrases(seg: AudioSegment, limit_ms: int) -> AudioSegment:
    """Fill the reference budget with the longest phrases, never splitting one.

    Mirrors `soniox_tts._select_best_phrases`. A naive `seg[:limit]` cut either
    slices a word in half at the boundary, or keeps whichever fragments happen
    to come first instead of the most usable speech. Since the model copies
    everything it hears, both hurt clone quality.
    """
    from pydub import silence as _silence

    try:
        spans = _silence.detect_nonsilent(
            seg, min_silence_len=PHRASE_GAP_MS - 50, silence_thresh=seg.dBFS - 20
        )
    except Exception:
        spans = []
    if len(spans) < 2:
        return seg[:limit_ms]

    picked: list[tuple[int, int]] = []
    used = 0
    for start, end in sorted(spans, key=lambda s: s[1] - s[0], reverse=True):
        cost = (end - start) + (PHRASE_GAP_MS if picked else 0)
        if used + cost > limit_ms:
            continue
        picked.append((start, end))
        used += cost
    if not picked:
        return seg[:limit_ms]

    picked.sort()  # keep chronological order so the voice sounds natural
    out = AudioSegment.silent(duration=0)
    for index, (start, end) in enumerate(picked):
        if index:
            out += AudioSegment.silent(duration=PHRASE_GAP_MS)
        out += seg[start:end]
    return out


def _prepare_reference(ref_wav: Path) -> tuple[bytes, str]:
    """Cached wrapper around `_encode_reference`.

    Dynamic mode asks for the same reference on every line, so encoding is
    memoised per file. See `_encode_reference` for what is produced.
    """
    try:
        stat = ref_wav.stat()
        key = (str(ref_wav.resolve()), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return _encode_reference(ref_wav)

    with _reference_cache_lock:
        cached = _reference_cache.get(key)
    if cached is not None:
        return cached

    result = _encode_reference(ref_wav)
    with _reference_cache_lock:
        _reference_cache[key] = result
    return result


def _encode_reference(ref_wav: Path) -> tuple[bytes, str]:
    """Trim a reference clip; return (encoded bytes, content digest).

    The digest is taken over canonical PCM, NOT over the bytes actually sent, so
    changing REF_ENCODE_FORMAT never renames a voice: a clip cloned yesterday as
    wav and today as mp3 keeps the same title and is still reused.

    Dynamic cloning re-sends the encoded clip on every line, so it is mp3 by
    default (see REF_ENCODE_FORMAT). Fish decodes the reference server-side, so
    that only changes how many bytes travel -- not the voice.
    """
    seg = AudioSegment.from_file(ref_wav)
    limit_ms = int(REF_MAX_SECONDS * 1000)
    if len(seg) > limit_ms:
        picked = _select_best_phrases(seg, limit_ms)
        rprint(
            f"[yellow]Reference clip is {len(seg) / 1000:.1f}s; keeping "
            f"{len(picked) / 1000:.1f}s of the longest phrases for Fish Audio "
            f"cloning (cap {REF_MAX_SECONDS:.0f}s)[/yellow]"
        )
        seg = picked

    canonical = seg.set_channels(1).set_frame_rate(16000).set_sample_width(2)
    canonical_buf = io.BytesIO()
    canonical.export(canonical_buf, format="wav")
    digest = hashlib.sha256(canonical_buf.getvalue()).hexdigest()[:16]

    buf = io.BytesIO()
    if REF_ENCODE_FORMAT == "mp3":
        canonical.export(buf, format="mp3", bitrate=REF_ENCODE_BITRATE)
    else:
        canonical.export(buf, format="wav")
    return buf.getvalue(), digest


def _prepare_reference_clip(ref_wav: Path) -> bytes:
    """Encoded bytes of the reference clip (see `_prepare_reference`)."""
    return _prepare_reference(ref_wav)[0]


def _dynamic_reference(voice_cfg, number=None) -> Path:
    """Pick the clone prompt for one line in dynamic mode.

    Preference order:

    1. A per-speaker reference from the router (multi-speaker mode).
    2. THIS line's own source audio, refers/{number}.wav. Cloning a sentence
       from the same sentence's original voice follows every speaker
       automatically -- no diarization needed, because the prompt already is
       the voice that spoke it.
    3. The whole-video long reference, for a line whose clip is missing.

    The per-line clip is what the original project did, and it is only usable
    again now that current models hold timbre steady from a short prompt.
    """
    if voice_cfg and voice_cfg.get("is_clone") and voice_cfg.get("ref_wav"):
        return Path(voice_cfg["ref_wav"])

    if number is not None:
        per_line = Path(_AUDIO_REFERS_DIR) / f"{number}.wav"
        if per_line.exists() and per_line.stat().st_size > 0:
            return per_line

    from core.utils._long_ref_extractor import ensure_long_ref

    return Path(ensure_long_ref())


def _log_dynamic_reference(ref_wav: Path, clip: bytes) -> None:
    """Announce the inline reference once per clip, not once per line.

    Dynamic mode re-sends the reference on every request, so its size sets the
    upload cost. State that cost in terms the user can check against their own
    uplink instead of leaving them to guess: one line needs clip/latency of
    bandwidth, and that scales linearly with tts_max_workers.
    """
    with _reference_log_lock:
        if ref_wav in _reference_logged:
            return
        _reference_logged.add(ref_wav)

    kb = len(clip) / 1024
    try:
        workers = int(load_key("tts_max_workers"))
    except Exception:
        workers = 1
    # ~2.4 s per call is what this backend measures on s2.1-pro-free.
    per_worker_mbps = (kb / 2.4) * 8 / 1024
    peak_mbps = per_worker_mbps * max(1, workers)
    rprint(
        f"[yellow]Fish Audio dynamic mode: inlining {kb:.0f} KB "
        f"({REF_ENCODE_FORMAT} {REF_ENCODE_BITRATE}) reference per line for "
        f"{ref_wav.name} -- about {per_worker_mbps:.2f} Mbps upstream per worker, "
        f"~{peak_mbps:.1f} Mbps at tts_max_workers={workers}[/yellow]"
    )


def write_reference_transcripts() -> int:
    """Write refers/{number}.txt for every per-line clip, from the task table.

    Dynamic cloning conditions on (audio, text). Without a matching transcript
    the model cannot tell what the prompt says and drifts to its default voice,
    which is how a female line came back male. The subtitle text for each line
    is already in the audio task workbook, so pair them up here.

    Returns the number of transcripts written (0 if there is nothing to do).
    """
    from core.utils.models import _8_1_AUDIO_TASK

    task_file = Path(_8_1_AUDIO_TASK)
    refers_dir = Path(_AUDIO_REFERS_DIR)
    if not task_file.exists() or not refers_dir.is_dir():
        return 0

    try:
        import pandas as pd

        tasks = pd.read_excel(task_file)
    except Exception as exc:  # noqa: BLE001 - transcripts are an optimisation
        rprint(f"[yellow]Fish Audio: could not read the task table for "
               f"reference transcripts: {exc}[/yellow]")
        return 0

    written = 0
    for _, row in tasks.iterrows():
        try:
            number = int(row["number"])
        except Exception:
            continue
        # The clip in refers/{number}.wav is sliced from the SOURCE audio, so it
        # says what the speaker originally said. The "text" column holds the
        # TRANSLATION, which is a different language entirely -- pairing the two
        # tells Fish the audio says something it does not, and the clone drifts
        # (measured: a Chinese transcript on an English clip returned a male
        # voice for a female speaker). "origin" is the transcript of that audio.
        text = str(row.get("origin") or "").strip()
        if not text:
            continue
        clip = refers_dir / f"{number}.wav"
        if not clip.exists():
            continue
        sidecar = refers_dir / f"{number}.txt"
        if sidecar.exists():
            existing = ""
            try:
                existing = sidecar.read_text(encoding="utf-8").strip()
            except Exception:
                pass
            # Rewrite a sidecar written by an older run that used the translation.
            translated = str(row.get("text") or "").strip()
            if existing and existing != translated:
                continue
            if existing and existing == translated:
                try:
                    sidecar.write_text(text, encoding="utf-8")
                    written += 1
                except Exception:
                    pass
            continue
        try:
            sidecar.write_text(text, encoding="utf-8")
            written += 1
        except Exception:
            continue

    if written:
        rprint(f"[cyan]Fish Audio: wrote {written} reference transcript(s) "
               f"so clones are conditioned on matching text[/cyan]")
    return written


def _reference_text_for(ref_path: Path) -> str:
    """Transcript of the reference clip, used to condition the clone.

    This must match the audio. Fish conditions the clone on the pair, so handing
    a Chinese clip an unrelated English sentence makes it misread the speaker:
    measured on a 217 Hz female reference, the same request produced a 107 Hz
    male voice with the mismatched transcript. Per-line clips therefore get the
    real transcript written next to them by `write_reference_transcripts`.
    """
    sidecar = ref_path.parent / f"{ref_path.stem}.txt"
    if sidecar.exists():
        try:
            text = sidecar.read_text(encoding="utf-8").strip()
            if text:
                return text
        except Exception:
            pass
    # Deliberately empty rather than a placeholder sentence: with no transcript
    # Fish falls back to inferring the prompt, which is far safer than telling
    # it the audio says something it does not.
    return ""


# --------------------------------------------------------------------------- #
# Persistent voice models (ID cloning)
# --------------------------------------------------------------------------- #

# Cached account listing. Every generated line consults the voice list, so
# paginating it per call would add HTTP round-trips per line. Invalidated
# whenever this module creates or deletes a model.
_voice_list_cache: tuple[float, list] | None = None
_VOICE_LIST_TTL = 300.0


def _invalidate_voice_list_cache() -> None:
    global _voice_list_cache
    _voice_list_cache = None


def list_voice_models(api_key=None) -> list:
    """Every voice model owned by this account, following pagination.

    The API caps `page_size` at 100 and reports `has_more`/`total`. A single
    request used to be enough by accident; once an account owns more than 100
    models (this one does), the models past the first page became invisible, so
    a lookup could miss an existing voice and re-create it under a new title.

    The result is cached briefly: this is called once per generated line, and
    paginating a 100+ model account on every line would add round-trips to every
    single TTS request. Creates and deletes invalidate the cache immediately.
    """
    global _voice_list_cache
    cached = _voice_list_cache
    if cached is not None and (time.time() - cached[0]) < _VOICE_LIST_TTL:
        return list(cached[1])

    api_key = api_key or _load_api_key()
    page_size = 100
    collected: list = []
    seen: set[str] = set()
    max_pages = 20  # hard stop: this is a voice list, not a data feed

    for _page in range(max_pages):
        resp = requests.get(
            _MODEL_API_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            params={"self": "true", "page_size": page_size},
            timeout=load_timeout("tts", 60),
        )
        if resp.status_code != 200:
            raise Exception(
                f"Fish Audio voice list failed {resp.status_code}: {resp.text[:300]}"
            )
        payload = resp.json()
        items = payload.get("items") or []
        fresh = [m for m in items if str(m.get("_id") or "") not in seen]
        for model in fresh:
            seen.add(str(model.get("_id") or ""))
        collected.extend(fresh)

        # The public endpoint ignores `offset` and always reports
        # has_more=true, so pagination cannot be driven by those fields.
        # Stop as soon as a page brings nothing new, or once the reported
        # total is satisfied. Trusting has_more here would loop forever on
        # every single TTS line.
        total = payload.get("total")
        if not fresh or len(items) < page_size:
            break
        if isinstance(total, int) and len(collected) >= total:
            break

    _voice_list_cache = (time.time(), collected)
    return list(collected)


def delete_voice_model(model_id: str, api_key=None) -> None:
    """Delete one voice model owned by this account."""
    api_key = api_key or _load_api_key()
    resp = get_http_session().delete(
        f"{_MODEL_API_URL}/{model_id}",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=load_timeout("tts", 60),
    )
    # The API answers 204 on success; 404 means it is already gone.
    if resp.status_code not in (200, 204, 404):
        raise Exception(
            f"Fish Audio voice delete failed {resp.status_code}: {resp.text[:300]}"
        )
    _invalidate_voice_list_cache()


def _looks_like_slot_error(exc: Exception) -> bool:
    """Whether a create failure looks like a full voice-slot allowance.

    The exact wording is not documented and has not been observed, so match
    loosely on the plausible markers rather than pinning one string.
    """
    text = str(exc).lower()
    return any(
        marker in text
        for marker in ("limit", "quota", "slot", "maximum", "too many", "exceed")
    )


def _models_created_by_us(models: list) -> list:
    """Only the voice models this backend made, oldest first.

    Every model we create is titled `vl_<content hash>` (see VOICE_NAME_PREFIX),
    so voices the user built by hand in the Fish Audio studio — or any other
    model in the account — are never candidates for deletion.
    """
    ours = [
        m for m in models
        if str(m.get("title") or "").startswith(VOICE_NAME_PREFIX)
    ]
    # created_at is an ISO-8601 timestamp, so lexical order is chronological.
    return sorted(ours, key=lambda m: str(m.get("created_at") or ""))


def recycle_oldest_voice_model(api_key=None) -> bool:
    """Disabled: voice models are never deleted automatically.

    This used to delete the oldest `vl_` model when a create call failed with a
    slot-like error. That rested on a wrong assumption. Fish answers a full
    allowance with

        403 {"message": "API model creation limit reached (N/0).
             Top up API credit to raise the limit."}

    The limit is tied to API credit, not to how many models exist: as models
    were removed the reported "N" simply dropped (102 -> 101 -> ... -> 67) while
    every create still failed. Recycling therefore destroyed 36 of the user's
    cloned voices and freed no capacity at all.

    A destructive fallback that cannot achieve its goal must not run. Callers
    now surface a clear error instead; see `ensure_cloned_voice`.

    Returns False always (nothing is deleted).
    """
    rprint(
        "[red]Fish Audio: automatic voice recycling is disabled; "
        "no voice model was deleted.[/red]"
    )
    return False


def prune_voice_models(api_key=None, keep: int = None) -> int:
    """Report (never delete) voice models above the configured budget.

    Automatic deletion is deliberately disabled. The previous implementation
    grouped models into "families" keyed by a per-video id and evicted whole
    families. That grouping was unreliable (every video produced the same id)
    and, once titles became content-addressed, each voice would have counted as
    its own family — a run with `max_voice_slots: 3` would then have deleted
    nearly every voice the account owned, including the ones the current run was
    about to reuse.

    Cloned voices are expensive to rebuild and belong to the user's paid account,
    so this function only logs. Nothing is deleted here, and
    `recycle_oldest_voice_model` refuses to delete either: Fish's create limit
    is tied to API credit, so removing models frees no capacity.

    Returns 0 always (nothing is deleted).
    """
    if keep is None:
        keep = int(_load_opt("fish_audio_tts.max_voice_slots", 3) or 3)
    if keep <= 0:
        return 0

    try:
        api_key = api_key or _load_api_key()
        ours = _models_created_by_us(list_voice_models(api_key))
    except Exception as exc:  # noqa: BLE001 - housekeeping must never break a run
        rprint(f"[yellow]Fish Audio: voice budget check skipped ({exc})[/yellow]")
        return 0

    if len(ours) > keep:
        rprint(
            f"[yellow]Fish Audio: {len(ours)} cloned voice model(s) on this "
            f"account, above fish_audio_tts.max_voice_slots={keep}. Nothing is "
            f"deleted automatically; remove old voices at "
            f"https://fish.audio/app/my-voices if the account runs out of "
            f"slots.[/yellow]"
        )
    return 0


def prepare_for_run(api_key=None) -> None:
    """Housekeeping to run ONCE before dubbing starts.

    Two jobs, both cheap and both non-fatal:

    1. Prune this project's own voice models down to `max_voice_slots` so a long
       series of videos cannot silently fill the account's slot allowance.
       Only `vl_`-prefixed models are touched; anything the user created by hand
       is left alone.
    2. Drop cached ids whose model no longer exists (deleted in the web studio,
       or pruned by an earlier run), so a stale cache cannot make every line fail.

    It also pairs each per-line reference clip with its transcript before any
    line is generated: dynamic cloning is conditioned on (audio, text), and a
    prompt without matching text drifts to the model's default voice.

    Every failure is swallowed: housekeeping must never stop a dubbing run.
    """
    # Independent of the API: write the transcripts first so the very first
    # generated line already clones from a correctly described prompt.
    try:
        write_reference_transcripts()
    except Exception as exc:  # noqa: BLE001
        rprint(f"[yellow]Fish Audio: reference transcripts skipped ({exc})[/yellow]")

    try:
        api_key = api_key or _load_api_key()
    except Exception as exc:  # noqa: BLE001 - no key yet is the caller's problem
        rprint(f"[yellow]Fish Audio: skipping pre-run housekeeping ({exc})[/yellow]")
        return

    try:
        prune_voice_models(api_key)
    except Exception as exc:  # noqa: BLE001
        rprint(f"[yellow]Fish Audio: pre-run prune skipped ({exc})[/yellow]")

    # Invalidate cache entries pointing at models that are gone.
    try:
        live = {m["_id"] for m in list_voice_models(api_key)}
        stale = [k for k, v in _clone_cache.items() if v not in live]
        for k in stale:
            _clone_cache.pop(k, None)
        if stale:
            rprint(f"[cyan]Fish Audio: dropped {len(stale)} stale cached voice id(s)[/cyan]")
    except Exception as exc:  # noqa: BLE001
        rprint(f"[yellow]Fish Audio: cache validation skipped ({exc})[/yellow]")


def _create_voice_model(name: str, clip: bytes, api_key: str) -> str:
    """Upload a reference clip as a persistent voice model; return its id.

    `train_mode=fast` is Fish's instant-clone path (no long training job).
    `visibility=private` keeps the clone out of the public library — and Fish
    only requires a cover image for public voices, which we do not have.
    """
    resp = get_http_session().post(
        _MODEL_API_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        data={"type": "tts", "title": name, "train_mode": "fast", "visibility": "private"},
        files={"voices": (f"{name}.wav", clip, "audio/wav")},
        timeout=load_timeout("tts", 180),
    )
    if resp.status_code not in (200, 201):
        raise Exception(
            f"Fish Audio voice create failed {resp.status_code}: {resp.text[:400]}"
        )
    _invalidate_voice_list_cache()
    return resp.json()["_id"]


def _wait_until_trained(model_id: str, api_key: str) -> None:
    """Poll a voice model until it is usable. Creation is asynchronous."""
    deadline = time.time() + _CLONE_READY_TIMEOUT
    url = f"{_MODEL_API_URL}/{model_id}"
    while True:
        try:
            resp = get_http_session().get(
                url,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=load_timeout("tts", 60),
            )
            if resp.status_code == 200:
                state = str(resp.json().get("state") or "").lower()
                if state == "trained":
                    return
                if state == "failed":
                    raise Exception(
                        f"Fish Audio voice model {model_id} failed to train"
                    )
        except Exception as exc:  # noqa: BLE001 - only the failure state is fatal
            if "failed to train" in str(exc):
                raise
            rprint(f"[yellow]Fish Audio: voice status check failed ({exc}); retrying[/yellow]")

        if time.time() >= deadline:
            raise Exception(
                f"Fish Audio voice model {model_id} was not trained within "
                f"{_CLONE_READY_TIMEOUT}s"
            )
        time.sleep(_CLONE_POLL_INTERVAL)


# Serialises the "list the account, then create if absent" sequence.
_name_lock = threading.Lock()


def _voice_name(digest: str) -> str:
    """Title for a voice model: `vl_<content digest of the reference audio>`.

    The name is derived from the reference clip itself, so a given title can
    only ever refer to one voice. That is what makes reuse safe: re-running the
    same speaker (or a video whose preview clips are rebuilt identically) finds
    its own model, while a different speaker — even at the same index — never
    matches it.

    The previous scheme used a per-video "family" id plus a running index, which
    silently aliased every speaker of every video onto one family, then handed
    out whatever index happened to be free. Reuse then matched on title alone,
    so a female speaker could be handed a male speaker's voice from an older run
    (many separate videos all cloned as `vl_231c37b5_*`).
    """
    return f"{VOICE_NAME_PREFIX}{digest}"


def ensure_cloned_voice(ref_wav, api_key=None) -> str:
    """Return the voice model id for a reference clip, creating it on first use.

    Voices are named after the clip's content hash, so a repeat run — or another
    speaker sharing the same reference — reuses the existing model instead of
    creating a duplicate. This is the whole point of the `custom` mode: the
    clip is uploaded once, then every line's request carries only the id.
    """
    ref_path = Path(ref_wav)
    if not ref_path.exists():
        raise ValueError(f"Fish Audio voice clone: reference audio not found: {ref_path}")

    api_key = api_key or _load_api_key()

    # Cheap in-process key. This runs once per generated line, so hashing the
    # clip every time would mean decoding the reference a few hundred times per
    # video just to look up an id we already have.
    stat = ref_path.stat()
    cache_key = (str(ref_path.resolve()), stat.st_mtime_ns, stat.st_size)

    with _clone_lock:
        cached = _clone_cache.get(cache_key)
        if cached:
            return cached

        clip, digest = _prepare_reference(ref_path)
        # Content-addressed: the title can only match a model built from this
        # very audio, so a match is safe to reuse and a miss cannot collide with
        # another speaker's voice.
        name = _voice_name(digest)

        with _name_lock:
            for model in list_voice_models(api_key):
                if str(model.get("title") or "") == name:
                    _wait_until_trained(model["_id"], api_key)
                    _clone_cache[cache_key] = model["_id"]
                    rprint(
                        f"[cyan]Reusing Fish Audio voice model '{name}' "
                        f"for {ref_path.name}[/cyan]"
                    )
                    return model["_id"]

        rprint(f"[cyan]Creating Fish Audio voice model '{name}' from {ref_path.name}...[/cyan]")
        try:
            model_id = _create_voice_model(name, clip, api_key)
        except Exception as exc:  # noqa: BLE001
            # A full Fish allowance is an API-credit limit, NOT a model-count
            # limit: deleting models lowers the reported "N" without freeing any
            # capacity. Never delete the user's voices here. Report the real cause
            # so it can be fixed (top up credit) instead of silently destroying
            # assets in a loop that cannot succeed.
            if _looks_like_slot_error(exc):
                raise Exception(
                    "Fish Audio refused to create a cloned voice because the "
                    "account has reached its API model-creation limit. This is a "
                    "billing limit tied to API credit, not a shortage of free "
                    "voice slots: deleting voice models does NOT raise it. "
                    "Top up API credit at https://fish.audio/app/api-keys , or "
                    "switch fish_audio_tts.mode to 'dynamic' (which clones from "
                    "inline reference audio and creates no voice models at all). "
                    "No voice model was deleted. Original error: "
                    f"{exc}"
                ) from exc
            raise
        # Cache the id BEFORE waiting. The upload already succeeded, so the model
        # exists server-side; if training timed out, a retry must reuse this
        # model rather than create a duplicate (its name is taken, so a second
        # create would collide anyway).
        _clone_cache[cache_key] = model_id
        try:
            _wait_until_trained(model_id, api_key)
        except Exception:
            # Drop the cache entry so a later attempt re-polls this same model
            # instead of trusting an id that may still be training.
            _clone_cache.pop(cache_key, None)
            # But do not orphan it: the next lookup matches by content-hash name.
            raise
        rprint(f"[green]Fish Audio voice model ready: {name}[/green]")
        return model_id


# --------------------------------------------------------------------------- #
# Request building
# --------------------------------------------------------------------------- #

def _resolve_mode(voice_cfg) -> str:
    mode = str(_load_opt("fish_audio_tts.mode", "custom") or "custom").strip().lower()
    if voice_cfg and voice_cfg.get("is_clone") and voice_cfg.get("ref_wav"):
        # The multi-speaker router's clone mode forces a cloning path. Prefer
        # the configured mode so a user who picked `dynamic` still gets it.
        return mode if mode in ("custom", "dynamic") else "custom"
    return mode


def _resolve_preset_reference() -> str | None:
    ref = _load_opt("fish_audio_tts.reference_id")
    ref = str(ref).strip() if ref else ""
    return ref or None


def _post(payload: dict, headers: dict, msgpack: bool) -> bytes:
    """POST to /v1/tts and return the audio body, or raise with the API message."""
    # requests uses `data=` for a raw body, not `content=` (that is httpx).
    if msgpack:
        import msgpack as _msgpack

        kwargs = {"data": _msgpack.packb(payload, use_bin_type=True)}
    else:
        kwargs = {"json": payload}

    with get_http_session().post(
        _API_URL, headers=headers, timeout=load_timeout("tts", 120), stream=True, **kwargs
    ) as resp:
        if resp.status_code != 200:
            raise Exception(
                f"Fish Audio TTS API error {resp.status_code}: {resp.text[:500]}"
            )
        audio = resp.content

    if not audio:
        raise Exception("Fish Audio TTS returned an empty response body")
    return audio


@except_handler("Failed to generate audio using Fish Audio TTS", retry=3, delay=1)
def fish_audio_tts(text, save_as, voice_cfg=None, number=None):
    """Fish Audio Text-to-Speech.

    voice_cfg: optional dict from the speaker router. `is_clone + ref_wav`
    selects the configured cloning mode for that speaker's reference clip;
    `voice` overrides the preset `reference_id` for this call.

    number: the subtitle line being voiced. In dynamic mode this selects that
    line's own source audio (refers/{number}.wav) as the clone prompt, so each
    sentence is cloned from whoever actually said it and the whole-video
    reference is only a fallback.
    """
    api_key = _load_api_key()
    model = _load_model()
    mode = _resolve_mode(voice_cfg)

    payload: dict = {"text": text, "format": "wav", "latency": "normal"}
    chunk_length = _load_opt("fish_audio_tts.chunk_length")
    if chunk_length:
        payload["chunk_length"] = max(100, min(300, int(chunk_length)))
    temperature = _load_opt("fish_audio_tts.temperature")
    if temperature is not None and str(temperature) != "":
        payload["temperature"] = max(0.0, min(1.0, float(temperature)))

    msgpack = False

    if mode == "dynamic":
        # Instant zero-shot cloning: inline the reference audio. MessagePack is
        # mandatory here — JSON cannot carry raw audio bytes.
        ref_wav = _dynamic_reference(voice_cfg, number)
        if not ref_wav.exists():
            raise ValueError(f"Fish Audio TTS: reference audio not found: {ref_wav}")

        clip = _prepare_reference_clip(ref_wav)
        payload["references"] = [
            {"audio": clip, "text": _reference_text_for(ref_wav)}
        ]
        msgpack = True
        _log_dynamic_reference(ref_wav, clip)

    elif mode == "custom":
        # ID cloning: upload once, then send only the model id.
        if voice_cfg and voice_cfg.get("is_clone") and voice_cfg.get("ref_wav"):
            ref_wav = Path(voice_cfg["ref_wav"])
        else:
            from core.utils._long_ref_extractor import ensure_long_ref

            ref_wav = Path(ensure_long_ref())
        payload["reference_id"] = ensure_cloned_voice(ref_wav, api_key)

    elif mode == "preset":
        reference_id = None
        if voice_cfg and voice_cfg.get("voice"):
            reference_id = str(voice_cfg["voice"]).strip()
        reference_id = reference_id or _resolve_preset_reference()
        if not reference_id:
            raise ValueError(
                "Fish Audio TTS: preset mode needs fish_audio_tts.reference_id "
                "(a voice id from https://fish.audio/discovery)."
            )
        payload["reference_id"] = reference_id

    else:
        raise ValueError(
            f"Fish Audio TTS: unknown mode '{mode}'. "
            "Use 'preset', 'custom' (id clone), or 'dynamic' (instant clone)."
        )

    audio = _post(payload, _headers(api_key, model, msgpack), msgpack)

    # Re-encode through pydub: the pipeline probes every clip with the `wave`
    # module and rejects anything that is not plain PCM WAV.
    speech_file_path = Path(save_as)
    speech_file_path.parent.mkdir(parents=True, exist_ok=True)
    seg = AudioSegment.from_file(io.BytesIO(audio), format="wav")
    seg.export(str(speech_file_path), format="wav")
    print(f"Audio saved to {speech_file_path}")


if __name__ == "__main__":
    fish_audio_tts("你好，欢迎使用 VideoLingo！", "test_fish_audio.wav")
