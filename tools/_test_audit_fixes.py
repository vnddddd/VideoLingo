"""Regression tests covering security, audio timeline, TTS/ASR, and batch fixes.

Run: .venv/Scripts/python.exe -X utf8 tools/_test_audit_fixes.py
"""
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
from pydub import AudioSegment
from pydub.generators import Sine

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class BrowserBridgeSecurityTests(unittest.TestCase):
    def setUp(self):
        self.bridge = importlib.import_module("tools.browser_bridge")

    def test_cors_blocks_arbitrary_web_origins_on_config_and_media(self):
        self.assertFalse(self.bridge._origin_allowed("https://evil.example", ["config"]))
        self.assertFalse(self.bridge._origin_allowed("https://evil.example", ["jobs"]))
        self.assertFalse(
            self.bridge._origin_allowed("https://evil.example", ["jobs", "abc123456789", "dub_loudnorm.mp3"])
        )

    def test_youtube_and_bilibili_only_allowed_for_media_delivery(self):
        self.assertFalse(self.bridge._origin_allowed("https://www.youtube.com", ["config"]))
        self.assertFalse(self.bridge._origin_allowed("https://www.bilibili.com", ["jobs"]))
        self.assertTrue(
            self.bridge._origin_allowed("https://www.youtube.com", ["jobs", "abc123456789", "dub_loudnorm.mp3"])
        )
        self.assertTrue(
            self.bridge._origin_allowed("https://www.bilibili.com", ["jobs", "abc123456789", "dub.srt"])
        )
        self.assertFalse(
            self.bridge._origin_allowed("https://www.youtube.com", ["jobs", "abc123456789", "log.txt"])
        )

    def test_extension_and_local_clients_allowed(self):
        self.assertTrue(self.bridge._origin_allowed("chrome-extension://abcdefghijklmnop", ["config"]))
        self.assertTrue(self.bridge._origin_allowed("chrome-extension://abcdefghijklmnop", ["jobs"]))
        self.assertTrue(self.bridge._origin_allowed("", ["config"]))

    def test_job_id_rejects_traversal(self):
        self.assertFalse(self.bridge._is_valid_job_id(".."))
        self.assertFalse(self.bridge._is_valid_job_id("../secret"))
        self.assertIsNone(self.bridge._job_file_path("..", "dub.srt"))
        self.assertIsNone(self.bridge._speaker_preview_file_path("..", "spk_0.wav"))
        self.assertTrue(self.bridge._is_valid_job_id("a1b2c3d4e5f6"))


class AudioPipelineTests(unittest.TestCase):
    def test_merge_audio_keeps_absolute_alignment_when_segment_missing(self):
        merge = importlib.import_module("core._11_merge_audio")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a0 = root / "0.wav"
            a2 = root / "2.wav"
            Sine(440, sample_rate=16000).to_audio_segment(duration=500).export(str(a0), format="wav")
            Sine(880, sample_rate=16000).to_audio_segment(duration=500).export(str(a2), format="wav")

            audios = [str(a0), str(root / "missing_1.wav"), str(a2)]
            times = [[0.0, 0.5], [1.0, 2.0], [3.0, 3.5]]
            merged = merge.merge_audio_segments(audios, times, sample_rate=16000)

            # Segment 2 starts at 3.0s and lasts 0.5s -> total must be 3.5s, NOT 2.5s.
            self.assertAlmostEqual(merged.duration_seconds, 3.5, delta=0.02)
            # Window [0.6s, 2.9s] should be silent; [3.05s, 3.45s] should carry the 880Hz tone.
            self.assertEqual(merged[600:2900].rms, 0)
            self.assertGreater(merged[3050:3450].rms, 100)

    def test_atempo_filter_chaining_stays_within_valid_bounds(self):
        gen = importlib.import_module("core._10_gen_audio")
        for ratio in (0.3, 0.5, 1.25, 2.0, 2.5, 4.5):
            expr = gen._build_atempo_filter(ratio)
            factors = [float(part.split("=", 1)[1]) for part in expr.split(",")]
            product = 1.0
            for f in factors:
                self.assertGreaterEqual(f, 0.5)
                self.assertLessEqual(f, 2.0)
                product *= f
            self.assertAlmostEqual(product, ratio, places=4)

    def test_process_chunk_handles_tiny_duration_without_negative_speed(self):
        gen = importlib.import_module("core._10_gen_audio")
        df = pd.DataFrame([{"real_dur": 0.4, "tol_dur": 0.05, "tolerance": 0.0, "gap": 0.0}])
        with patch.object(gen, "load_key", return_value=1.5):
            speed, _keep = gen.process_chunk(df, accept=1.2, min_speed=1.0)
        self.assertGreaterEqual(speed, 1.0)
        self.assertLessEqual(speed, 1.5)

    def test_fit_or_shorten_line_feeds_updated_text_on_second_rewrite(self):
        gen = importlib.import_module("core._10_gen_audio")
        tasks_df = pd.DataFrame([{"number": 1, "lines": ["very long line one"], "text": "very long line one"}])
        seen_inputs = []

        def fake_shorten(text, target):
            seen_inputs.append(text)
            return text[:-5] if len(text) > 5 else text

        with (
            patch.object(gen, "load_key", return_value=1.4),
            patch.object(gen, "get_audio_duration", return_value=5.0),
            patch.object(gen, "fit_audio_to_duration", side_effect=gen.AudioFitTooFastError("f", 2.0, 1.4)),
            patch.object(gen, "shorten_text_for_audio_fit", side_effect=fake_shorten),
            patch.object(gen, "regenerate_adjusted_line", return_value="dummy.wav"),
            patch.object(gen, "try_native_speed_refit", return_value=None),
        ):
            with self.assertRaises(gen.AudioFitTooFastError):
                gen.fit_or_shorten_line(tasks_df, 0, 0, "dummy.wav", 1.0, 1.0, max_rewrites=2, allow_overrun=False)

        self.assertEqual(len(seen_inputs), 2)
        self.assertNotEqual(seen_inputs[0], seen_inputs[1])


class TTSAndASRTests(unittest.TestCase):
    def test_tts_main_rejects_unknown_method_instead_of_writing_silence(self):
        tts = importlib.import_module("core.tts_backend.tts_main")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.wav"
            with (
                patch.object(tts, "load_key", return_value="nonexistent_engine"),
                patch.object(tts, "_TTS_ESTIMATOR", new=object()),
                patch.object(tts, "estimate_duration", return_value=1.0),
            ):
                with self.assertRaises(ValueError):
                    tts.tts_main("Hello world", str(out), 1, None)
            self.assertFalse(out.exists())

    def test_tts_backends_have_required_imports(self):
        openai_tts = importlib.import_module("core.tts_backend.openai_tts")
        azure_tts = importlib.import_module("core.tts_backend.azure_tts")
        f5tts = importlib.import_module("core.tts_backend._302_f5tts")
        self.assertTrue(callable(openai_tts.load_timeout))
        self.assertTrue(callable(azure_tts.load_timeout))
        self.assertTrue(hasattr(f5tts, "Path"))

    def test_elevenlabs_elev2whisper_matches_audio_preprocess_schema(self):
        el = importlib.import_module("core.asr_backend.elevenlabs_asr")
        ap = importlib.import_module("core.asr_backend.audio_preprocess")
        raw = {
            "words": [
                {"text": "Hello", "type": "word", "start": 0.0, "end": 0.4, "speaker_id": "spk_0"},
                {"text": " ", "type": "spacing", "start": 0.4, "end": 0.5, "speaker_id": "spk_0"},
                {"text": "world", "type": "word", "start": 0.5, "end": 0.9, "speaker_id": "spk_0"},
            ]
        }
        converted = el.elev2whisper(raw)
        df = ap.process_transcription(converted)
        self.assertEqual(df["text"].tolist(), ["Hello", "world"])
        self.assertEqual(df["speaker_id"].tolist(), ["spk_0", "spk_0"])

    def test_normalize_audio_volume_handles_pure_silence(self):
        ap = importlib.import_module("core.asr_backend.audio_preprocess")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "silent.wav"
            dst = Path(tmp) / "out.wav"
            AudioSegment.silent(duration=200, frame_rate=16000).export(str(src), format="wav")
            result = ap.normalize_audio_volume(str(src), str(dst), format="wav")
            self.assertEqual(result, str(dst))
            self.assertTrue(dst.exists())

    def test_nvenc_preset_mapping(self):
        ff = importlib.import_module("core.utils.ffmpeg_utils")
        with patch.object(ff, "_safe_load", side_effect=lambda k, d: {"ffmpeg_hwaccel": "nvenc", "ffmpeg_preset": "veryfast", "ffmpeg_quality": 23}.get(k, d)):
            args, name = ff.get_video_encoder_args()
        self.assertEqual(name, "nvenc")
        self.assertIn("p2", args)
        self.assertNotIn("veryfast", args)


class TextAndCacheTests(unittest.TestCase):
    def test_ask_gpt_cache_separates_models_and_reads_legacy_json(self):
        ag = importlib.import_module("core.utils.ask_gpt")
        with tempfile.TemporaryDirectory() as tmp:
            legacy = Path(tmp) / "demo.json"
            legacy.write_text(
                json.dumps([{"model": "m1", "prompt": "hi", "resp_type": None, "resp": "old"}]),
                encoding="utf-8",
            )
            with patch.object(ag, "GPT_LOG_FOLDER", tmp):
                self.assertEqual(ag._load_cache("hi", None, "demo", model="m1"), "old")
                self.assertIs(ag._load_cache("hi", None, "demo", model="m2"), ag._CACHE_MISS)
                ag._save_cache("m2", "hi", "", None, "", log_title="demo")
                # Empty string must still be treated as a cache hit, not miss.
                self.assertEqual(ag._load_cache("hi", None, "demo", model="m2"), "")

    def test_translate_lines_preserves_numeric_order_and_tolerates_missing_origin(self):
        tl = importlib.import_module("core.translate_lines")
        out_of_order = {"2": {"direct": "第二句"}, "1": {"direct": "第一句"}}
        with (
            patch.object(tl, "ask_gpt", return_value=out_of_order),
            patch.object(tl, "load_key", return_value=False),
            patch.object(tl, "generate_shared_prompt", return_value=""),
            patch.object(tl, "get_prompt_faithfulness", return_value="p"),
            patch.object(tl.console, "print"),
        ):
            translated, _ = tl.translate_lines("Line 1\nLine 2", None, None, None, None)
        self.assertEqual(translated, "第一句\n第二句")

    def test_get_sentence_timestamps_handles_punctuation_only_first_line(self):
        gs = importlib.import_module("core._6_gen_sub")
        df_words = pd.DataFrame([{"text": "hello", "start": 1.0, "end": 1.5}])
        df_sents = pd.DataFrame([{"Source": "..."}, {"Source": "hello"}])
        ts, _ = gs.get_sentence_timestamps(df_words, df_sents)
        self.assertEqual(len(ts), 2)
        self.assertEqual(ts[1], (1.0, 1.5))

    def test_batch_sequential_quota_and_safe_stem(self):
        bs = importlib.import_module("tools.batch_sequential_dub")
        self.assertFalse(bs.has_quota_error("00:04:02 failed to decode frame 402"))
        self.assertTrue(bs.has_quota_error("Fish Audio TTS API error 402: payment required"))
        self.assertTrue(bs.has_quota_error("insufficient_user_quota"))
        s1 = bs.safe_stem(Path("第01讲 市场结构.mp4"))
        s2 = bs.safe_stem(Path("第01讲 交易心理.mp4"))
        self.assertNotEqual(s1, s2)


class PerformanceOptimizationTests(unittest.TestCase):
    def test_get_audio_duration_reads_wav_without_spawning_ffmpeg(self):
        ap = importlib.import_module("core.asr_backend.audio_preprocess")
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "clip.wav"
            Sine(440, sample_rate=16000).to_audio_segment(duration=1250).export(str(wav), format="wav")
            with patch.object(ap.subprocess, "Popen", side_effect=AssertionError("ffmpeg must not run for WAV")):
                dur = ap.get_audio_duration(str(wav))
            self.assertAlmostEqual(dur, 1.25, delta=0.01)

    def test_http_session_pool_reuses_per_thread_and_isolates_across_threads(self):
        import threading

        hp = importlib.import_module("core.utils.http_pool")
        s1 = hp.get_http_session()
        s2 = hp.get_http_session()
        self.assertIs(s1, s2)

        other = []
        t = threading.Thread(target=lambda: other.append(hp.get_http_session()))
        t.start()
        t.join()
        self.assertEqual(len(other), 1)
        self.assertIsNot(s1, other[0])

    def test_silero_vad_prefers_onnx_when_onnxruntime_is_installed(self):
        import importlib.util

        if importlib.util.find_spec("onnxruntime") is None:
            self.skipTest("onnxruntime not installed")
        vad = importlib.import_module("core.tts_backend.tts_vad")
        vad._get_tts_vad_model.cache_clear()
        model = vad._get_tts_vad_model()
        self.assertIn("Onnx", type(model).__name__)

    def test_gen_audio_streams_chunk_adjustment_while_later_tts_still_runs(self):
        import threading

        gen = importlib.import_module("core._10_gen_audio")
        chunk0_adjusted = threading.Event()
        events = []

        tasks_df = pd.DataFrame([
            {
                "number": 1, "lines": ["hello"], "text": "hello",
                "start_time": "00:00:00.000", "end_time": "00:00:01.000",
                "duration": 1.0, "gap": 2.0, "tolerance": 1.5, "tol_dur": 2.5,
                "cut_off": 1, "speaker_id": None,
            },
            {
                "number": 2, "lines": ["world"], "text": "world",
                "start_time": "00:00:03.000", "end_time": "00:00:04.000",
                "duration": 1.0, "gap": 1.0, "tolerance": 1.0, "tol_dur": 2.0,
                "cut_off": 1, "speaker_id": None,
            },
        ])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def fake_process_row(row, df):
                num = int(row["number"])
                if num == 2:
                    # Wait briefly so chunk 0's streamed ffmpeg worker can overlap with row 2's TTS.
                    chunk0_adjusted.wait(timeout=3.0)
                wav = root / f"{num}_0_temp.wav"
                Sine(440, sample_rate=16000).to_audio_segment(duration=800).export(str(wav), format="wav")
                events.append(("tts", num))
                return num, 0.8

            def fake_adjust(src, dst, sf):
                Path(dst).write_bytes(Path(src).read_bytes())
                if Path(src).name.startswith("1_"):
                    events.append(("adjust", 1))
                    chunk0_adjusted.set()
                else:
                    events.append(("adjust", 2))

            cfg = {
                "tts_method": "fish_audio_tts",
                "tts_max_workers": 2,
                "ffmpeg_max_workers": 2,
                "max_workers": 2,
                "speed_factor.min": 1.0,
                "speed_factor.accept": 1.2,
                "speed_factor.max": 1.5,
            }
            with (
                patch.object(gen, "TEMP_FILE_TEMPLATE", str(root / "{}_temp.wav")),
                patch.object(gen, "OUTPUT_FILE_TEMPLATE", str(root / "{}.wav")),
                patch.object(gen, "load_key", side_effect=lambda k: cfg[k]),
                patch.object(gen, "load_positive_int", return_value=2),
                patch.object(gen, "_invalidate_stale_tts_cache"),
                patch.object(gen, "process_row", side_effect=fake_process_row),
                patch.object(gen, "adjust_audio_speed", side_effect=fake_adjust),
                patch.object(gen, "rprint"),
            ):
                # Force row 2 into the parallel pool (warmup=1) or even during warmup
                # row 1 finishes before row 2 starts and immediately dispatches chunk 0!
                df_out, plans, durations = gen._generate_and_stream_adjust(tasks_df.copy())
                self.assertTrue(chunk0_adjusted.is_set(), "chunk 0 adjust must start before row 2 finishes TTS")
                self.assertIsNotNone(plans)
                self.assertEqual(set(durations.keys()), {(1, 0), (2, 0)})
                df_final = gen.merge_chunks(df_out, precomputed_plans=plans, precomputed_durations=durations)

            self.assertEqual(len(df_final["new_sub_times"].iloc[0]), 1)
            self.assertEqual(len(df_final["new_sub_times"].iloc[1]), 1)
            # Chunk 0 adjustment must occur BEFORE row 2 finishes TTS (true streaming overlap).
            self.assertLess(events.index(("adjust", 1)), events.index(("tts", 2)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
