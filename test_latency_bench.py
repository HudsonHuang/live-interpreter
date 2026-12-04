"""Tests for the headless latency harness (tools/latency_bench.py).

The harness is only useful if it can be checked without any cloud credential, so
these tests pin down the percentile maths, the stage ordering, the reported
schema/provenance and the refusal of the reserved cloud backend.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tools.latency_bench as bench  # noqa: E402  (path set up above)


def make_config(**overrides) -> bench.BenchConfig:
    defaults = dict(
        duration_s=0.9,
        sentence_ms=300,
        chunk_ms=100,
        asr_latency_ms=20.0,
        asr_jitter_ms=0.0,
        mt_latency_ms=15.0,
        mt_jitter_ms=0.0,
        display_tick_ms=100,
        runs=1,
        seed=1,
    )
    defaults.update(overrides)
    return bench.BenchConfig(**defaults)


def write_wav(path: Path, seconds: float, rate: int = 16000, channels: int = 1) -> Path:
    frames = int(seconds * rate)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(b"\x00\x00" * frames)
    return path


class PercentileTests(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        values = [10.0, 20.0, 30.0, 40.0, 50.0]
        self.assertEqual(bench.percentile(values, 50), 30.0)
        self.assertEqual(bench.percentile(values, 95), 50.0)
        self.assertEqual(bench.percentile([7.0], 95), 7.0)

    def test_empty(self) -> None:
        self.assertIsNone(bench.percentile([], 50))

    def test_unsorted_input(self) -> None:
        self.assertEqual(bench.percentile([50.0, 10.0, 30.0, 20.0, 40.0], 50), 30.0)


class FakeRunTests(unittest.TestCase):
    def test_stage_ordering_and_arithmetic(self) -> None:
        report = bench.run_bench(make_config())
        rows = report["runs"][0]["sentences"]
        self.assertEqual(len(rows), 3)
        for row in rows:
            for key in ("audio_end_ms", "asr_final_ms", "mt_done_ms", "visible_ms", "asr_ms", "mt_ms", "display_ms", "e2e_ms"):
                self.assertIsNotNone(row[key], key)
            self.assertGreaterEqual(row["asr_final_ms"], row["audio_end_ms"])
            self.assertGreaterEqual(row["mt_done_ms"], row["asr_final_ms"])
            self.assertGreaterEqual(row["visible_ms"], row["mt_done_ms"])
            self.assertAlmostEqual(row["e2e_ms"], row["asr_ms"] + row["mt_ms"] + row["display_ms"], delta=0.01)
            self.assertGreaterEqual(row["asr_ms"], 19.0)  # configured 20 ms, wall clock cannot be faster than 19
            self.assertGreaterEqual(row["mt_ms"], 14.0)
            # A render can never be earlier than the next display tick.
            self.assertGreaterEqual(row["display_ms"], 0.0)
            self.assertLess(row["display_ms"], 100 + 150)

    def test_report_schema_and_provenance(self) -> None:
        report = bench.run_bench(make_config())
        self.assertEqual(report["schema"], bench.SCHEMA)
        self.assertIn("fake", report["provenance"]["backends"])
        self.assertIn("NOT", report["provenance"]["valid_for"])
        self.assertTrue(report["semantics"]["e2e_ms"])
        self.assertEqual(report["config"]["sentences_per_run"], 3)
        self.assertEqual(report["config"]["injected_frames_per_run"], 9)
        self.assertEqual(report["summary"]["metrics"]["e2e_ms"]["count"], 3)
        json.dumps(report)  # must be JSON serialisable as-is

    def test_runs_pool_samples(self) -> None:
        report = bench.run_bench(make_config(duration_s=0.6, runs=2))
        self.assertEqual(len(report["runs"]), 2)
        self.assertEqual(report["summary"]["metrics"]["e2e_ms"]["count"], 4)

    def test_partials_can_be_disabled(self) -> None:
        report = bench.run_bench(make_config(partials=False))
        rows = report["runs"][0]["sentences"]
        self.assertTrue(all(row["first_text_after_start_ms"] is None for row in rows))

    def test_partials_give_first_text_before_final(self) -> None:
        report = bench.run_bench(make_config(duration_s=0.3, partials=True))
        row = report["runs"][0]["sentences"][0]
        self.assertIsNotNone(row["first_text_after_start_ms"])
        self.assertLessEqual(row["first_text_ms"], row["visible_ms"])


class AudioInputTests(unittest.TestCase):
    def test_wav_length_drives_sentence_count(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = write_wav(Path(directory) / "sample.wav", 1.0)
            report = bench.run_bench(make_config(audio=path, sentence_ms=250))
        self.assertEqual(report["config"]["audio"], str(path))
        self.assertEqual(report["config"]["sentences_per_run"], 4)
        self.assertEqual(report["config"]["injected_frames_per_run"], 12)

    def test_rejects_wrong_sample_rate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = write_wav(Path(directory) / "bad.wav", 0.5, rate=8000)
            with contextlib.redirect_stderr(io.StringIO()) as stderr:
                code = bench.main(["--audio", str(path), "--report", str(Path(directory) / "r.json")])
        self.assertEqual(code, 2)
        self.assertIn("16 kHz", stderr.getvalue())


class CloudBackendTests(unittest.TestCase):
    def test_requires_key_and_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, {}, clear=True):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = bench.main(["--backend", "cloud", "--report", str(Path(directory) / "r.json")])
        self.assertEqual(code, 2)
        self.assertIn("DASHSCOPE_API_KEY", stderr.getvalue())
        self.assertFalse((Path(directory) / "r.json").exists())

    def test_refuses_with_key_because_not_wired(self) -> None:
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, {"DASHSCOPE_API_KEY": "dummy"}):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = bench.main(["--backend", "cloud", "--report", str(Path(directory) / "r.json")])
        self.assertEqual(code, 2)
        self.assertIn("尚未接入", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
