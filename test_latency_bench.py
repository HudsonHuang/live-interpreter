"""Tests for the headless latency harness (tools/latency_bench.py).

The harness must be verifiable without a cloud credential. These tests pin the
percentile maths, the stage arithmetic, the report schema/provenance and the
refusal of the reserved cloud backend.

Timing is injected: the VirtualClock tests assert exact stage differences, the
real-clock tests only assert order and the e2e identity, and the coarse-clock
test reproduces a 15.6 ms-granularity clock (the Windows tick clock that made
the first CI run fail) to prove the harness does not produce negative or
unordered numbers when the clock is coarser than the measured stages.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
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


class VirtualClockTests(unittest.TestCase):
    """Deterministic clock: every stage difference is exactly the configured delay."""

    def test_exact_stage_differences(self) -> None:
        clock = bench.VirtualClock()
        report = bench.run_bench(make_config(), clock=clock)
        rows = report["runs"][0]["sentences"]
        self.assertEqual(len(rows), 3)
        tick_s = 0.1
        for index, row in enumerate(rows):
            audio_end = (index + 1) * 0.3
            asr_final = audio_end + 0.020
            mt_done = asr_final + 0.015
            ticks = math.ceil(mt_done / tick_s - 1e-9)
            visible = ticks * tick_s
            self.assertAlmostEqual(row["asr_ms"], 20.0, delta=1e-6)
            self.assertAlmostEqual(row["mt_ms"], 15.0, delta=1e-6)
            self.assertAlmostEqual(row["mt_done_ms"], mt_done * 1000.0, delta=1e-6)
            self.assertAlmostEqual(row["display_ms"], (visible - mt_done) * 1000.0, delta=1e-6)
            self.assertAlmostEqual(row["e2e_ms"], (visible - audio_end) * 1000.0, delta=1e-6)
            self.assertAlmostEqual(
                row["e2e_ms"], row["asr_ms"] + row["mt_ms"] + row["display_ms"], delta=1e-6
            )

    def test_virtual_clock_reports_its_own_resolution(self) -> None:
        report = bench.run_bench(make_config(duration_s=0.3), clock=bench.VirtualClock())
        clock = report["provenance"]["clock"]
        self.assertEqual(clock["name"], "virtual")
        self.assertEqual(clock["declared_resolution_ms"], 0.0)
        self.assertFalse(clock["precision_limited"])


class RealClockTests(unittest.TestCase):
    """Wall-clock smoke: only ordering and the e2e identity, never a magnitude."""

    def test_invariants_only(self) -> None:
        report = bench.run_bench(
            make_config(duration_s=0.6, asr_latency_ms=5.0, mt_latency_ms=5.0, display_tick_ms=50)
        )
        for row in report["runs"][0]["sentences"]:
            self.assertGreaterEqual(row["asr_final_ms"], row["audio_end_ms"])
            self.assertGreaterEqual(row["mt_done_ms"], row["asr_final_ms"])
            self.assertGreaterEqual(row["visible_ms"], row["mt_done_ms"])
            self.assertGreaterEqual(row["asr_ms"], 0.0)
            self.assertGreaterEqual(row["mt_ms"], 0.0)
            self.assertGreaterEqual(row["display_ms"], 0.0)
            self.assertAlmostEqual(
                row["e2e_ms"], row["asr_ms"] + row["mt_ms"] + row["display_ms"], delta=0.01
            )

    def test_report_records_clock_and_measured_resolution(self) -> None:
        report = bench.run_bench(make_config(duration_s=0.3))
        clock = report["provenance"]["clock"]
        self.assertEqual(clock["name"], "time.perf_counter")
        self.assertIsNotNone(clock["declared_resolution_ms"])
        self.assertIsNotNone(clock["measured_min_increment_ms"])
        self.assertGreaterEqual(clock["measured_min_increment_ms"], 0.0)
        self.assertIn("resolution", clock["note"])
        self.assertFalse(clock["precision_limited"])


class CoarseClockTests(unittest.TestCase):
    """Regression for run 47411066227: the harness must survive a 15.6 ms clock."""

    def test_quantised_clock_keeps_numbers_valid(self) -> None:
        clock = bench.CoarseClock(15.6)
        report = bench.run_bench(
            make_config(duration_s=0.6, asr_latency_ms=20.0, mt_latency_ms=20.0, display_tick_ms=50),
            clock=clock,
        )
        rows = report["runs"][0]["sentences"]
        self.assertTrue(rows)
        for row in rows:
            for key in ("asr_ms", "mt_ms", "display_ms", "e2e_ms"):
                self.assertIsNotNone(row[key], key)
                self.assertGreaterEqual(row[key], 0.0, f"{key} must not go negative on a coarse clock")
            self.assertGreaterEqual(row["asr_final_ms"], row["audio_end_ms"])
            self.assertGreaterEqual(row["mt_done_ms"], row["asr_final_ms"])
            self.assertGreaterEqual(row["visible_ms"], row["mt_done_ms"])
            self.assertAlmostEqual(
                row["e2e_ms"], row["asr_ms"] + row["mt_ms"] + row["display_ms"], delta=0.01
            )
        clock_info = report["provenance"]["clock"]
        self.assertEqual(clock_info["name"], "coarse")
        self.assertAlmostEqual(clock_info["declared_resolution_ms"], 15.6, delta=1e-9)
        self.assertTrue(clock_info["precision_limited"])
        measured = clock_info["measured_min_increment_ms"]
        self.assertTrue(measured is None or measured >= 15.0)


class FakeRunTests(unittest.TestCase):
    def test_report_schema_and_provenance(self) -> None:
        report = bench.run_bench(make_config())
        self.assertEqual(report["schema"], bench.SCHEMA)
        self.assertIn("fake", report["provenance"]["backends"])
        self.assertIn("NOT", report["provenance"]["valid_for"])
        self.assertTrue(report["semantics"]["e2e_ms"])
        self.assertTrue(report["semantics"]["clock_resolution"])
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
