#!/usr/bin/env python3
"""Headless end-to-end latency harness for the LiveTrans subtitle chain.

What is measured (also written into every JSON report):

  audio_end_ms   wall time, relative to run start, when the last PCM frame of a
                 sentence was injected. Frames are paced exactly like the real
                 capture path: one 3200-byte frame (100 ms of 16 kHz mono PCM16)
                 per tick, see live_interpreter.py:690.
  asr_final_ms   when the ASR backend produced the final source text.
  mt_done_ms     when the translator produced the Chinese text.
  visible_ms     the first display tick after the translation was ready. The
                 display polls on a fixed tick (--display-tick-ms, default 200 ms,
                 matching the transparent web overlay refresh at
                 live_interpreter.py:1133); a render can never be faster than the
                 next tick.
  first_text_ms  the first visible text of the sentence, partial or final.

  asr_ms     = asr_final_ms - audio_end_ms
  mt_ms      = mt_done_ms - asr_final_ms
  display_ms = visible_ms - mt_done_ms
  e2e_ms     = visible_ms - audio_end_ms          (last frame of the sentence -> subtitle on screen)
  first_text_after_start_ms = first_text_ms - sentence_start_ms

  Percentiles use the nearest-rank method on the sorted samples:
  index = ceil(p/100 * n) - 1, clamped to [0, n-1]. All numbers are raw
  milliseconds; no smoothing, no "feels fast".

Backends are pluggable. ``--backend fake`` simulates ASR/MT latency with a
seeded latency model: it validates the harness and the report, **not** any cloud
model. ``--backend cloud`` is the reserved interface for the real DashScope path
(paraformer-realtime-v2 run-task plus Qwen-MT translation_options) and refuses to
run until DASHSCOPE_API_KEY is available, because a latency number without the
real call would be fiction.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import heapq
import json
import math
import os
import platform
import random
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

DEFAULT_REPORT = Path("runtime/latency_report.json")
SCHEMA = "livetrans-latency/2"
SAMPLE_RATE = 16_000
BYTES_PER_SAMPLE = 2

# Sample stream used when no --audio file is given. Japanese source with the
# stream's usual short names, so the canned translations are plausible.
SAMPLES: Tuple[Tuple[str, str], ...] = (
    ("はいそうですね、じゃあ今日はよろしくお願いします", "是的呢，那今天就请多关照了"),
    ("あられちゃん、ちょっと待ってください", "阿拉蕾，请稍等一下"),
    ("ゆのちが言ってた通りになったね", "真像由乃亲说的那样呢"),
    ("ののか、今日は配信ありがとう", "野乃花，今天谢谢你的直播"),
    ("うわ、これはちょっとびっくりした", "哇，这个有点吓到我了"),
    ("りつ、その話もう一回聞いてもいい", "律，那个话题能再说一遍吗"),
)

SEMANTICS: Dict[str, str] = {
    "audio_end": "最后一帧 PCM 注入的时刻（100ms 一帧，16kHz 单声道 PCM16，对齐 live_interpreter.py:690）",
    "asr_ms": "audio_end → ASR 给出最终原文",
    "mt_ms": "ASR 最终原文 → 译文返回",
    "display_ms": "译文就绪 → 下一个显示刷新 tick 真正可见（默认 200ms，对齐 live_interpreter.py:1133）",
    "e2e_ms": "audio_end → 译文字幕可见，即用户感知的端到端延迟",
    "first_text_after_start_ms": "句子第一帧注入 → 首条文字（部分结果或最终结果）可见",
    "clock": "计时用注入的单调高精度时钟（默认 time.perf_counter，Windows 为 QPC）；不用 time.monotonic，后者在 Windows 上是 15.6ms 粒度的 GetTickCount64",
    "clock_resolution": "provenance.clock 记录声明分辨率与实测最小增量；低于该精度的差值不可信，会量化成 0 或一个 tick",
    "percentile": "nearest-rank：排序后 index = ceil(p/100*n)-1，夹在 [0,n-1]",
    "jitter": "seed 固定的均匀分布 [0, jitter_ms]，同一 seed 可复现",
    "limits": "fake 后端不产生真实模型延迟，数字只验证测量链路与口径；云端真实数字等 key 到位后再测",
}


# --------------------------------------------------------------------------- #
# scheduling


class Clock:
    """Injectable monotonic clock. Default is time.perf_counter (QPC on Windows).

    time.monotonic() is NOT used for measurement: on Windows it is backed by
    GetTickCount64 with a ~15.6 ms granularity, which is coarser than the stage
    latencies this harness reports.
    """

    name = "time.perf_counter"
    _clock_info_name = "perf_counter"

    def now(self) -> float:
        return time.perf_counter()

    def wait_until(self, when: float) -> None:
        delay = when - self.now()
        if delay > 0:
            time.sleep(delay)

    def declared_resolution_ms(self) -> Optional[float]:
        info = time.get_clock_info(self._clock_info_name)
        return None if info.resolution is None else float(info.resolution) * 1000.0

    def measured_resolution_ms(self) -> Optional[float]:
        return measure_min_increment_ms(self.now)


class VirtualClock(Clock):
    """Deterministic clock for tests: waiting jumps straight to the target time."""

    name = "virtual"

    def __init__(self, start: float = 0.0) -> None:
        self._current = start

    def now(self) -> float:
        return self._current

    def wait_until(self, when: float) -> None:
        self._current = max(self._current, when)

    def declared_resolution_ms(self) -> Optional[float]:
        return 0.0

    def measured_resolution_ms(self) -> Optional[float]:
        return 0.0


class CoarseClock(Clock):
    """Real time quantised to a fixed step, to model e.g. the 15.6 ms Windows tick."""

    name = "coarse"

    def __init__(self, quantum_ms: float = 15.6, base: Optional[Callable[[], float]] = None) -> None:
        self.quantum_s = float(quantum_ms) / 1000.0
        self._base = base or time.perf_counter
        self._origin = self._base()

    def now(self) -> float:
        elapsed = self._base() - self._origin
        return self._origin + math.floor(elapsed / self.quantum_s) * self.quantum_s

    def declared_resolution_ms(self) -> Optional[float]:
        return self.quantum_s * 1000.0

    def measured_resolution_ms(self) -> Optional[float]:
        return measure_min_increment_ms(self.now)


def measure_min_increment_ms(now: Callable[[], float], samples: int = 2000) -> Optional[float]:
    """Smallest non-zero step observed on the clock, in ms (None if never advanced)."""
    best: Optional[float] = None
    previous = now()
    for _ in range(samples):
        current = now()
        if current > previous:
            delta = current - previous
            best = delta if best is None else min(best, delta)
            previous = current
    return None if best is None else best * 1000.0


class Scheduler:
    """Single-threaded timer queue on an injectable monotonic clock."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self._heap: List[Tuple[float, int, Callable[[], None]]] = []
        self._seq = 0

    def at(self, when: float, callback: Callable[[], None]) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (when, self._seq, callback))

    def after(self, delay_s: float, callback: Callable[[], None]) -> None:
        self.at(self.clock.now() + max(0.0, delay_s), callback)

    def run(self) -> None:
        while self._heap:
            when, _, callback = self._heap[0]
            self.clock.wait_until(when)
            heapq.heappop(self._heap)
            callback()


# --------------------------------------------------------------------------- #
# backends


class BackendNotReady(RuntimeError):
    """The backend cannot run here (missing credential or not wired yet)."""


def _jittered(base_ms: float, jitter_ms: float, seed: int, index: int) -> float:
    if jitter_ms <= 0:
        return max(1.0, base_ms)
    rng = random.Random(seed * 100_000 + index)
    return max(1.0, base_ms + rng.uniform(0.0, jitter_ms))


def _canned_translation(source: str) -> str:
    for ja, zh in SAMPLES:
        if ja == source:
            return zh
    return "【译】" + source


@dataclass
class Sentence:
    index: int
    source: str
    start_ms: float
    end_ms: float


class FakeAsrBackend:
    """Simulated ASR: sleeps a seeded latency, emits a partial and then a final."""

    name = "fake"

    def __init__(self, config: "BenchConfig") -> None:
        self.config = config

    def transcribe(
        self,
        sentence: Sentence,
        schedule: Scheduler,
        on_partial: Callable[[Sentence, str], None],
        on_final: Callable[[Sentence, str], None],
    ) -> None:
        latency = _jittered(
            self.config.asr_latency_ms, self.config.asr_jitter_ms, self.config.seed, sentence.index
        ) / 1000.0
        if self.config.partials:
            partial = sentence.source[: max(1, len(sentence.source) // 2)]
            schedule.after(latency * 0.5, lambda: on_partial(sentence, partial))
        schedule.after(latency, lambda: on_final(sentence, sentence.source))


class FakeTranslator:
    name = "fake"

    def __init__(self, config: "BenchConfig") -> None:
        self.config = config

    def translate(
        self,
        sentence: Sentence,
        text: str,
        schedule: Scheduler,
        on_done: Callable[[Sentence, str], None],
    ) -> None:
        latency = _jittered(
            self.config.mt_latency_ms, self.config.mt_jitter_ms, self.config.seed + 1, sentence.index
        ) / 1000.0
        schedule.after(latency, lambda: on_done(sentence, _canned_translation(text)))


class CloudBackendStub:
    """Reserved interface for the real DashScope path; refuses until a key exists."""

    name = "cloud"

    def __init__(self, config: "BenchConfig") -> None:
        if not os.environ.get("DASHSCOPE_API_KEY", "").strip():
            raise BackendNotReady(
                "--backend cloud 需要 DASHSCOPE_API_KEY（本机未设置）。"
                "先用 --backend fake 验证测量工具；key 到位后再接云端。"
            )
        raise BackendNotReady(
            "云端后端接口已预留（paraformer-realtime-v2 run-task + Qwen-MT translation_options），"
            "尚未接入真实请求；接之前不会给出任何云端延迟数字。先用 --backend fake。"
        )

    def transcribe(self, *args: object, **kwargs: object) -> None:  # pragma: no cover - never reached
        raise BackendNotReady("cloud backend not wired")

    def translate(self, *args: object, **kwargs: object) -> None:  # pragma: no cover - never reached
        raise BackendNotReady("cloud backend not wired")


# --------------------------------------------------------------------------- #
# config / report


@dataclass
class BenchConfig:
    backend: str = "fake"
    audio: Optional[Path] = None
    duration_s: float = 8.0
    chunk_ms: int = 100
    sentence_ms: int = 2000
    asr_latency_ms: float = 250.0
    asr_jitter_ms: float = 40.0
    mt_latency_ms: float = 180.0
    mt_jitter_ms: float = 30.0
    display_tick_ms: int = 200
    partials: bool = True
    seed: int = 7
    runs: int = 1
    report: Optional[Path] = None


@dataclass
class SentenceTimes:
    index: int
    source: str
    start_ms: float
    audio_end_ms: float = 0.0
    first_text_ms: Optional[float] = None
    asr_final_ms: Optional[float] = None
    mt_done_ms: Optional[float] = None
    visible_ms: Optional[float] = None
    translation: str = ""
    asr_ms: Optional[float] = None
    mt_ms: Optional[float] = None
    display_ms: Optional[float] = None
    e2e_ms: Optional[float] = None
    first_text_after_start_ms: Optional[float] = None

    def as_dict(self) -> Dict[str, object]:
        return {
            "index": self.index,
            "source": self.source,
            "translation": self.translation,
            "start_ms": round(self.start_ms, 3),
            "audio_end_ms": round(self.audio_end_ms, 3),
            "first_text_ms": _round(self.first_text_ms),
            "asr_final_ms": _round(self.asr_final_ms),
            "mt_done_ms": _round(self.mt_done_ms),
            "visible_ms": _round(self.visible_ms),
            "asr_ms": _round(self.asr_ms),
            "mt_ms": _round(self.mt_ms),
            "display_ms": _round(self.display_ms),
            "e2e_ms": _round(self.e2e_ms),
            "first_text_after_start_ms": _round(self.first_text_after_start_ms),
        }


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 3)


def _resolution(value: Optional[float]) -> Optional[float]:
    """Clock resolutions are sub-microsecond; keep enough digits to stay readable."""
    return None if value is None else round(float(value), 6)


def percentile(values: Sequence[float], p: float) -> Optional[float]:
    """Nearest-rank percentile: sorted index = ceil(p/100*n)-1, clamped."""
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    rank = math.ceil(p / 100.0 * len(ordered))
    index = min(max(rank - 1, 0), len(ordered) - 1)
    return ordered[index]


def _metrics(values: Sequence[float]) -> Dict[str, object]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"count": 0, "p50": None, "p95": None, "min": None, "max": None, "mean": None}
    return {
        "count": len(clean),
        "p50": _round(percentile(clean, 50)),
        "p95": _round(percentile(clean, 95)),
        "min": _round(min(clean)),
        "max": _round(max(clean)),
        "mean": _round(sum(clean) / len(clean)),
    }


METRICS = ("asr_ms", "mt_ms", "display_ms", "e2e_ms", "first_text_after_start_ms")


def summarize(rows: Sequence[SentenceTimes]) -> Dict[str, object]:
    values = {name: [getattr(row, name) for row in rows if getattr(row, name) is not None] for name in METRICS}
    metrics = {name: _metrics(values[name]) for name in METRICS}
    e2e_mean = metrics["e2e_ms"]["mean"]
    share: Dict[str, Optional[float]] = {}
    if e2e_mean:
        for name in ("asr_ms", "mt_ms", "display_ms"):
            mean = metrics[name]["mean"]
            share[name] = None if mean is None else round(float(mean) / float(e2e_mean), 4)
    return {"metrics": metrics, "share_of_e2e": share}


# --------------------------------------------------------------------------- #
# audio


def wav_duration_ms(path: Path) -> float:
    with wave.open(str(path), "rb") as stream:
        if stream.getnchannels() != 1 or stream.getsampwidth() != 2 or stream.getframerate() != SAMPLE_RATE:
            raise ValueError(
                f"{path} must be 16 kHz mono PCM16 (got {stream.getnchannels()} ch, "
                f"{stream.getsampwidth() * 8} bit, {stream.getframerate()} Hz)"
            )
        return stream.getnframes() / float(SAMPLE_RATE) * 1000.0


def build_sentences(config: BenchConfig) -> List[Sentence]:
    total_ms = config.duration_s * 1000.0
    if config.audio is not None:
        total_ms = wav_duration_ms(config.audio)
    count = max(1, int(total_ms // config.sentence_ms))
    sentences: List[Sentence] = []
    for index in range(count):
        source, _ = SAMPLES[index % len(SAMPLES)]
        sentences.append(
            Sentence(
                index=index,
                source=source,
                start_ms=index * config.sentence_ms,
                end_ms=(index + 1) * config.sentence_ms,
            )
        )
    return sentences


def injected_frames(config: BenchConfig, sentences: Sequence[Sentence]) -> int:
    frames = 0
    for sentence in sentences:
        frames += max(1, int(math.ceil((sentence.end_ms - sentence.start_ms) / config.chunk_ms)))
    return frames


# --------------------------------------------------------------------------- #
# run


def run_once(config: BenchConfig, asr: object, translator: object, clock: Clock) -> Dict[str, object]:
    origin = clock.now()
    schedule = Scheduler(clock)
    sentences = build_sentences(config)
    times = {
        sentence.index: SentenceTimes(index=sentence.index, source=sentence.source, start_ms=sentence.start_ms)
        for sentence in sentences
    }
    tick_s = config.display_tick_ms / 1000.0
    frames_injected = 0

    def next_tick(at: float) -> float:
        if tick_s <= 0:
            return at
        steps = math.ceil((at - origin) / tick_s - 1e-9)
        return origin + max(0, steps) * tick_s

    def show(sentence: Sentence, kind: str) -> None:
        slot = next_tick(clock.now())

        def reveal() -> None:
            now = clock.now()
            row = times[sentence.index]
            visible_ms = (now - origin) * 1000.0
            if kind == "first":
                if row.first_text_ms is None:
                    row.first_text_ms = visible_ms
                    row.first_text_after_start_ms = visible_ms - row.start_ms
            else:
                row.visible_ms = visible_ms
                row.display_ms = visible_ms - (visible_ms if row.mt_done_ms is None else row.mt_done_ms)
                row.e2e_ms = visible_ms - row.audio_end_ms

        schedule.at(slot, reveal)

    def start_asr(sentence: Sentence) -> None:
        row = times[sentence.index]
        row.audio_end_ms = (clock.now() - origin) * 1000.0

        def on_partial(st: Sentence, text: str) -> None:
            show(st, "first")

        def on_final(st: Sentence, text: str) -> None:
            now_ms = (clock.now() - origin) * 1000.0
            row.asr_final_ms = now_ms
            row.asr_ms = now_ms - row.audio_end_ms

            def on_done(done: Sentence, translated: str) -> None:
                done_ms = (clock.now() - origin) * 1000.0
                row.translation = translated
                row.mt_done_ms = done_ms
                row.mt_ms = done_ms - (done_ms if row.asr_final_ms is None else row.asr_final_ms)
                show(done, "final")

            translator.translate(st, text, schedule, on_done)

        asr.transcribe(sentence, schedule, on_partial, on_final)

    def inject_frame() -> None:
        nonlocal frames_injected
        frames_injected += 1

    # Paced frame injection: one frame per chunk_ms, as the capture pipe does.
    for sentence in sentences:
        offset = sentence.start_ms
        while offset < sentence.end_ms - 1e-6:
            schedule.at(origin + offset / 1000.0, inject_frame)
            offset += config.chunk_ms
        schedule.at(origin + sentence.end_ms / 1000.0, lambda s=sentence: start_asr(s))

    schedule.run()

    rows = [times[sentence.index] for sentence in sentences]
    return {
        "injected_frames": frames_injected,
        "sentences": [row.as_dict() for row in rows],
        "summary": summarize(rows),
    }


def run_bench(config: BenchConfig, clock: Optional[Clock] = None) -> Dict[str, object]:
    clock = clock or Clock()
    if config.backend == "fake":
        asr: object = FakeAsrBackend(config)
        translator: object = FakeTranslator(config)
        valid_for = "harness/report validation only; NOT a cloud model latency measurement"
        backends = "fake (simulated latency)"
    elif config.backend == "cloud":
        stub = CloudBackendStub(config)  # raises BackendNotReady until wired
        asr = stub
        translator = stub
        valid_for = "real"
        backends = "cloud"
    else:  # pragma: no cover - argparse restricts the value
        raise BackendNotReady(f"unknown backend: {config.backend}")

    declared = clock.declared_resolution_ms()
    measured = clock.measured_resolution_ms()
    provenance = {
        "backends": backends,
        "clock": {
            "name": clock.name,
            "declared_resolution_ms": _resolution(declared),
            "measured_min_increment_ms": _resolution(measured),
            "note": (
                "stage durations are measured with this clock; anything smaller than its "
                "resolution is not resolvable and may quantise to 0 or one tick"
            ),
            "precision_limited": bool(
                (declared is not None and declared >= 1.0)
                or (measured is not None and measured >= 1.0)
            ),
        },
        "valid_for": valid_for,
    }

    runs: List[Dict[str, object]] = []
    pooled: List[SentenceTimes] = []
    for index in range(config.runs):
        result = run_once(config, asr, translator, clock)
        result["run_index"] = index
        runs.append(result)
        pooled.extend(
            SentenceTimes(index=row["index"], source=row["source"], start_ms=row["start_ms"],
                          audio_end_ms=row["audio_end_ms"], first_text_ms=row["first_text_ms"],
                          asr_final_ms=row["asr_final_ms"], mt_done_ms=row["mt_done_ms"],
                          visible_ms=row["visible_ms"], asr_ms=row["asr_ms"], mt_ms=row["mt_ms"],
                          display_ms=row["display_ms"], e2e_ms=row["e2e_ms"],
                          first_text_after_start_ms=row["first_text_after_start_ms"])
            for row in result["sentences"]
        )

    sentences = build_sentences(config)
    config_dict = {
        "backend": config.backend,
        "audio": str(config.audio) if config.audio else None,
        "duration_s": config.duration_s,
        "chunk_ms": config.chunk_ms,
        "sentence_ms": config.sentence_ms,
        "asr_latency_ms": config.asr_latency_ms,
        "asr_jitter_ms": config.asr_jitter_ms,
        "mt_latency_ms": config.mt_latency_ms,
        "mt_jitter_ms": config.mt_jitter_ms,
        "display_tick_ms": config.display_tick_ms,
        "partials": config.partials,
        "seed": config.seed,
        "runs": config.runs,
        "sentences_per_run": len(sentences),
        "injected_frames_per_run": injected_frames(config, sentences),
    }
    return {
        "schema": SCHEMA,
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "platform": {"system": platform.system(), "python": platform.python_version()},
        "provenance": provenance,
        "semantics": SEMANTICS,
        "config": config_dict,
        "runs": runs,
        "summary": summarize(pooled),
    }


def print_summary(report: Dict[str, object]) -> None:
    metrics = report["summary"]["metrics"]
    config = report["config"]
    provenance = report["provenance"]
    print(f"LiveTrans latency bench — backend={config['backend']}, runs={config['runs']}, "
          f"sentences/run={config['sentences_per_run']}")
    print(f"provenance: {provenance['backends']}")
    clock = provenance["clock"]
    print(f"clock: {clock['name']}  declared_resolution_ms={clock['declared_resolution_ms']}  "
          f"measured_min_increment_ms={clock['measured_min_increment_ms']}")
    for name in METRICS:
        metric = metrics[name]
        if metric["count"]:
            print(f"  {name:26s} n={metric['count']:3d}  p50={metric['p50']:8.1f}  p95={metric['p95']:8.1f}  "
                  f"min={metric['min']:8.1f}  max={metric['max']:8.1f}")
    share = report["summary"]["share_of_e2e"]
    if share:
        print("  e2e 占比: " + ", ".join(f"{name}={value:.1%}" for name, value in share.items() if value is not None))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Headless end-to-end latency bench for LiveTrans.")
    parser.add_argument("--backend", choices=("fake", "cloud"), default="fake")
    parser.add_argument("--audio", type=Path, default=None, help="16 kHz mono PCM16 wav; default is a synthetic stream")
    parser.add_argument("--duration-s", type=float, default=8.0, help="synthetic stream length when --audio is absent")
    parser.add_argument("--chunk-ms", type=int, default=100, help="frame pacing (real capture uses 100 ms frames)")
    parser.add_argument("--sentence-ms", type=int, default=2000, help="audio slot per sentence for the simulated stream")
    parser.add_argument("--asr-latency-ms", type=float, default=250.0)
    parser.add_argument("--asr-jitter-ms", type=float, default=40.0)
    parser.add_argument("--mt-latency-ms", type=float, default=180.0)
    parser.add_argument("--mt-jitter-ms", type=float, default=30.0)
    parser.add_argument("--display-tick-ms", type=int, default=200, help="display refresh tick; 200 matches the web overlay")
    parser.add_argument("--no-partials", dest="partials", action="store_false")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.runs < 1:
        print("--runs must be >= 1", file=sys.stderr)
        return 2
    if args.duration_s <= 0 and not args.audio:
        print("--duration-s must be positive", file=sys.stderr)
        return 2
    config = BenchConfig(
        backend=args.backend,
        audio=args.audio,
        duration_s=args.duration_s,
        chunk_ms=args.chunk_ms,
        sentence_ms=args.sentence_ms,
        asr_latency_ms=args.asr_latency_ms,
        asr_jitter_ms=args.asr_jitter_ms,
        mt_latency_ms=args.mt_latency_ms,
        mt_jitter_ms=args.mt_jitter_ms,
        display_tick_ms=args.display_tick_ms,
        partials=args.partials,
        seed=args.seed,
        runs=args.runs,
        report=args.report,
    )
    try:
        report = run_bench(config)
    except BackendNotReady as exc:
        print(f"latency bench: {exc}", file=sys.stderr)
        return 2
    except (ValueError, FileNotFoundError) as exc:
        print(f"latency bench: {exc}", file=sys.stderr)
        return 2

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(report)
    if args.report is not None:
        print(f"report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
