"""Evaluate the YAMNet audio event detector on public datasets.

    python -m silentsos_service.audio.evaluate [--data service/data/audio] [--out models/audio_metrics.json]

Datasets (downloaded by hand into the git-ignored data dir, never committed):
  ESC-50        esc50/ESC-50-master/{audio,meta/esc50.csv}      CC BY-NC 3.0  (glass, crying, everyday negatives)
  UrbanSound8K  us8k/wav/fold<k>/<class>/*.wav (+ us8k/UrbanSound8K.csv)  CC BY-NC 3.0  (gunshot, urban negatives)
  Nonspeech7k   nonspeech7k/test/*.wav + test_meta.csv           CC BY 4.0     (screaming, crying, other vocal negatives)
  LibriSpeech   librispeech/LibriSpeech/test-clean/**.flac       CC BY 4.0     (speech negatives, ~5.4 h)

Step 1 runs YAMNet once per window and caches only the per-window scores of the labels in
EVENT_GROUPS (no audio) in <data>/cache/. Step 2 replays those scores through the real
AudioEventDetector for a grid of thresholds. Dev/test split: thresholds are chosen on dev
(false alarms/hour budget on dev negatives) and reported on test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from .detector import DEFAULT_MIN_WINDOWS, WINDOW_S, AudioEventDetector, DetectorConfig
from .events import EVENT_GROUPS, LABEL_TO_GROUP

SR = 16_000
SERVICE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA = SERVICE_DIR / "data" / "audio"
DEFAULT_OUT = SERVICE_DIR / "models" / "audio_metrics.json"
LABELS = sorted(LABEL_TO_GROUP)  # cached columns
# Lowest threshold considered is 0.3: below it, live claps and jingling keys fired glass/impact
# (Maksat's Mac test 2026-12-13), which the clip datasets did not show.
THRESHOLD_GRID = [round(x, 2) for x in np.arange(0.3, 0.951, 0.05)]

# ESC-50 categories that are the target sound of a group (everything else is a negative).
ESC_TARGETS = {"glass_breaking": "glass", "crying_baby": "crying"}
# Sounds that legitimately resemble a group; excluded from that group's false alarms, reported apart.
AMBIGUOUS = {"fireworks": {"gunshot"}, "thunderstorm": {"gunshot"}, "door_wood_knock": {"impact"},
             "children_playing": {"scream"}, "laugh": {"scream"}}
NS7K_TARGETS = {"screaming": "scream", "crying": "crying"}


@dataclass
class Clip:
    path: Path
    source: str  # dataset
    category: str  # dataset class name
    target: Optional[str]  # event group this clip is a positive for, else None
    split: str  # dev | test


def _hash_split(key: str) -> str:
    return "dev" if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 2 == 0 else "test"


def list_clips(data: Path) -> List[Clip]:
    clips: List[Clip] = []
    esc = data / "esc50" / "ESC-50-master"
    if (esc / "meta" / "esc50.csv").exists():
        with open(esc / "meta" / "esc50.csv", newline="") as fh:
            for row in csv.DictReader(fh):
                cat = row["category"]
                clips.append(Clip(esc / "audio" / row["filename"], "esc50", cat, ESC_TARGETS.get(cat),
                                  "dev" if int(row["fold"]) <= 3 else "test"))
    us8k = data / "us8k" / "wav"
    if us8k.exists():
        for wav in sorted(us8k.glob("fold*/*/*.wav")):
            fold, cat = int(wav.parent.parent.name[4:]), wav.parent.name
            clips.append(Clip(wav, "us8k", cat, "gunshot" if cat == "gun_shot" else None,
                              "dev" if fold % 2 == 1 else "test"))
    ns = data / "nonspeech7k"
    if (ns / "test_meta.csv").exists():
        with open(ns / "test_meta.csv", newline="") as fh:
            for row in csv.DictReader(fh):
                cat = row["Classname"]
                # split by source recording so segments of one recording stay together
                clips.append(Clip(ns / "test" / row["Filename"], "nonspeech7k", cat, NS7K_TARGETS.get(cat),
                                  _hash_split(row["File_ID"])))
    libri = data / "librispeech" / "LibriSpeech" / "test-clean"
    if libri.exists():
        for flac in sorted(libri.glob("*/*/*.flac")):
            speaker = flac.parent.parent.name
            clips.append(Clip(flac, "librispeech", "speech", None, "dev" if int(speaker) % 2 == 0 else "test"))
    return [c for c in clips if c.path.exists()]


def decode(path: Path) -> np.ndarray:
    """Decode any audio file to 16 kHz mono float32 with ffmpeg (in memory only)."""
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def window_scores(audio: np.ndarray, classifier, hop: int) -> np.ndarray:
    """Per-window scores of the cached labels, shape (n_windows, len(LABELS))."""
    win = int(round(WINDOW_S * SR))
    if audio.size < win:  # short clip: zero-pad to one window (YAMNet does the same)
        audio = np.pad(audio, (0, win - audio.size))
    rows = []
    for start in range(0, audio.size - win + 1, hop):
        scores = classifier(audio[start:start + win], SR)
        rows.append([scores.get(label, 0.0) for label in LABELS])
    return np.asarray(rows, dtype=np.float32)


def build_cache(clips: List[Clip], data: Path, latencies: List[float]) -> Dict[str, np.ndarray]:
    from .yamnet import YamnetClassifier

    cache_dir = data / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "window_scores_v1.npz"
    cached: Dict[str, np.ndarray] = {}
    if cache_file.exists():
        with np.load(cache_file) as npz:
            stored = list(npz["__labels__"])
            if set(LABELS) <= set(stored):  # a superset still works: keep only today's columns
                cols = [stored.index(label) for label in LABELS]
                cached = {k: npz[k][:, cols] for k in npz.files if k != "__labels__"}
    missing = [c for c in clips if str(c.path.relative_to(data)) not in cached]
    if missing:
        clf = YamnetClassifier()

        def timed(window, sr):
            t0 = time.perf_counter()
            out = clf(window, sr)
            latencies.append((time.perf_counter() - t0) * 1000)
            return out

        hop = int(round(WINDOW_S / 2 * SR))
        for i, clip in enumerate(missing, 1):
            try:
                audio = decode(clip.path)
            except subprocess.CalledProcessError:
                print(f"  skip undecodable {clip.path.name}", file=sys.stderr)
                continue
            cached[str(clip.path.relative_to(data))] = window_scores(audio, timed, hop)
            if i % 500 == 0 or i == len(missing):
                print(f"  scored {i}/{len(missing)} clips", file=sys.stderr)
                np.savez_compressed(cache_file, __labels__=np.asarray(LABELS), **cached)
    return cached


def replay(scores: np.ndarray, config: DetectorConfig) -> List[dict]:
    """Run cached window scores through the real detector; returns event dicts."""
    rows = iter(scores)
    det = AudioEventDetector(lambda w, sr: dict(zip(LABELS, next(rows))), config)
    win = int(round(WINDOW_S * SR))
    hop = int(round(config.hop_s * SR))
    n = len(scores)
    total = win + (n - 1) * hop
    events = det.push(np.zeros(total, dtype=np.float32), 0.0)
    return [e.to_dict() for e in events]


def clip_seconds(n_windows: int) -> float:
    return WINDOW_S + (n_windows - 1) * WINDOW_S / 2


def evaluate_split(clips: List[Clip], cache: Dict[str, np.ndarray], data: Path, thresholds: Dict[str, float],
                   min_windows) -> dict:
    """Clip-level recall/precision per group and false alarms per hour of negative audio."""
    cfg = DetectorConfig(thresholds=dict(thresholds), min_windows=min_windows)
    per_group = {g: {"pos_clips": 0, "tp_clips": 0, "tp_events": 0, "fp_events": 0, "ambiguous_events": 0,
                     "first_event_s": []} for g in EVENT_GROUPS}
    neg_seconds: Dict[str, float] = {}
    # negative hours per group, without clips that legitimately sound like that group
    neg_seconds_group: Dict[str, Dict[str, float]] = {g: {} for g in EVENT_GROUPS}
    fa_by_source: Dict[str, Dict[str, int]] = {}
    confusions: Dict[str, Dict[str, int]] = {}
    for clip in clips:
        key = str(clip.path.relative_to(data))
        if key not in cache:
            continue
        scores = cache[key]
        events = replay(scores, cfg)
        fired = {e["group"] for e in events}
        if clip.target:
            stats = per_group[clip.target]
            stats["pos_clips"] += 1
            if clip.target in fired:
                stats["tp_clips"] += 1
                first = min(e["tMs"] for e in events if e["group"] == clip.target) / 1000
                stats["first_event_s"].append(first)
        else:
            secs = clip_seconds(len(scores))
            neg_seconds[clip.source] = neg_seconds.get(clip.source, 0.0) + secs
            for g in EVENT_GROUPS:
                if g not in AMBIGUOUS.get(clip.category, set()):
                    neg_seconds_group[g][clip.source] = neg_seconds_group[g].get(clip.source, 0.0) + secs
        for e in events:
            g = e["group"]
            if g == clip.target:
                per_group[g]["tp_events"] += 1
                continue
            if g in AMBIGUOUS.get(clip.category, set()):
                per_group[g]["ambiguous_events"] += 1
                continue
            per_group[g]["fp_events"] += 1
            name = f"{clip.source}:{clip.category}"
            confusions.setdefault(g, {})[name] = confusions.setdefault(g, {}).get(name, 0) + 1
            if clip.target is None:
                fa_by_source.setdefault(clip.source, {}).setdefault(g, 0)
                fa_by_source[clip.source][g] += 1
    neg_hours = sum(neg_seconds.values()) / 3600
    out = {"negative_hours": round(neg_hours, 3),
           "negative_hours_by_source": {k: round(v / 3600, 3) for k, v in neg_seconds.items()}, "groups": {}}
    for g, s in per_group.items():
        fa = sum(src.get(g, 0) for src in fa_by_source.values())
        g_hours = sum(neg_seconds_group[g].values()) / 3600
        fl = s["first_event_s"]
        out["groups"][g] = {
            "threshold": thresholds[g],
            "positive_clips": s["pos_clips"],
            "recall": round(s["tp_clips"] / s["pos_clips"], 4) if s["pos_clips"] else None,
            # event-level: events of this group on its own positive clips vs on any other clip
            "precision": round(s["tp_events"] / (s["tp_events"] + s["fp_events"]), 4)
            if (s["tp_events"] + s["fp_events"]) else None,
            "true_events": s["tp_events"],
            "false_events_any_clip": s["fp_events"],
            "negative_hours_for_group": round(g_hours, 3),
            "false_alarms_per_hour_on_negatives": round(fa / g_hours, 3) if g_hours else None,
            "false_alarms_per_hour_by_source": {
                src: round(cnt.get(g, 0) / (neg_seconds_group[g][src] / 3600), 3) for src, cnt in fa_by_source.items()
                if cnt.get(g) and neg_seconds_group[g].get(src)},
            "ambiguous_events": s["ambiguous_events"],
            "time_to_first_event_s_p50": round(float(np.median(fl)), 3) if fl else None,
            "top_confusions": dict(sorted(confusions.get(g, {}).items(), key=lambda kv: -kv[1])[:5]),
        }
    return out


def choose_thresholds(dev: List[Clip], cache, data, budget_per_hour: float, min_windows) -> Dict[str, float]:
    """Per group: the lowest grid threshold whose dev false alarms/hour are within budget."""
    chosen: Dict[str, float] = {}
    for g in EVENT_GROUPS:
        chosen[g] = THRESHOLD_GRID[-1]
        for t in THRESHOLD_GRID:
            th = {x: 1.01 for x in EVENT_GROUPS}  # only this group can fire
            th[g] = t
            r = evaluate_split(dev, cache, data, th, min_windows)["groups"][g]
            fa = r["false_alarms_per_hour_on_negatives"]
            if fa is not None and fa <= budget_per_hour:
                chosen[g] = t
                break
    return chosen


def test_curves(test: List[Clip], cache, data, min_windows) -> Dict[str, List[dict]]:
    """Recall, precision and false alarms/hour per group across thresholds (one group at a time)."""
    curves: Dict[str, List[dict]] = {g: [] for g in EVENT_GROUPS}
    for t in [round(x, 1) for x in np.arange(0.1, 0.91, 0.1)]:
        for g in EVENT_GROUPS:
            th = {x: 1.01 for x in EVENT_GROUPS}
            th[g] = t
            r = evaluate_split(test, cache, data, th, min_windows)["groups"][g]
            curves[g].append({"threshold": t, "recall": r["recall"], "precision": r["precision"],
                              "fa_per_hour": r["false_alarms_per_hour_on_negatives"]})
    return curves


def rss_mb() -> float:
    import psutil

    return psutil.Process(os.getpid()).memory_info().rss / 1e6


def measure_runtime(n_windows: int = 300) -> dict:
    from .yamnet import YamnetClassifier

    before = rss_mb()
    clf = YamnetClassifier()
    after_load = rss_mb()
    rng = np.random.default_rng(0)
    win = int(round(WINDOW_S * SR))
    lat = []
    for _ in range(n_windows):
        w = (rng.standard_normal(win) * 0.05).astype(np.float32)
        t0 = time.perf_counter()
        clf(w, SR)
        lat.append((time.perf_counter() - t0) * 1000)
    lat = lat[5:]
    hop_s = WINDOW_S / 2
    return {
        "windows": len(lat), "latency_ms_p50": round(float(np.percentile(lat, 50)), 2),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
        "realtime_cpu_share_of_one_core": round(float(np.mean(lat)) / 1000 / hop_s, 4),
        "rss_mb_before_model": round(before, 1), "rss_mb_after_model": round(after_load, 1),
        "rss_mb_after_run": round(rss_mb(), 1),
        "min_detection_delay_s": {"one_window_groups": round(WINDOW_S, 3), "two_window_groups": round(WINDOW_S + hop_s, 3)},
        "note": "random-noise windows at 16 kHz",
    }


def main(argv: Optional[Iterable[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--budget", type=float, default=3.0,
                    help="max false alarms/hour per group on dev negatives (audio alone only reaches 'watch' "
                         "in the risk score, so a few per hour are tolerable)")
    ap.add_argument("--min-windows", type=int, default=None,
                    help="consecutive windows for every group (default: per group, see DEFAULT_MIN_WINDOWS)")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.min_windows is None:
        args.min_windows = dict(DEFAULT_MIN_WINDOWS)

    clips = list_clips(args.data)
    if not clips:
        sys.exit(f"no datasets found under {args.data}")
    counts: Dict[str, int] = {}
    for c in clips:
        counts[c.source] = counts.get(c.source, 0) + 1
    print("clips:", counts, file=sys.stderr)
    latencies: List[float] = []
    cache = build_cache(clips, args.data, latencies)
    dev = [c for c in clips if c.split == "dev"]
    test = [c for c in clips if c.split == "test"]
    chosen = choose_thresholds(dev, cache, args.data, args.budget, args.min_windows)
    flat = {g: 0.5 for g in EVENT_GROUPS}
    report = {
        "model": "yamnet.tflite (MediaPipe, Apache-2.0, 521 AudioSet classes)",
        "event_groups": {g: list(v) for g, v in EVENT_GROUPS.items()},
        "detector": {"window_s": WINDOW_S, "hop_s": WINDOW_S / 2, "min_windows": args.min_windows,
                     "refractory_s": DetectorConfig().refractory_s},
        "clips": counts,
        "split": "ESC-50 folds 1-3 dev / 4-5 test; UrbanSound8K odd folds dev / even test; "
                 "Nonspeech7k by source recording hash; LibriSpeech by speaker parity",
        "threshold_selection": f"lowest of {THRESHOLD_GRID[0]}..{THRESHOLD_GRID[-1]} with <= {args.budget} "
                               "false alarms/hour on dev negatives, per group",
        "chosen_thresholds": chosen,
        "test_at_chosen": evaluate_split(test, cache, args.data, chosen, args.min_windows),
        "test_at_0.5": evaluate_split(test, cache, args.data, flat, args.min_windows),
        "dev_at_chosen": evaluate_split(dev, cache, args.data, chosen, args.min_windows),
        "test_curves": test_curves(test, cache, args.data, args.min_windows),
        "runtime": measure_runtime(),
        "scoring_latency_ms_during_cache_build": (
            {"windows": len(latencies), "p50": round(float(np.percentile(latencies, 50)), 2),
             "p95": round(float(np.percentile(latencies, 95)), 2)} if latencies else None),
        "machine": "Intel i7-8850H MacBook Pro, CPU only",
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"chosen": chosen, "test": {g: {k: v for k, v in r.items() if k in (
        "recall", "precision", "false_alarms_per_hour_on_negatives", "positive_clips")}
        for g, r in report["test_at_chosen"]["groups"].items()}, "runtime": report["runtime"]}, indent=1))


if __name__ == "__main__":
    main()
