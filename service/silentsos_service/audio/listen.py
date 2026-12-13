"""Try audio events without the camera or the service:

    python -m silentsos_service.audio.listen --file clip.wav
    python -m silentsos_service.audio.listen --mic [--device "MacBook Pro Microphone"] [--seconds 120]

Prints each event and, once a second, the strongest group score. The microphone is used
only with --mic; audio stays in memory (one window at most) and is never written anywhere.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, TextIO

from .detector import AudioEventDetector, DetectorConfig
from .yamnet import YamnetClassifier, load_thresholds


def run(source, detector: AudioEventDetector, seconds: Optional[float], out: TextIO = sys.stdout,
        quiet: bool = False) -> int:
    """Feed a started source into the detector; returns the number of events."""
    events = 0
    started = time.monotonic()
    last_print = started
    t0: Optional[float] = None
    while seconds is None or time.monotonic() - started < seconds:
        item = source.read()
        if item is None:
            break
        chunk, t_ms = item
        if chunk.size == 0:
            continue
        t0 = t_ms if t0 is None else t0
        for e in detector.push(chunk, t_ms):
            events += 1
            out.write(f"EVENT {e.group:8s} {e.score:.2f} ({e.label}) at {(e.t_ms - t0) / 1000:.1f} s\n")
        now = time.monotonic()
        if not quiet and now - last_print >= 1.0:
            last_print = now
            group, score = max(detector.latest_scores.items(), key=lambda kv: kv[1])
            out.write(f"  top {group:8s} {score:.2f}\n")
        out.flush()
    return events


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", type=Path, help="WAV file to replay (as fast as possible)")
    src.add_argument("--mic", action="store_true", help="listen to the microphone (explicit opt-in)")
    ap.add_argument("--device", help="input device name or index (see: python -m sounddevice)")
    ap.add_argument("--seconds", type=float, default=None, help="stop after this long (mic default: 60)")
    ap.add_argument("--quiet", action="store_true", help="print events only")
    args = ap.parse_args(argv)

    from .source import WavFileAudioSource, check_microphone, open_microphone

    device = int(args.device) if args.device and args.device.isdigit() else args.device
    if args.mic:
        problem = check_microphone(device)  # main thread: macOS can ask for permission here
        if problem:
            sys.exit(f"MICROPHONE NOT AVAILABLE: {problem}")
        source = open_microphone(enabled=True, device=device)
        seconds = 60.0 if args.seconds is None else args.seconds
        print(f"Listening for {seconds:.0f} s at {source.rate} Hz (advisory test; nothing is recorded). Ctrl+C stops.")
    else:
        source = WavFileAudioSource(args.file, realtime=False)
        seconds = args.seconds
    detector = AudioEventDetector(YamnetClassifier(), DetectorConfig(thresholds=load_thresholds()),
                                  input_rate=source.rate)
    source.start()
    try:
        n = run(source, detector, seconds, quiet=args.quiet)
    except KeyboardInterrupt:
        n = detector.stats.events
    finally:
        source.stop()
        detector.clear()
    print(f"{n} event(s); {detector.stats.windows} windows; dropped gaps {detector.stats.gaps}")


if __name__ == "__main__":
    main()
