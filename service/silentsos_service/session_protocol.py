"""Guided gesture session: speaks cues and logs when each one was given.

Run in its own terminal while the service runs with ``--record-session``:

    python -m silentsos_service.session_protocol            # 10 per hand
    python -m silentsos_service.session_protocol --reps 5

Writes ``service/data/sessions/cues-<time>.jsonl`` (wall-clock times only).
``session_report`` matches those cues to the recording. Uses the macOS ``say``
command when present, otherwise prints only.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

from .session_log import DEFAULT_DIR

ATTEMPT_S = 6.0   # time given for palm -> thumb -> fist
STEP_S = 1.5      # spoken "Palm" / "Thumb in" / "Fist" spacing inside an attempt
REST_S = 3.0      # hand down between attempts
SWITCH_S = 15.0   # hands out of frame between the two hands
NEGATIVE_S = 30.0  # ordinary movement, no gesture


class Speaker:
    def __init__(self, enabled: bool = True) -> None:
        self._say = shutil.which("say") if enabled else None

    def __call__(self, text: str) -> None:
        print(f">>> {text}", flush=True)
        if self._say:
            subprocess.Popen([self._say, text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run(
    reps: int,
    hands: list[str],
    out_dir: Path = DEFAULT_DIR,
    speak: Optional[Callable[[str], None]] = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.time,
    negative_s: float = NEGATIVE_S,
) -> Path:
    speak = speak or Speaker()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"cues-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    with open(path, "w", encoding="utf-8") as out:
        def cue(kind: str, **fields) -> None:
            out.write(json.dumps({"kind": kind, "wall": round(clock(), 3), **fields}) + "\n")
            out.flush()

        cue("begin", reps=reps, hands=hands, attemptS=ATTEMPT_S)
        speak("Get ready. Each time: open palm to the camera, fold the thumb across the palm, "
              "then close the fingers over the thumb. Starting in ten seconds.")
        sleep(10)
        for h_index, hand in enumerate(hands):
            if h_index:
                speak("Hands down and out of the frame.")
                cue("pause")
                sleep(SWITCH_S)
            for i in range(1, reps + 1):
                speak(f"{hand} hand, {i}. Palm.")
                cue("critical", hand=hand, rep=i)
                # Paced sub-cues so every attempt is the same gesture at the same speed.
                sleep(STEP_S)
                speak("Thumb in.")
                sleep(STEP_S)
                speak("Fist.")
                sleep(ATTEMPT_S - 2 * STEP_S)
                speak("Down.")
                cue("rest", hand=hand, rep=i)
                sleep(REST_S)
        if negative_s > 0:
            speak("Now move normally. No gesture.")
            cue("negative", durationS=negative_s)
            sleep(negative_s)
        speak("Done. Press Stop.")
        cue("end")
    print(f"cues written to {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Speak gesture cues and log their times")
    parser.add_argument("--reps", type=int, default=10, help="critical sequences per hand (default 10)")
    parser.add_argument("--hands", default="right,left", help="order of hands, e.g. right,left")
    parser.add_argument("--no-voice", action="store_true", help="print cues only")
    parser.add_argument("--negative-s", type=float, default=NEGATIVE_S)
    args = parser.parse_args()
    hands = [h.strip() for h in args.hands.split(",") if h.strip()]
    run(args.reps, hands, speak=Speaker(not args.no_voice), negative_s=args.negative_s)


if __name__ == "__main__":
    main()
