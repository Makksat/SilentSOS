"""Per-hand miss rates from a recorded session and its cue file.

    python -m silentsos_service.session_report                 # newest session + cues
    python -m silentsos_service.session_report --session F --cues C
    python -m silentsos_service.session_report --delete-all    # remove every recording

For each "critical" cue (window = cue .. cue + attempt + rest) it reports whether
the rules and the shadow classifier confirmed the sequence, the furthest stage
each reached, and why they reset. Confirmations outside critical windows count
as false confirmations. Prints a summary and writes report-<session>.json next
to the recording. Reads local files only.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from .session_log import DEFAULT_DIR

STAGE_ORDER = {"idle": 0, "open-palm": 1, "thumb-folded": 2, "completed": 3}


@dataclass
class Window:
    hand: str
    rep: int
    start: float
    end: float
    frames: list[dict] = field(default_factory=list)


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _stage_max(stages: Iterable[str]) -> str:
    best = "idle"
    for stage in stages:
        if STAGE_ORDER.get(stage, 0) > STAGE_ORDER[best]:
            best = stage
    return best


def _compress(seq: Iterable[Any]) -> list[Any]:
    out: list[Any] = []
    for item in seq:
        if not out or out[-1] != item:
            out.append(item)
    return out


def analyse(frames: list[dict], cues: list[dict]) -> dict[str, Any]:
    begin = next((c for c in cues if c["kind"] == "begin"), {})
    attempt_s = float(begin.get("attemptS", 6.0))
    rests = {(c["hand"], c["rep"]): c["wall"] for c in cues if c["kind"] == "rest"}
    windows: list[Window] = []
    critical = [c for c in cues if c["kind"] == "critical"]
    for idx, cue in enumerate(critical):
        # Window runs to the next cue of any kind, so late completions still count.
        later = [c["wall"] for c in cues if c["wall"] > cue["wall"] and c["kind"] in ("critical", "pause", "negative", "end")]
        end = min(later) if later else rests.get((cue["hand"], cue["rep"]), cue["wall"] + attempt_s) + 3.0
        windows.append(Window(cue["hand"], cue["rep"], cue["wall"], end))
    negative = next((c for c in cues if c["kind"] == "negative"), None)
    neg_end = next((c["wall"] for c in cues if c["kind"] == "end"), None)

    def window_of(wall: float) -> Optional[Window]:
        for w in windows:
            if w.start <= wall < w.end:
                return w
        return None

    outside = Counter()
    neg = Counter()
    neg_frames = 0
    for fr in frames:
        if fr.get("type") != "frame":
            continue
        w = window_of(fr["wall"])
        if w is not None:
            w.frames.append(fr)
            continue
        p = fr["processed"]
        sh = fr.get("shadow") or {}
        in_neg = negative is not None and negative["wall"] <= fr["wall"] < (neg_end or float("inf"))
        bucket = neg if in_neg else outside
        if in_neg:
            neg_frames += 1
        if p.get("criticalConfirmedNow"):
            bucket["rules_critical"] += 1
        if p.get("confirmedNow"):
            bucket["rules_standard"] += 1
        if sh.get("wouldConfirmNow"):
            bucket["shadow_critical"] += 1

    attempts = []
    for w in windows:
        procs = [f["processed"] for f in w.frames]
        shadows = [f.get("shadow") or {} for f in w.frames]
        hand_frames = sum(1 for f in w.frames if f.get("landmarks"))
        attempts.append({
            "hand": w.hand,
            "rep": w.rep,
            "frames": len(w.frames),
            "handFrames": hand_frames,
            "handedness": Counter(p.get("rawHandedness") for p in procs if p.get("rawHandedness")).most_common(1)[0][0]
            if any(p.get("rawHandedness") for p in procs) else None,
            "rules": {
                "confirmed": any(p.get("criticalConfirmedNow") for p in procs),
                "maxStage": _stage_max(p.get("criticalStage", "idle") for p in procs),
                "poses": _compress((p.get("geometry") or {}).get("pose") for p in procs if p.get("handId")),
                "resets": sorted({p.get("criticalResetReason") for p in procs} - {None, "none"}),
                "standardIncident": any(p.get("confirmedNow") for p in procs),
            },
            "shadow": {
                "confirmed": any(s.get("wouldConfirmNow") for s in shadows),
                "maxStage": _stage_max(s.get("stage", "idle") for s in shadows),
                "poses": _compress(s.get("pose") for s in shadows if s.get("pose") not in (None, "none")),
                "resets": sorted({s.get("resetReason") for s in shadows} - {None, "none"}),
            } if any(shadows) else None,
        })

    by_hand: dict[str, dict[str, Any]] = {}
    for hand in _compress(a["hand"] for a in attempts):
        rows = [a for a in attempts if a["hand"] == hand]
        n = len(rows)
        seen = [a for a in rows if a["handFrames"] > 0]
        summary = {"attempts": n, "handVisible": len(seen)}
        for who in ("rules", "shadow"):
            got = [a for a in rows if a[who] and a[who]["confirmed"]]
            if any(a[who] for a in rows):
                summary[who] = {
                    "confirmed": len(got),
                    "missRate": round(1 - len(got) / n, 3) if n else None,
                    "stoppedAt": dict(Counter(a[who]["maxStage"] for a in rows if not a[who]["confirmed"])),
                }
        by_hand[hand] = summary

    return {
        "attempts": attempts,
        "byHand": by_hand,
        "negative": {"frames": neg_frames, **neg} if negative else None,
        "outsideWindows": dict(outside),
    }


def replay_shadow(frames: list[dict], thresholds: dict[str, float], model_path: Optional[Path] = None) -> list[dict]:
    """Recompute the shadow output from the recorded landmarks with other thresholds.

    Uses the recorded handId and timestamps, so the sequence machine sees exactly
    what it saw live. Returns new frame dicts; the recording is not modified.
    """
    from .distress.shadow import DEFAULT_MODEL, ShadowDistress

    shadow = ShadowDistress.from_file(model_path or DEFAULT_MODEL, thresholds)
    out = []
    for fr in frames:
        if fr.get("type") != "frame":
            out.append(fr)
            continue
        points = [{"x": p[0], "y": p[1]} for p in fr["landmarks"]] if fr.get("landmarks") else None
        result = shadow.observe(points, fr["tMs"], fr.get("aspect", 1.0), fr["processed"].get("handId"))
        out.append({**fr, "shadow": result})
    return out


def _parse_thresholds(text: str) -> dict[str, float]:
    out = {}
    for part in text.split(","):
        pose, value = part.split("=")
        out[pose.strip()] = float(value)
    return out


def _newest(directory: Path, prefix: str) -> Optional[Path]:
    files = sorted(directory.glob(f"{prefix}-*.jsonl"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def format_summary(report: dict[str, Any]) -> str:
    lines = []
    for hand, s in report["byHand"].items():
        lines.append(f"{hand}: {s['attempts']} attempts, hand visible in {s['handVisible']}")
        for who in ("rules", "shadow"):
            if who in s:
                r = s[who]
                lines.append(f"  {who:6s} confirmed {r['confirmed']}/{s['attempts']} (miss {r['missRate']:.0%}); "
                             f"misses stopped at {r['stoppedAt'] or '-'}")
    if report["negative"] is not None:
        lines.append(f"ordinary movement: {report['negative']}")
    lines.append(f"outside cue windows: {report['outsideWindows'] or 'nothing confirmed'}")
    lines.append("per attempt (rules / shadow max stage, shadow poses):")
    for a in report["attempts"]:
        sh = a["shadow"] or {}
        lines.append(
            f"  {a['hand']:5s} {a['rep']:2d}: rules {'OK ' if a['rules']['confirmed'] else a['rules']['maxStage']:12s}"
            f" shadow {('OK ' if sh.get('confirmed') else sh.get('maxStage', '-')):12s}"
            f" poses {' > '.join(map(str, sh.get('poses', [])))[:70]}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-hand miss rates from a recorded session")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--session", type=Path)
    parser.add_argument("--cues", type=Path)
    parser.add_argument(
        "--replay-shadow", metavar="POSE=P,...",
        help="recompute the shadow classifier offline with these thresholds, e.g. thumb-folded=0.6",
    )
    parser.add_argument("--delete-all", action="store_true", help="delete every recording, cue file and report")
    args = parser.parse_args()
    if args.delete_all:
        removed = 0
        for pattern in ("session-*.jsonl", "cues-*.jsonl", "report-*.json"):
            for path in args.dir.glob(pattern):
                path.unlink()
                removed += 1
        print(f"deleted {removed} files from {args.dir}")
        return
    session = args.session or _newest(args.dir, "session")
    cues = args.cues or _newest(args.dir, "cues")
    if session is None or cues is None:
        raise SystemExit(f"need a session-*.jsonl and a cues-*.jsonl in {args.dir}")
    frames = load_jsonl(session)
    suffix = ""
    if args.replay_shadow:
        import logging

        logging.getLogger("silentsos.distress").setLevel(logging.WARNING)
        frames = replay_shadow(frames, _parse_thresholds(args.replay_shadow))
        suffix = "-replay"
        print(f"shadow replayed offline with {args.replay_shadow}")
    report = analyse(frames, load_jsonl(cues))
    out = session.with_name(session.name.replace("session-", "report-").replace(".jsonl", f"{suffix}.json"))
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"session {session.name}, cues {cues.name}")
    print(format_summary(report))
    print(f"full report: {out}")


if __name__ == "__main__":
    main()
