"""PostToolUseFailure hook for the anti-loop-guard skill.

Reads the hook payload on stdin, keys the failed call by tool + normalized
input, counts it per session in a private temp dir, and on the 3rd (6th, 9th…)
identical failure adds a short instruction to Claude's context. Never blocks,
never runs anything, never touches the network or the repository.
"""
import hashlib
import json
import os
import re
import sys
import tempfile

THRESHOLD = 3


def key_for(tool, tool_input):
    if not isinstance(tool_input, dict):
        tool_input = {}
    if tool in ("Bash", "PowerShell"):
        basis = re.sub(r"\s+", " ", str(tool_input.get("command", ""))).strip()
    elif tool in ("Edit", "Write", "MultiEdit", "NotebookEdit", "Read"):
        basis = str(tool_input.get("file_path") or tool_input.get("notebook_path") or "")
    elif tool in ("WebFetch",):
        basis = str(tool_input.get("url", ""))
    else:
        basis = json.dumps(tool_input, sort_keys=True, default=str)[:2000]
    return hashlib.sha256(f"{tool}\x00{basis}".encode()).hexdigest()[:16], basis


def main():
    try:
        data = json.load(sys.stdin)
    except Exception:
        return
    if data.get("hook_event_name") not in (None, "PostToolUseFailure"):
        return
    if data.get("is_interrupt"):
        return
    tool = str(data.get("tool_name", ""))
    session = str(data.get("session_id", "nosession"))
    k, basis = key_for(tool, data.get("tool_input"))

    root = os.path.join(tempfile.gettempdir(), f"claude-anti-loop-{os.getuid()}")
    os.makedirs(root, mode=0o700, exist_ok=True)
    sid = hashlib.sha256(session.encode()).hexdigest()[:16]
    path = os.path.join(root, sid + ".json")
    try:
        with open(path) as f:
            counts = json.load(f)
    except Exception:
        counts = {}
    n = int(counts.get(k, 0)) + 1
    counts[k] = n
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(counts, f)
    os.replace(tmp, path)

    if n % THRESHOLD != 0:
        return
    shown = basis if len(basis) <= 160 else basis[:157] + "..."
    msg = (
        f"[anti-loop-guard] This {tool} call has now failed {n} times in this session"
        f" ({shown!r}). Do not retry it unchanged. Apply the anti-loop-guard skill:"
        " stop, list what was tried and why each failed, form a new hypothesis or a"
        " different approach, escalate or ask the user if none is left, and record"
        " the failed approach in docs/project-memory/LESSONS.md."
    )
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUseFailure",
                                             "additionalContext": msg}}))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
