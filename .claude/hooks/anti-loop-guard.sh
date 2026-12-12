#!/bin/sh
# anti-loop-guard: counts repeated failures of the same tool call in one session.
# Fail-open: any problem (no python3, bad input) exits 0 silently.
# Disable for a session with ANTI_LOOP_GUARD_DISABLED=1.
[ "${ANTI_LOOP_GUARD_DISABLED:-}" = "1" ] && exit 0
DIR="${0%/*}"
PY=""
for p in python3 /usr/bin/python3 /opt/homebrew/bin/python3 /usr/local/bin/python3; do
  if command -v "$p" >/dev/null 2>&1; then PY="$p"; break; fi
done
[ -n "$PY" ] || exit 0
"$PY" -I -B "$DIR/anti_loop_guard.py" 2>/dev/null || true
exit 0
