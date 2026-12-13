# Lessons (mistakes and failed approaches)

Format and rules: `.claude/skills/project-memory/SKILL.md`. Newest at the bottom.

## L-20261212-1: thumb fold threshold was tuned on synthetic fixtures only
Tried: thumb folded when tip ≤ 0.95 palm sizes from palm center.  Failed because: a real relaxed spread thumb sits at ~0.83, so open palms read as `thumb-folded`.  Instead: add the tip's lateral position on the index→pinky knuckle axis; check thresholds against real MediaPipe output (screenshots re-run locally) before trusting fixtures.
Refs: src/handGeometry.ts, PROJECT_STATE.md Mission 05 checkpoint C
