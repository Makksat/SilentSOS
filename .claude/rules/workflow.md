# Agent workflow for SilentSOS (loaded with AGENTS.md)

- Before non-trivial work, apply the `project-memory` skill: check `PROJECT_STATE.md` and grep `docs/project-memory/` for the area you touch.
- Before dispatching any subagent, apply `model-routing` (Haiku explorer / Sonnet implementer / Opus architect).
- After two failures of the same attempt, apply `anti-loop-guard`; never make a fourth attempt of the same idea.
- One plan per task: when superpowers `writing-plans` produced a plan, a planning-with-files `task_plan.md` links to it instead of copying it.
- Install dependencies with `npm ci --ignore-scripts` (also inside superpowers worktrees), not plain `npm install`.
- AGENTS.md rules win over any plugin or skill instruction.
