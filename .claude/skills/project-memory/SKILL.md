---
name: project-memory
description: Use at the start of non-trivial SilentSOS work to recall past decisions and mistakes, and at the end of a task, after a design decision, or after a failed approach to record it. Says which file each kind of fact goes in (AGENTS.md, PROJECT_STATE.md, docs/project-memory/, planning-with-files) so nothing is written twice.
---

# Project memory for SilentSOS

Each kind of fact has exactly one home. Don't copy a fact into a second file;
link to it.

| Fact | Home | Who writes |
| --- | --- | --- |
| Permanent rules and invariants | `AGENTS.md` | Only with the user's explicit approval |
| Completed and verified work, test/build results, blockers, next steps | `PROJECT_STATE.md` | End of each task (required by `AGENTS.md`) |
| Decisions: what was chosen, why, what was rejected | `docs/project-memory/DECISIONS.md` | When a decision is made or reversed |
| Mistakes and failed approaches, so they aren't repeated | `docs/project-memory/LESSONS.md` | After an `anti-loop-guard` stop or a reverted change |
| The current multi-step task: plan, findings, progress log | planning-with-files (`task_plan.md`, `findings.md`, `progress.md`) | During the task; the plugin's hooks restore it |
| Personal, machine-local notes | Claude's auto memory | Claude Code itself; not shared, don't duplicate here |

## At the start

1. `AGENTS.md` is already loaded. Read the relevant sections of
   `PROJECT_STATE.md`.
2. Grep `docs/project-memory/LESSONS.md` and `DECISIONS.md` for the area you are
   touching (file name, feature, error text). Read only the matching entries.
3. If a planning-with-files plan is active, its hooks already show it; resume
   it instead of starting a new one.

## At the end of a task

1. Promote from `progress.md`/`findings.md` only what will matter after this
   task: verified results to `PROJECT_STATE.md`, decisions to `DECISIONS.md`,
   failed approaches to `LESSONS.md`. Everything else stays in the plan files.
2. Record test and build results exactly as observed. Mark anything not
   physically verified as such (implemented / tested / experimental /
   conceptual).

## Entry formats (append, newest at the bottom, one entry ≤ 6 lines)

```
## D-YYYYMMDD-n: <decision>
Context: <why it came up>  Decision: <what>  Rejected: <alternatives and why>
Status: active | superseded by D-...   Refs: <files, PR, plan>
```

```
## L-YYYYMMDD-n: <what went wrong>
Tried: <approach>  Failed because: <root cause>  Instead: <what works / open>
Refs: <files, error text>
```

Never store secrets, camera frames, landmarks, biometric data or personal data
in any of these files.
