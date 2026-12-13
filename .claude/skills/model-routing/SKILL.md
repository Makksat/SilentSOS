---
name: model-routing
description: Use when splitting SilentSOS work across subagents or deciding which model should do a step - before dispatching an Agent/subagent, before starting a broad search, a review, an architecture decision, or an implementation step. Maps each kind of step to silentsos-explorer (Haiku), silentsos-implementer (Sonnet) or silentsos-architect (Opus).
---

# Model routing for SilentSOS

The generic policy (cheapest tier that can do the step, escalate one tier only
after a concrete failure, short briefs, report which tier did what) is in the
user skill `model-cost-routing`; follow it. This skill only binds that policy to
this repository's agents. **When** to split work into subagents is decided by
`superpowers:subagent-driven-development` and
`superpowers:dispatching-parallel-agents`; this skill decides **which** agent.

## Agents (in `.claude/agents/`)

| Step | Agent | Model |
| --- | --- | --- |
| Where is X / what calls Y, list files, summarise one file, collect test output | `silentsos-explorer` | Haiku, read-only |
| Implement a decided change, write/fix vitest tests, refactor, run `npm test` / `npm run build` | `silentsos-implementer` | Sonnet |
| Architecture, gesture-timing / state-machine design, privacy review, review of a risky diff, debugging that failed once on Sonnet | `silentsos-architect` | Opus, read-only |
| Spec/plan review in superpowers' review loops | `silentsos-architect` for risky areas, otherwise the plugin's default reviewer | |

The main session runs `opusplan`: Opus while in plan mode, Sonnet when
executing. Don't spawn an Opus subagent for something the main session can
answer from what is already in context.

## Rules

1. Read-only sweeps over many files go to `silentsos-explorer`; ask for
   conclusions with `file:line`, not file dumps.
2. Anything touching `AGENTS.md` invariants (local-first, no landmark
   persistence, simulated dispatch, VLM never in the alert path, monotonic
   time) gets an architect review before it is accepted.
3. Escalate one tier only after a concrete failure, and say why in the brief.
   A third failure at any tier is an `anti-loop-guard` stop, not another
   escalation.
4. Briefs: goal, files, constraints from `AGENTS.md`, done-criteria, what to
   return. No conversation history.
5. In the final report, list which agent did each step.
