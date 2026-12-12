---
name: anti-loop-guard
description: Use when the same command, fix, install, search or tool call has failed twice, when about to retry something that already failed, when a hook message starts with [anti-loop-guard], or when work is circling without progress. Stops after three failed attempts and forces a change of approach.
---

# Anti-loop guard

Three failed attempts at the same goal means the approach is wrong, not unlucky.
This skill covers any kind of loop: commands, installs, tool errors, flaky
re-runs, repeated searches, rewriting the same edit. For a bug or failing test,
the method of finding the cause is `superpowers:systematic-debugging` (its
"3+ fixes failed: question the architecture" rule is the same rule applied to
code). This skill does not repeat it; it adds the stop, the ledger and the
handoff.

## What counts as one attempt

One attempt = one try at the same goal with the same idea. These are the
**same** attempt, not new ones:

- the same command with different flags, quoting, `sudo`, a retry or a sleep;
- re-running a test or build without changing anything it depends on;
- the same fix with a different variable name or a moved line;
- the same search with synonyms after two empty results.

## Rules

1. **Keep an attempt ledger** in your head or in `progress.md` if a
   planning-with-files plan is active: `#n — idea — result — why it failed`.
2. **Before attempt 2**, state what is different this time and why it should
   work. If nothing is different, don't run it.
3. **After attempt 3 fails: STOP.** Do not make attempt 4 of the same idea.
   - Write the ledger (3 lines).
   - Name the assumption all three shared. Check it with one cheap probe
     (read the real error, the real file, the docs, the version).
   - Choose one: a genuinely different approach; escalate one model tier
     (see `model-routing`); or ask the user with the ledger and one concrete
     question.
4. **Record it.** Add a short entry to `docs/project-memory/LESSONS.md`
   (see `project-memory`) so the next session does not repeat it.
5. **Hook message.** When `[anti-loop-guard]` appears next to a tool error,
   treat it as rule 3 even if you count fewer attempts yourself.

## Token hygiene while stuck

- Re-run only what failed, never the full suite, until a fix is in place.
- Don't re-read a large file you already read; grep the exact lines.
- Don't paste long logs back into context; take the first error and its cause.
- Delegate broad read-only searches to `silentsos-explorer` (Haiku).

## Red flags

"One more try", "maybe it was flaky", "let me just add a retry", a fourth
`npm install`, the same `old_string` failing to match three times. Each one
means: go to rule 3.
