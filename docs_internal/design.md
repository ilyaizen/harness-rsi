# Design: brute partial RSI on a Freehand-style harness

## Question

Given the Freehand result (arXiv 2612.02442: a ~200-word prompt and one `bash` tool beat
first-party harnesses at lower cost), can the same model improve that harness itself across
generations, keeping only edits that pass a verification gate on a task suite, and do the gains
transfer to tasks the editor never saw?

"Brute partial RSI": the loop is not a claim about autonomous self-improvement. It is a narrow,
measurable version of harness-level self-improvement (Lilian Weng, *Harness Engineering for
Self-Improvement*, 2026-07-04):
prompt -> notes -> knobs, verified by a fixed checker the editor cannot touch.

## Components

| file | role |
| --- | --- |
| `llm.py` | OpenAI-compatible chat client; credentials from env or Hermes' local Nous auth; per-model cost from `<base>/models` pricing (never guessed) |
| `freehand.py` | the harness: one `bash(command, timeout_s?)` tool, `transcript.json` memory the model may edit, one meter line per turn, no workflow advice |
| `tasks.py` | 16 dev + 15 holdout deterministic shell tasks; checkers recompute expected values from generators and ignore `transcript.json` |
| `evals.py` | evaluates a generation on a split, fresh sandbox per task, parallel workers |
| `rsi.py` | the outer loop: baseline -> meta-edit -> verification gate -> holdout |
| `selftest.py` | proves each checker rejects the empty sandbox and accepts a reference solution |

## Harness (Freehand-derived)

- **Tool:** exactly one function, `bash(command, timeout_s?)`. `timeout_s` defaults to
  `default_timeout_s` and is capped at `max_timeout_s`.
- **Memory:** the chat transcript is `transcript.json` in the working directory, in the provider's
  native message format. After every bash call the harness re-reads that file and adopts a valid
  message list (so the model can prune, condense, or reorder its own history). An edit that does
  not parse, or is not a list of messages with known roles, is dropped. If the edit removed the
  assistant message that carried the current tool call, the bash result is delivered as a user
  message instead of an orphaned tool message.
- **Meter:** one line per turn: turn index, context size, prompt/completion tokens, cumulative
  cost, elapsed seconds. No advice.
- **Prompt:** `gens/gen-0/prompt.md`, ~130 words, describes the loop and the tool and nothing else.
- **Sandbox:** `bwrap` with the whole filesystem read-only except the sandbox directory, a
  private `/tmp`, and no network. `~/.hermes/auth.json` and `~/.hermes/.env` are bound to
  `/dev/null` inside the sandbox, and the environment is cleared. With `--sandbox none` the
  command runs as a plain subprocess in the sandbox directory; that mode is for debugging only.

## The mutable surface

A generation is a directory with three files: `prompt.md`, `notes.md`, `knobs.json`
(`max_turns`, `default_timeout_s`, `max_timeout_s`, `max_output_chars`). Harness code, task
definitions, and checkers are outside the surface on purpose: the editor may change what the
agent is told and how the loop is parameterized, not how it is measured.

## RSI loop

1. Evaluate `gen-0` on the 16 dev tasks -> baseline score, tokens, cost.
2. Meta step: the current best harness runs a meta-task in a scratch directory containing
   `current/` (copy of the three files), `report.json` (each dev task's instruction, pass/fail,
   turns, tokens, and the total score), and `transcripts/` (the full `transcript.json` of the three
   most token-expensive dev tasks). It edits the three files with bash.
3. Validation: candidate must keep `prompt.md` non-empty and <= 600 words, and knobs in range.
4. Verification gate: evaluate the candidate on the same 16 dev tasks. Accept if score rises, or
   if it ties with at least 5% fewer total tokens (prompt + completion). Otherwise keep the current
   best and retry from it on the next generation.
5. Holdout: evaluate `gen-0` and the final accepted generation on 15 tasks the meta-agent never
   saw.

## What the objective actually is

The baseline `gen-0` passes the whole dev suite on the default model (deepseek-v4.1-flash-1214), so
the score axis is saturated and the gate in practice accepts efficiency edits: same 16/16, at least
5% fewer tokens. That is still harness self-improvement in the sense Freehand cares about (its
headline is +5.1 points at 45% lower cost), and the holdout split tests whether the tokens saved on
dev are also saved on unseen tasks without losing a task.

## What this can and cannot show

- **Gaming risk** (Lin et al. 2026, "harness update is not harness benefit"): the editor sees
  task instructions and pass/fail, so it can write task-specific tips. That is exactly what the
  holdout split measures. A dev gain that does not show up on holdout is memorization, and the
  report prints both.
- **Noise:** 16 dev tasks give score granularity of 1/16. One run per task means a single flip is
  not strong evidence. The accept rule is deliberately conservative (strictly higher, or a token
  cut at equal score); with 4 generations the loop is a demonstration that the mechanism works,
  not a statistical claim.
- **Cost accounting** uses the provider's list prices per token (prompt, cached prompt,
  completion), not a bill.
- **Sandbox** isolates the bash tool, not the harness process; the sandbox caveat in the Freehand
  paper stands: this is a local experiment, not a hardened evaluation platform.
- **Nothing here is a claim about RSI in the strong sense.** The model edits a prompt, notes, and
  knobs. It does not edit its weights, the task suite, or the checkers.
