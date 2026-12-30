# Design: brute partial RSI on a Freehand-style harness

## Question

Can a model make its own shell-agent harness more efficient by editing a small set of files, keeping only edits that pass a fixed dev gate? Do those gains carry over to tasks the editor did not see? This is a narrow harness-level experiment inspired by Freehand (arXiv 2612.02442), not a claim about autonomous model self-improvement.

## Harness and mutable surface

- `freehand.py` exposes one tool, `bash(command, timeout_s?)`, with a default and a maximum timeout. It reloads `transcript.json` after each tool call and adopts a valid edited message list. If the edit removed the matching tool call, the result is appended as a user message. The meter reports turn, context, tokens, cost, and elapsed time; it does not offer advice.
- `gens/gen-0` explains the mechanics without prescribing a workflow. Evolved generations may add workflow advice. The only editable files are `prompt.md`, `notes.md` (appended if nonempty), and `knobs.json` (`max_turns`, `default_timeout_s`, `max_timeout_s`, `max_output_chars`). Code, tasks, and checkers are outside this surface.
- Use explicit `--sandbox bwrap`: it mounts `/usr` and `/etc` read-only, with writable `/work` and private `/tmp`; it clears the environment, omits the host home, and unshares network and PID namespaces. The sandbox isolates the tool, not the provider client or harness process. `--sandbox none` is a plain subprocess for trusted debugging only, not isolation. If the mode is unspecified and `bwrap` is unavailable, the default can fall back to `none`.

## Selection and measurement

1. Evaluate gen-0 on 16 dev tasks. `tasks.py` defines deterministic checkers; `selftest.py` verifies that each checker rejects the unsolved state and accepts its reference solution.
2. `rsi.py` runs the incumbent as a meta-agent with roomier tool limits. It gets a copy of the three files, a report with dev instructions, outcomes and usage, and transcripts for the three most token-expensive dev tasks. It does not get holdout results.
3. Reject byte-identical candidates (`rejected-noop`) before any evaluation. Reject invalid candidates (`rejected-invalid`): the meta instructions ask for at most 400 prompt words, while the validator enforces a nonempty prompt of at most 600 words and checks knob names and ranges.
4. On dev, keep the candidate if mean pass rate rises, or ties with at least 5% fewer median total tokens (prompt + completion) than the incumbent. Otherwise log `rejected-no-gain` and keep the incumbent. After all attempts, compare it to gen-0 on 15 holdout tasks; holdout does not feed back into selection.

`evals.py` uses two passes by default, with fresh sandboxes and parallel workers within each pass. It reports mean pass rate, median split token total (cast to an integer), raw repeat totals, and per-task pass rate. Cost is the mean across passes using the provider's list prices for uncached prompt, cached prompt, and completion tokens, not a bill. Editor usage and verification are search overhead, separate from the cost of running the selected harness later.

Single passes are noisy even at `temperature: 0` (`HARNESS_TEMPERATURE` overrides that client default): identical gen-0 dev runs at 16/16 used 119,389 vs 122,899 tokens. Repetition reduces sensitivity to one draw, but does not make a 5% threshold a statistical confidence criterion. In an earlier single-pass trial, an identical candidate was accepted on an apparent 11.7% token saving. With two passes the apparent saving was only 2.6% (117,244 to 114,237 tokens), below the 5% threshold. The no-op guard prevents an identical candidate from competing on noise alone.

## Evidence and limits

[README.md](../README.md) records the run `rsi-20261230-060104`, all three accept decisions, the exact winner, the baseline's missing-header holdout failure, and search overhead. Historical metadata says `default`; the code default is `deepseek/deepseek-v4.1-flash-1214`, but the label alone does not establish what was resolved. New summaries report the resolved request model. Historical reports lack meta `finish_reasons` and task `truncated`; new runs record both, with `truncated` meaning the provider returned `length` on any repeat, not that Bash output was clipped. The completion budget was raised from 4,096 to 8,192 after earlier meta turns exhausted it while thinking; the higher cap is not a guarantee against truncation.

The dev score was already saturated, so the gate selected for efficiency. The editor sees dev tasks and can tune to them; holdout checks transfer within this suite, not to unrelated tasks or models. Two passes and one holdout failure do not establish a reliable accuracy advantage. The experiment varies prompt, notes and knobs together; it does not isolate why token usage fell. It changes neither model weights nor the scoring code, and the sandbox is not a hardened evaluation platform.
