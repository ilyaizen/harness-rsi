# harness-rsi

Brute-partial-RSI experiment: a Freehand-style minimal agent harness (one bash tool, self-managed
`transcript.json`, one cost meter line per turn) whose prompt/notes/knobs are edited by the model
itself across generations, with a verification gate on a 16-task dev suite and a 15-task holdout.
The experiment is complete: artifacts in `runs/rsi-20261230-060104/` (gitignored) are preserved.
Do not rerun it.

## Commands

```bash
python3 selftest.py                     # prove every checker rejects empty state + accepts reference solution
python3 rsi.py run --generations 3 --workers 4          # full loop (repeats default 2), writes runs/rsi-<stamp>/
python3 rsi.py run --eval dev --gen-dir gens/gen-0      # evaluate one generation on one split (add --sandbox bwrap)
```

Credentials: `HARNESS_BASE_URL` / `HARNESS_API_KEY` / `HARNESS_MODEL`, else Hermes' local Nous
auth (`~/.hermes/auth.json`). Default model: `deepseek/deepseek-v4.1-flash-1214`.
Sandbox: `bwrap` isolates the bash tool: read-only `/usr` and `/etc`, writable `/work`, private
`/tmp` tmpfs, cleared environment (`PATH`, `HOME=/work`, `LANG` only), host home omitted, and
network and PID namespaces unshared. `--sandbox none` runs bash as a plain subprocess for
debugging only, with no isolation. If the mode is unspecified and `bwrap` is unavailable, the
default can fall back to `none`.

## Layout

- `gens/gen-0/` — baseline harness (`prompt.md`, `notes.md`, `knobs.json`); the mutable surface.
- `freehand.py` — the harness loop. `evals.py` — split evaluation. `rsi.py` — outer loop.
- `tasks.py` — task suite (dev + holdout) with deterministic checkers. `selftest.py` — suite check.
- `docs_internal/design.md` — rationale, threats to validity, what the experiment does not claim.
- `runs/` — outputs (gitignored except the committed summary in `runs/COMMITTED.md` if present).
- `README.md` — reproducible results for the completed run and how to reconstruct the winner.

## Conventions

- Python 3 stdlib only; no pip installs.
- Checkers never trust sandbox inputs; expected values are recomputed from the generators.
- Checkers ignore `transcript.json` (the harness memory file) in the sandbox.
- Do not call the Nous OAuth refresh endpoint from this project: refresh tokens are single-use
  and Hermes owns them. If the token expires mid-run, wait for the next session turn or relogin.
- Keep the mutable surface to the three generation files; never let the meta-agent edit tasks or
  checkers.

## Results

Completed run `runs/rsi-20261230-060104/`: all three generations accepted and every dev evaluation
scored 16/16. Dev median tokens went 99,766 (gen-0) -> 54,692 (gen-1) -> 39,215 (gen-2) ->
37,039 (gen-3), a 62.9% reduction. Holdout: gen-0 14/15 and 15/15 at 73,177 median tokens; gen-3
15/15 twice at 34,289 (-53.1%). Editor overhead was 168,670 tokens. This shows transferable
harness efficiency at equal dev score, not general intelligence gains; there were only two
repeats and gen-3 narrowly cleared the 5% gate. See `README.md` and `docs_internal/design.md`.

## Active Failure Log

- `selftest.py` caught a wrong hard-coded expected value for sum-of-squares N=57 (63175 -> 63365).
  Fixed in `tasks.py`; reference solutions are the source of truth for checker arithmetic.
- `llm.py` pricing lookup needs `<base>/models` to include the model; otherwise the meter prints
  `cost=n/a` and summaries carry `cost_usd: null` rather than a fabricated number.
- Temperature zero is not determinism: identical gen-0 dev runs both scored 16/16 but used
  119,389 vs 122,899 tokens. Always use `--repeats 2` with medians; never report a gain from a
  single run.
- 4096-token truncation: with `max_tokens` 4096, thinking meta turns returned empty content and no
  tool call, which the loop treated as done and could silently make zero edits. Raised to 8192;
  meta `finish_reason` is now recorded and per-task `truncated` is set when any repeat returns
  `length`. Historical run metadata lacks both fields, so missing does not mean untruncated.
- Byte-identical no-op on noise: an earlier single-pass trial showed an identical candidate saving
  11.7% tokens; with two passes the same no-op was 2.6%, below the 5% gate. Byte-identical
  candidates are now rejected before evaluation (`rejected-noop`).
