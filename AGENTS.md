# harness-rsi

Brute-partial-RSI experiment: a Freehand-style minimal agent harness (one bash tool, self-managed
`transcript.json`, one cost meter line per turn) whose prompt/notes/knobs are edited by the model
itself across generations, with a verification gate on a 12-task dev suite and a 6-task holdout.

## Commands

```bash
python3 selftest.py                     # prove every checker rejects empty state + accepts reference solution
python3 rsi.py run --generations 3 --workers 4          # full loop, writes runs/rsi-<stamp>/
python3 rsi.py run --eval dev --gen-dir gens/gen-0      # evaluate one generation on one split
```

Credentials: `HARNESS_BASE_URL` / `HARNESS_API_KEY` / `HARNESS_MODEL`, else Hermes' local Nous
auth (`~/.hermes/auth.json`). Default model: `deepseek/deepseek-v4.1-flash-1214`.
Sandbox: `bwrap` (read-only `/`, rw sandbox dir, no network, credentials masked). `--sandbox none`
runs bash as a plain subprocess for debugging.

## Layout

- `gens/gen-0/` — baseline harness (`prompt.md`, `notes.md`, `knobs.json`); the mutable surface.
- `freehand.py` — the harness loop. `evals.py` — split evaluation. `rsi.py` — outer loop.
- `tasks.py` — task suite (dev + holdout) with deterministic checkers. `selftest.py` — suite check.
- `docs_internal/design.md` — rationale, threats to validity, what the experiment does not claim.
- `runs/` — outputs (gitignored except the committed summary in `runs/COMMITTED.md` if present).

## Conventions

- Python 3 stdlib only; no pip installs.
- Checkers never trust sandbox inputs; expected values are recomputed from the generators.
- Checkers ignore `transcript.json` (the harness memory file) in the sandbox.
- Do not call the Nous OAuth refresh endpoint from this project: refresh tokens are single-use
  and Hermes owns them. If the token expires mid-run, wait for the next session turn or relogin.
- Keep the mutable surface to the three generation files; never let the meta-agent edit tasks or
  checkers.

## Active Failure Log

- `selftest.py` caught a wrong hard-coded expected value for sum-of-squares N=57 (63175 -> 63365).
  Fixed in `tasks.py`; reference solutions are the source of truth for checker arithmetic.
- `llm.py` pricing lookup needs `<base>/models` to include the model; otherwise the meter prints
  `cost=n/a` and summaries carry `cost_usd: null` rather than a fabricated number.
