# harness-rsi

A small experiment in model-edited shell-agent harnesses. The no-workflow-advice baseline (`gens/gen-0`) gives the agent one `bash` tool, editable `transcript.json` memory, and a status-only meter. The model can change only `prompt.md`, `notes.md`, and `knobs.json`; the evolved harness adds workflow advice in text, not in the tool or meter.

## Reproduce

Use Linux with Bash, Python 3 (stdlib only), and working Bubblewrap (`bwrap`). Set `HARNESS_BASE_URL` and `HARNESS_API_KEY` for an OpenAI-compatible provider, or use existing Hermes Nous auth. Model precedence is `--model`, `HARNESS_MODEL`, then the code default `deepseek/deepseek-v4.1-flash-1214`. The historical report logged only `default`, not the resolved ID. The commands below pin the code default and temperature 0; the current client caps each completion at 8,192 tokens. Reruns can differ even at temperature 0.

```bash
python3 selftest.py
export HARNESS_TEMPERATURE=0
model=deepseek/deepseek-v4.1-flash-1214
python3 rsi.py run --generations 3 --workers 4 --repeats 2 --sandbox bwrap --model "$model"
```

To evaluate the exact winning generation without access to ignored `runs/` artifacts or rerunning the editor, run this in the same shell from the repo root:

```bash
winner=$(mktemp -d)
cat > "$winner/prompt.md" <<'PROMPT'
You are a shell agent. The task is in the user message; its files are in the working directory. Your only tool is bash(command, timeout_s?). transcript.json is this conversation (editable).

Use as few bash calls as possible: inspect, write and verify in one command (python3 heredoc), printing only a short summary, not full file contents. Do not re-check a result you already printed. When done, reply with one short sentence and no tool call.
PROMPT
: > "$winner/notes.md"
printf '%s' '{
 "max_turns": 15,
 "default_timeout_s": 60,
 "max_timeout_s": 300,
 "max_output_chars": 3000
}' > "$winner/knobs.json"

for split in dev holdout; do
  python3 rsi.py run --eval "$split" --gen-dir gens/gen-0 --tag "gen0-$split" --workers 4 --repeats 2 --sandbox bwrap --model "$model"
  python3 rsi.py run --eval "$split" --gen-dir "$winner" --tag "gen3-$split" --workers 4 --repeats 2 --sandbox bwrap --model "$model"
done
```

## Evidence: `runs/rsi-20261230-060104`

The gate accepts a higher mean dev pass rate, or a tie with at least 5% fewer median prompt + completion tokens than the incumbent. It skips byte-identical candidates before evaluation. Each row below is two fresh passes; cost is the mean per pass at provider list prices, not a bill.

| Dev generation | Decision vs incumbent | Passes | Tokens by pass → median | Cost/pass | Editor tokens |
| --- | --- | --- | ---: | ---: | ---: |
| gen-0 | Baseline | 16/16, 16/16 | 101,110 / 98,423 → 99,766 | $0.012148 | 0 |
| gen-1 | Accepted, −45.2% | 16/16, 16/16 | 56,248 / 53,136 → 54,692 | $0.006572 | 83,464 |
| gen-2 | Accepted, −28.3% | 16/16, 16/16 | 39,452 / 38,978 → 39,215 | $0.005181 | 57,867 |
| gen-3 | Accepted, −5.5% | 16/16, 16/16 | 37,453 / 36,625 → 37,039 | $0.004747 | 27,339 |

Gen-1 shortened the prompt, added advice to combine steps, lowered the turn/output caps, and raised the default timeout. Gen-2 made the one-command workflow explicit without changing knobs. Gen-3 moved that advice into the prompt, emptied notes, and cut the output cap to 3,000 characters. The final dev median was **62.9% lower** than baseline at the same score.

| Holdout harness | Passes (mean pass rate) | Tokens by pass → median | Cost/pass |
| --- | --- | ---: | ---: |
| gen-0 baseline | 14/15, 15/15 (96.7%) | 68,285 / 78,069 → 73,177 | $0.009271 |
| gen-3 winner | 15/15, 15/15 (100%) | 35,663 / 32,916 → 34,289 | $0.004051 |

The only holdout failure was gen-0 on its first pass: `h14_sqlite_status` omitted the `status,count,total` CSV header. Gen-3's holdout median used **53.1% fewer tokens**. Holdout was not shown to the editor and did not decide acceptance.

Search was not free: the three editor runs used **168,670 tokens** across 24 turns (~$0.01927, 156.7 s). All dev and holdout evaluations added **676,358 tokens** (~$0.08394), for **845,028 tokens** (~$0.10321) in total. Per-pass savings above exclude this search and verification overhead.

Sources: `report.md`, `summary.json`, `history.json`, and `diff-gen-*.patch` under the run directory. Historical records lack meta `finish_reasons` and per-task `truncated`; missing does not mean no truncation. New runs record those fields and report the resolved request model. This is one run on one model configuration, with two passes per split and a saturated dev score. Prompt and knobs changed together, so the run does not isolate causes, establish a general accuracy gain, or demonstrate model self-improvement. See [design and limitations](docs_internal/design.md).
