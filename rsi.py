#!/usr/bin/env python3
"""Brute partial RSI loop around a Freehand-style harness.

generation 0 is a fixed baseline harness. At each step the harness itself runs a
meta-task in which it edits prompt.md / notes.md / knobs.json based on the dev
suite results, then a verification gate evaluates the candidate on the same dev
suite and keeps the edit only if the score rises, or ties with at least 5% fewer
median total tokens (median over repeats). Holdout tasks are never shown to the
meta-agent; they are evaluated at the end to check whether dev gains transfer.

Usage:
  python3 rsi.py run --generations 3 --workers 4 [--model MODEL] [--out runs]
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import evals
import llm
import tasks
from freehand import Harness

HERE = Path(__file__).resolve().parent
TEMPLATE_GENS = HERE / "gens"

META_TASK = """\
This directory contains a harness for a shell agent and its dev results.

Edit only these files in place:
- current/prompt.md: system prompt (at most 400 words).
- current/notes.md: notes appended to the system prompt (may be empty).
- current/knobs.json: max_turns, default_timeout_s, max_timeout_s, max_output_chars.

Read-only:
- report.json: dev scores, task instructions, outcomes, turns, and token counts.
- transcripts/*.json: full conversations for the most token-expensive tasks.

Do not explore beyond the listed files. Make your first edit after at most 10 bash calls.
Each task runs in a fresh directory with one bash tool and an editable transcript.json.
Every word of prompt.md and notes.md is re-sent on every turn of every task. Keep both minimal.

The verification gate re-runs the same dev suite and keeps your edit only if the score improves
or stays the same with at least 5% fewer median total tokens (prompt + completion).
When your edits are saved, reply with one short sentence and no tool call."""


def _copy_gen(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("prompt.md", "notes.md", "knobs.json"):
        if (src / name).is_file():
            shutil.copy2(src / name, dst / name)
    return dst


def _validate_gen(gen_dir: Path) -> tuple[bool, str]:
    pf = gen_dir / "prompt.md"
    if not pf.is_file():
        return False, "prompt.md missing"
    words = len(pf.read_text(encoding="utf-8").split())
    if words == 0:
        return False, "prompt.md empty"
    if words > 600:
        return False, f"prompt.md too long ({words} words, cap 600)"
    kp = gen_dir / "knobs.json"
    if kp.is_file():
        try:
            k = json.loads(kp.read_text(encoding="utf-8"))
        except Exception as e:
            return False, f"knobs.json invalid: {e}"
        if not isinstance(k, dict):
            return False, "knobs.json is not an object"
        lim = {"max_turns": (1, 40), "default_timeout_s": (1, 300), "max_timeout_s": (1, 600),
               "max_output_chars": (500, 40000)}
        for key, v in k.items():
            if key not in lim:
                return False, f"unknown knob {key!r}"
            if not isinstance(v, (int, float)) or not (lim[key][0] <= v <= lim[key][1]):
                return False, f"knob {key}={v!r} out of range {lim[key]}"
    return True, f"ok ({words} words)"


def _diff(a: Path, b: Path) -> str:
    la = (a.read_text(encoding="utf-8") if a.is_file() else "").splitlines(keepends=True)
    lb = (b.read_text(encoding="utf-8") if b.is_file() else "").splitlines(keepends=True)
    return "".join(difflib.unified_diff(la, lb, fromfile=str(a.name), tofile=str(b.name), n=1))


def _gen_snapshot(d: dict) -> dict:
    out = {k: d.get(k) for k in ("score", "scores", "passed", "total", "tokens", "token_totals",
                                 "prompt_tokens", "completion_tokens", "cached_tokens", "cost_usd",
                                 "elapsed_s", "repeats")}
    out["tasks"] = [{"id": t["id"], "passed": t["passed"], "pass_rate": t.get("pass_rate"),
                     "turns": t["turns"], "truncated": t.get("truncated", False),
                     "detail": str(t["detail"])[:200]} for t in d["tasks"]]
    return out


def run(generations: int, workers: int, model: str | None, out: Path, sandbox_mode: str | None = None,
        repeats: int = 2) -> dict:
    # Mirror llm.resolve model precedence without resolving credentials for reporting.
    effective_model = model or os.environ.get("HARNESS_MODEL") or llm.DEFAULT_MODEL
    stamp = time.strftime("%Y%m%d-%H%M%S")
    root = out / f"rsi-{stamp}"
    gens = root / "gens"
    gens.mkdir(parents=True, exist_ok=True)
    _copy_gen(TEMPLATE_GENS / "gen-0", gens / "gen-0")

    history: list[dict] = []

    print(f"== gen 0 (baseline) on dev, {repeats} repeats ==", flush=True)
    base_eval = evals.evaluate_repeated(gens / "gen-0", "dev", root / "eval" / "gen-0-dev",
                                        repeats=repeats, workers=workers, model=model,
                                        sandbox_mode=sandbox_mode, meter_out=True)
    best = {"gen": 0, "dev": base_eval}
    history.append({"generation": 0, "status": "baseline", "attempt": None,
                    "dev": _gen_snapshot(base_eval), "holdout": None, "id": "gen-0"})
    (root / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")

    for g in range(1, generations + 1):
        best_dir = gens / f"gen-{best['gen']}"
        meta = root / f"meta-{g}"
        meta.mkdir(parents=True, exist_ok=True)
        _copy_gen(best_dir, meta / "current")

        report = {
            "suite": "dev",
            "score": best["dev"]["score"],
            "passed": best["dev"]["passed"],
            "total": best["dev"]["total"],
            "median_total_tokens": best["dev"]["tokens"],
            "token_totals_by_repeat": best["dev"]["token_totals"],
            "tasks": [{
                "id": t["id"],
                "instruction": tasks.BY_ID[t["id"]].prompt,
                "passed": t["passed"],
                "pass_rate": t.get("pass_rate"),
                "detail": t["detail"],
                "turns": t["turns"],
                "prompt_tokens": t["prompt_tokens"],
                "completion_tokens": t["completion_tokens"],
                "commands": t["commands"],
            } for t in best["dev"]["tasks"]],
        }
        (meta / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

        # show the editor the full conversations of the three most token-expensive tasks
        tdir = meta / "transcripts"
        tdir.mkdir(exist_ok=True)
        for t in sorted(best["dev"]["tasks"], key=lambda t: -(t["prompt_tokens"] + t["completion_tokens"]))[:3]:
            src = Path(t["sandbox"]) / "transcript.json"
            if src.is_file():
                shutil.copy2(src, tdir / f"{t['id']}.json")

        # the meta run uses the best harness prompt, with roomier fixed knobs for editing
        mh = meta / "harness"
        _copy_gen(best_dir, mh)
        k = json.loads((best_dir / "knobs.json").read_text(encoding="utf-8")) if (best_dir / "knobs.json").is_file() else {}
        k.update({"max_turns": max(int(k.get("max_turns", 25)), 16), "default_timeout_s": 60,
                  "max_timeout_s": 300, "max_output_chars": 8000})
        (mh / "knobs.json").write_text(json.dumps(k, indent=1), encoding="utf-8")

        print(f"== gen {g}: meta-agent edits copy of gen-{best['gen']} ==", flush=True)
        t0 = time.time()
        meta_err = None
        try:
            mst = Harness(mh, meta, model=model, sandbox_mode=sandbox_mode).run(META_TASK, meter_out=True)
        except Exception as e:
            mst = {"turns": 0, "commands": [], "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": None}
            meta_err = f"{type(e).__name__}: {e}"
        meta_snap = {
            "turns": mst["turns"],
            "commands": len(mst.get("commands", [])),
            "prompt_tokens": mst["prompt_tokens"],
            "completion_tokens": mst["completion_tokens"],
            "cost_usd": mst.get("cost_usd"),
            "finish_reasons": mst.get("finish_reasons") or [],
            "elapsed_s": round(time.time() - t0, 1),
            "error": meta_err,
        }

        cand = gens / f"gen-{g}"
        _copy_gen(meta / "current", cand)
        identical = all(
            (best_dir / name).is_file() == (cand / name).is_file()
            and (not (best_dir / name).is_file() or (best_dir / name).read_bytes() == (cand / name).read_bytes())
            for name in ("prompt.md", "notes.md", "knobs.json")
        )
        if identical:
            print(f"  candidate rejected: meta-agent made no edits (finish_reasons={mst.get('finish_reasons')})", flush=True)
            history.append({"generation": g, "status": "rejected-noop", "attempt": g, "id": cand.name,
                            "meta": meta_snap, "dev": None, "holdout": None})
            (root / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
            continue
        ok, why = _validate_gen(cand)
        if not ok:
            print(f"  candidate rejected before eval: {why}", flush=True)
            history.append({"generation": g, "status": "rejected-invalid", "attempt": g,
                            "id": cand.name, "reason": why, "meta": meta_snap, "dev": None, "holdout": None})
            (root / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
            continue

        print(f"== gen {g}: verification gate on dev, {repeats} repeats ({why}) ==", flush=True)
        cand_eval = evals.evaluate_repeated(cand, "dev", root / "eval" / f"gen-{g}-dev",
                                            repeats=repeats, workers=workers, model=model,
                                            sandbox_mode=sandbox_mode, meter_out=True)
        cur_tokens = best["dev"]["tokens"]
        new_tokens = cand_eval["tokens"]
        accept = (cand_eval["score"] > best["dev"]["score"] + 1e-9
                  or (cand_eval["score"] >= best["dev"]["score"] - 1e-9 and new_tokens <= cur_tokens * 0.95))
        status = "accepted" if accept else "rejected-no-gain"
        diff = (_diff(best_dir / "prompt.md", cand / "prompt.md")
                + _diff(best_dir / "notes.md", cand / "notes.md")
                + _diff(best_dir / "knobs.json", cand / "knobs.json"))
        (root / f"diff-gen-{g}.patch").write_text(diff, encoding="utf-8")
        print(f"  {status}: dev {best['dev']['score']:.3f} -> {cand_eval['score']:.3f}, "
              f"median tokens {cur_tokens} -> {new_tokens} "
              f"({cand_eval['token_totals']})", flush=True)
        history.append({"generation": g, "status": status, "attempt": g, "id": cand.name,
                        "meta": meta_snap, "dev": _gen_snapshot(cand_eval), "holdout": None,
                        "tokens_before": cur_tokens, "tokens_after": new_tokens})
        if accept:
            best = {"gen": g, "dev": cand_eval}
        (root / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")

    print(f"== holdout evaluation (never seen by the meta-agent), {repeats} repeats ==", flush=True)
    hold_best = evals.evaluate_repeated(gens / f"gen-{best['gen']}", "holdout", root / "eval" / "holdout-best",
                                        repeats=repeats, workers=workers, model=model,
                                        sandbox_mode=sandbox_mode, meter_out=True)
    if best["gen"] == 0:
        hold_base = hold_best
    else:
        hold_base = evals.evaluate_repeated(gens / "gen-0", "holdout", root / "eval" / "holdout-gen-0",
                                            repeats=repeats, workers=workers, model=model,
                                            sandbox_mode=sandbox_mode, meter_out=True)

    summary = {
        "root": str(root),
        "model": effective_model,
        "generations_requested": generations,
        "best_gen": best["gen"],
        "dev_baseline": _gen_snapshot(base_eval),
        "dev_best": _gen_snapshot(best["dev"]),
        "holdout_baseline": _gen_snapshot(hold_base),
        "holdout_best": _gen_snapshot(hold_best),
        "history": history,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    _write_report(root, summary)
    print(f"\nReport: {root / 'report.md'}", flush=True)
    return summary


def _score_tokens(d: dict) -> tuple[str, str, str]:
    cost = "n/a" if d.get("cost_usd") is None else f"${d['cost_usd']:.4f}"
    scores = d.get("scores")
    if scores and len(set(scores)) > 1:
        score = f"{d['score']:.3f} {scores}"
    else:
        score = f"{d['score']:.3f} ({d['passed']}/{d['total']})"
    toks = f"{d['tokens']:,}"
    if d.get("token_totals") and len(set(d["token_totals"])) > 1:
        toks += f" {d['token_totals']}"
    return score, toks, cost


def _write_report(root: Path, s: dict) -> None:
    lines = [
        f"# Harness RSI run {root.name}",
        "",
        f"- model: `{s['model']}`",
        f"- generations requested: {s['generations_requested']}",
        f"- best accepted generation: gen-{s['best_gen']}",
        "",
        "| gen | status | dev score | dev tokens (median, repeats) | dev cost | meta turns | meta tokens |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for h in s["history"]:
        d = h.get("dev")
        m = h.get("meta") or {}
        mt = m.get("prompt_tokens", 0) + m.get("completion_tokens", 0)
        if d:
            score, toks, cost = _score_tokens(d)
            label = f"gen-{h['id'].split('-')[-1]} (attempt {h['attempt']})"
            lines.append(f"| {label} | {h['status']} | {score} | {toks} | {cost} | {m.get('turns', '-')} | {mt:,} |")
        else:
            lines.append(f"| {h['id']} | {h['status']} | n/a | n/a | n/a | {m.get('turns', '-')} | {mt:,} |")

    def row(label, d):
        score, toks, cost = _score_tokens(d)
        return f"| {label} | {score} | {toks} | {cost} |"

    lines += [
        "",
        "## Holdout (not shown to the meta-agent)",
        "",
        "| harness | score | tokens (median, repeats) | cost |",
        "| --- | --- | --- | --- |",
        row("gen-0 baseline", s["holdout_baseline"]),
        row(f"gen-{s['best_gen']} best", s["holdout_best"]),
        "",
        "## Dev best vs baseline",
        "",
        "| harness | score | tokens (median, repeats) | cost |",
        "| --- | --- | --- | --- |",
        row("gen-0 baseline", s["dev_baseline"]),
        row(f"gen-{s['best_gen']} best", s["dev_best"]),
        "",
        "Dev per-task details and meta finish reasons are in `history.json`; `summary.json` also",
        "includes holdout per-task details. Evaluated candidate diffs are in `diff-gen-*.patch`.",
        "Sandboxes (transcripts included) are under `eval/gen-<g>-dev/pass-<r>/<task>/` for dev and",
        "`eval/holdout-best/pass-<r>/<task>/` for holdout. If the best is not gen-0, baseline",
        "holdout sandboxes are under `eval/holdout-gen-0/pass-<r>/<task>/` instead of reusing holdout-best.",
        "",
    ]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the RSI loop")
    r.add_argument("--generations", type=int, default=3)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--repeats", type=int, default=2, help="eval passes per split (median tokens, mean score)")
    r.add_argument("--model", default=None)
    r.add_argument("--out", type=Path, default=HERE / "runs")
    r.add_argument("--sandbox", choices=["bwrap", "none"], default=None)
    r.add_argument("--eval", nargs="?", const="dev", choices=["dev", "holdout"],
                   help="only evaluate an existing gen dir on a split")
    r.add_argument("--gen-dir", type=Path, default=HERE / "gens" / "gen-0")
    r.add_argument("--tag", default=None)
    a = ap.parse_args()
    if a.cmd == "run":
        if a.eval:
            stamp = a.tag or time.strftime("%Y%m%d-%H%M%S")
            out = evals.evaluate_repeated(a.gen_dir, a.eval, a.out / f"eval-{stamp}", repeats=a.repeats,
                                          workers=a.workers, model=a.model, sandbox_mode=a.sandbox,
                                          meter_out=True)
            keys = ("split", "repeats", "score", "scores", "passed", "total", "tokens", "token_totals",
                    "prompt_tokens", "completion_tokens", "cost_usd", "elapsed_s")
            print(json.dumps({k: out[k] for k in keys}, indent=1))
            return 0
        run(a.generations, a.workers, a.model, a.out, a.sandbox, a.repeats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
