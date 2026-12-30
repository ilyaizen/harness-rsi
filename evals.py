#!/usr/bin/env python3
"""Evaluate a harness generation on a task split, one fresh sandbox per task."""
from __future__ import annotations

import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import llm
import tasks
from freehand import Harness


def run_one(gen_dir: Path, task: tasks.Task, model: str | None, root: Path,
            sandbox_mode: str | None = None) -> dict:
    sb = root / task.id
    if sb.exists():
        shutil.rmtree(sb)
    sb.mkdir(parents=True)
    task.setup(sb)
    err = None
    try:
        h = Harness(gen_dir, sb, model=model, sandbox_mode=sandbox_mode)
        st = h.run(task.prompt, meter_out=False)
    except Exception as e:  # keep the eval moving; record the error
        err = f"{type(e).__name__}: {e}"
        st = {"turns": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
              "cost_usd": 0.0, "priced": True, "done": False, "commands": [], "elapsed_s": 0.0}
    try:
        passed, detail = task.check(sb)
    except Exception as e:
        passed, detail = False, f"checker error: {type(e).__name__}: {e}"
    return {
        "id": task.id,
        "passed": bool(passed),
        "detail": detail,
        "error": err,
        "turns": st["turns"],
        "done": st["done"],
        "prompt_tokens": st["prompt_tokens"],
        "completion_tokens": st["completion_tokens"],
        "cached_tokens": st["cached_tokens"],
        "cost_usd": st["cost_usd"] if st.get("priced", True) else None,
        "elapsed_s": round(st["elapsed_s"], 2),
        "commands": len(st.get("commands", [])),
        "sandbox": str(sb),
    }


def evaluate(gen_dir: str | Path, split: str, root: str | Path, workers: int = 4,
             model: str | None = None, sandbox_mode: str | None = None,
             meter_out: bool = False) -> dict:
    gen_dir = Path(gen_dir)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    suite = tasks.for_split(split)
    # warm the pricing cache before threads race on it
    try:
        base, key, mdl = llm.resolve(model=model)
        llm._pricing(base, key, mdl)
    except Exception:
        pass
    t0 = time.time()

    def job(task: tasks.Task) -> dict:
        res = run_one(gen_dir, task, model, root, sandbox_mode)
        if meter_out:
            mark = "PASS" if res["passed"] else "FAIL"
            print(f"  [{mark}] {res['id']} turns={res['turns']} tok_in={res['prompt_tokens']} "
                  f"tok_out={res['completion_tokens']} {res['elapsed_s']}s {res['detail'][:80]}", flush=True)
        return res

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        results = list(ex.map(job, suite))
    passed = sum(r["passed"] for r in results)
    priced = all(r["cost_usd"] is not None for r in results)
    return {
        "split": split,
        "gen_dir": str(gen_dir),
        "score": passed / len(results) if results else 0.0,
        "passed": passed,
        "total": len(results),
        "prompt_tokens": sum(r["prompt_tokens"] for r in results),
        "completion_tokens": sum(r["completion_tokens"] for r in results),
        "cached_tokens": sum(r["cached_tokens"] for r in results),
        "cost_usd": round(sum(r["cost_usd"] for r in results), 6) if priced else None,
        "elapsed_s": round(time.time() - t0, 1),
        "tasks": results,
    }
