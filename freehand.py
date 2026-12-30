#!/usr/bin/env python3
"""Freehand-style minimal agent harness.

- One tool: bash(command, timeout_s?). The model sets each command's timeout.
- Memory: transcript.json in the provider's native message format. The model may
  prune, condense or reorder it with bash; the harness re-reads it from disk
  after each tool call and adopts whatever valid message list it finds.
- Meter: one status line per turn (turn, context, tokens, cost, elapsed). No advice.

A generation directory holds the mutable harness surface:
  prompt.md    system prompt
  notes.md     optional notes appended to the system prompt
  knobs.json   max_turns, default_timeout_s, max_timeout_s, max_output_chars
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import llm

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a bash command in the working directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command to run."},
                "timeout_s": {"type": "integer", "description": "Timeout for this command, in seconds."},
            },
            "required": ["command"],
        },
    },
}

DEFAULTS = {"max_turns": 25, "default_timeout_s": 30, "max_timeout_s": 300, "max_output_chars": 8000}
ROLES = {"system", "user", "assistant", "tool"}
BWRAP = shutil.which("bwrap")
USR_MERGE_LINKS = ("/bin", "/lib", "/lib64", "/sbin")


def _usr_link_args() -> list[str]:
    """Derive /bin, /lib, /lib64, /sbin inside the sandbox from the host layout."""
    args: list[str] = []
    for link in USR_MERGE_LINKS:
        if not os.path.exists(link):
            continue
        real = os.path.realpath(link)
        if real.startswith("/usr/"):
            args += ["--symlink", real[1:], link]
        else:
            args += ["--ro-bind", real, link]
    return args


def _valid_transcript(text: str) -> list[dict] | None:
    try:
        v = json.loads(text)
    except Exception:
        return None
    if not isinstance(v, list) or not v:
        return None
    for m in v:
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            return None
        if not isinstance(m.get("content", ""), (str, type(None))):
            return None
    return v


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    return text[:head] + f"\n...[harness] {len(text) - limit} chars omitted...\n" + text[-tail:]


class Harness:
    def __init__(self, gen_dir: str | Path, sandbox_dir: str | Path, model: str | None = None,
                 sandbox_mode: str | None = None, max_output_chars: int | None = None):
        self.gen_dir = Path(gen_dir)
        self.sandbox = Path(sandbox_dir).resolve()
        self.model = model
        self.sandbox_mode = sandbox_mode or os.environ.get("HARNESS_SANDBOX") or ("bwrap" if BWRAP else "none")
        if self.sandbox_mode == "bwrap" and not BWRAP:
            raise RuntimeError("bwrap requested but not installed")
        knobs = DEFAULTS.copy()
        kp = self.gen_dir / "knobs.json"
        if kp.is_file():
            loaded = json.loads(kp.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                knobs.update(loaded)
        self.knobs = knobs
        self.max_output = int(max_output_chars or knobs["max_output_chars"])
        prompt = (self.gen_dir / "prompt.md").read_text(encoding="utf-8").strip()
        notes_p = self.gen_dir / "notes.md"
        notes = notes_p.read_text(encoding="utf-8").strip() if notes_p.is_file() else ""
        self.system = prompt + (f"\n\n{notes}" if notes else "")

    # ---------- sandboxed bash ----------

    def _argv(self, command: str) -> tuple[list[str], dict | None]:
        sb = str(self.sandbox)
        if self.sandbox_mode == "bwrap":
            argv = [
                BWRAP or "bwrap", "--die-with-parent", "--unshare-net", "--unshare-pid",
                "--ro-bind", "/usr", "/usr",
                *_usr_link_args(),
                "--ro-bind", "/etc", "/etc",
                "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                "--bind", sb, "/work", "--chdir", "/work",
                "--clearenv",
                "--setenv", "PATH", "/usr/bin:/bin",
                "--setenv", "HOME", "/work",
                "--setenv", "LANG", "C.UTF-8",
                "bash", "-c", command,
            ]
            return argv, None
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": sb,
            "LANG": "C.UTF-8",
        }
        return ["bash", "-c", command], env

    def bash(self, command: str, timeout_s: int | None = None) -> tuple[int, str]:
        if timeout_s is None:
            timeout_s = int(self.knobs["default_timeout_s"])
        timeout = int(min(max(timeout_s, 1), int(self.knobs["max_timeout_s"])))
        argv, env = self._argv(command)
        p = subprocess.Popen(
            argv,
            cwd=str(self.sandbox) if env is not None else None,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        try:
            out, _ = p.communicate(timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, _ = p.communicate()
            rc = 124
            out = (out or "") + f"\n[harness] command timed out after {timeout}s"
        return rc, _truncate(out or "", self.max_output)

    # ---------- transcript on disk ----------

    @staticmethod
    def _write(path: Path, msgs: list[dict]) -> None:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(msgs, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    @staticmethod
    def _read(path: Path) -> list[dict] | None:
        try:
            return _valid_transcript(path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            return None

    # ---------- loop ----------

    def run(self, task_text: str, meter_out: bool = True) -> dict:
        t0 = time.time()
        self.sandbox.mkdir(parents=True, exist_ok=True)
        tpath = self.sandbox / "transcript.json"
        transcript: list[dict] = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": task_text},
        ]
        self._write(tpath, transcript)
        stats = {
            "turns": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
            "cost_usd": 0.0, "priced": True, "done": False, "commands": [], "meter": [],
            "elapsed_s": 0.0, "finish_reasons": [],
        }
        max_turns = int(self.knobs["max_turns"])
        for turn in range(1, max_turns + 1):
            resp = llm.chat(transcript, tools=[BASH_TOOL], model=self.model)
            stats["finish_reasons"].append(resp.get("finish_reason"))
            u = resp["usage"]
            cost = resp["cost_usd"]
            stats["prompt_tokens"] += u["prompt"]
            stats["completion_tokens"] += u["completion"]
            stats["cached_tokens"] += u["cached"]
            if cost is None:
                stats["priced"] = False
            else:
                stats["cost_usd"] += cost
            msg = resp["message"]
            amsg: dict = {"role": "assistant", "content": msg.get("content") or ""}
            calls = []
            for i, tc in enumerate(msg.get("tool_calls") or []):
                fn = tc.get("function") or {}
                calls.append({
                    "id": tc.get("id") or f"call_{turn}_{i}",
                    "type": "function",
                    "function": {"name": fn.get("name", ""), "arguments": fn.get("arguments") or "{}"},
                })
            if calls:
                amsg["tool_calls"] = calls
            transcript = transcript + [amsg]
            self._write(tpath, transcript)
            stats["turns"] = turn
            stats["done"] = not calls
            if calls:
                for tc in calls:
                    try:
                        args = json.loads(tc["function"]["arguments"])
                        if not isinstance(args, dict):
                            args = {}
                    except Exception:
                        args = {}
                    name = tc["function"]["name"]
                    if name != "bash":
                        result = f"error: unknown tool '{name}'. Only 'bash' exists."
                    else:
                        cmd = str(args.get("command", ""))
                        timeout_s = args.get("timeout_s", self.knobs["default_timeout_s"])
                        try:
                            timeout_s = int(timeout_s)
                        except (TypeError, ValueError):
                            timeout_s = int(self.knobs["default_timeout_s"])
                        stats["commands"].append({"command": cmd, "timeout_s": timeout_s})
                        rc, out = self.bash(cmd, timeout_s)
                        result = f"exit_code={rc}\n{out}"
                    # the command may have rewritten transcript.json: adopt a valid edit
                    edited = self._read(tpath)
                    if edited is not None:
                        transcript = edited
                    tc_id = tc["id"]
                    called = any(
                        m.get("role") == "assistant"
                        and any(c.get("id") == tc_id for c in (m.get("tool_calls") or []))
                        for m in transcript
                    )
                    if called:
                        transcript.append({"role": "tool", "tool_call_id": tc_id, "content": result})
                    else:
                        transcript.append({"role": "user", "content": f"[bash result]\n{result}"})
                    self._write(tpath, transcript)
            elapsed = time.time() - t0
            cost_s = "n/a" if not stats["priced"] else f"${stats['cost_usd']:.5f}"
            line = (f"[meter] turn={turn} ctx={u['prompt']:,} in={u['prompt']:,} out={u['completion']:,} "
                    f"cost={cost_s} elapsed={elapsed:.1f}s")
            stats["meter"].append(line)
            if meter_out:
                print(line, flush=True)
            if stats["done"]:
                break
        stats["elapsed_s"] = time.time() - t0
        return stats
