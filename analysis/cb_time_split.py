"""Where a CooperBench task's time goes, per setup (user, 2026-12-15): model calls, tools (commands, test runs) and
waiting for claims, on the dedicated-server scale that analysis/cb_ladder.py's times use.

    python analysis/cb_time_split.py --load      # the load experiment (ld01-ld05, cpl{,4,6}_{heavy,medium,sep})

Per task:
- task_min: the task's time as in cb_ladder.py (single, L7: working time with each model call at its dedicated-server
  latency; concurrent teams: the simulated clock's first start to last stop)
- summed over the agents: model_min (dedicated-server latency of every call), tool_min (the rest of each agent's working
  time, waiting excluded: commands, test runs, edits, the log's tools), wait_min (wal_wait)
- concurrent teams: the same three for the agent that finished last (crit_*), which sets the task's time
- bash: commands run; tests: those that run tests (cooperbench_team.is_test); s_per_bash: tool seconds per command,
  over all the cell's tasks; tests_refused: test commands refused while holding claims (--release-before-tests)
A tool call's time is its real duration, so it grows when the node is busy (a job runs three tasks at once, and a team
of 6 runs up to 18 agents' commands on the node's 16 cores): s_per_bash shows whether teams' commands ran slower.
Only ids and numbers are read and printed (CooperBench's dataset license is unknown).
"""
import ast
import glob
import json
import os
import re
import shlex
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import vclock  # noqa: E402


def _load_is_test():
    """cooperbench_team.is_test without importing cooperbench_team (it needs CooperBench, which lives in /scratch)."""
    src = (ROOT / "cooperbench_team.py").read_text()
    keep = [n for n in ast.parse(src).body
            if (isinstance(n, ast.FunctionDef) and n.name == "is_test")
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in ("_SEP", "_WRAPPERS", "_RUNNERS") for t in n.targets))]
    ns = {"re": re, "shlex": shlex, "os": os}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "cooperbench_team.py", "exec"), ns)
    return ns["is_test"]


is_test = _load_is_test()
INFRA = ("error: CalledProcessError: Command '['apptainer'", "error: RuntimeError: building ")  # as in cb_ladder.py

LEAN = "fnx-ttl60-imp-coe-rot-slog"
SETUPS = {"single": "sas-et-rc-cpa128k", "single-seq": "sas-et-seq-rc-cpa128k", "L0": "agent-driven-none-rc-cpa128k-sim",
          "L6": f"agent-driven-none-L6-{LEAN}-rc-cpa128k-sim", "L7": f"agent-driven-none-L7-{LEAN}-rc-cpa128k",
          "L6fnxrel": "agent-driven-none-L6-fnx-ttl60-rel-imp-rc-cpa128k-sim",
          "L6srel": f"agent-driven-none-L6-{LEAN}-srel-rc-cpa128k-sim"}
TAGS = [f"ld{i:02d}" for i in range(1, 6)]
SUBSETS = [f"cpl{n}_{load}" for n in ("", "4", "6") for load in ("heavy", "medium", "sep")]
if "--tags" in sys.argv:
    TAGS = sys.argv[sys.argv.index("--tags") + 1].split(",")
if "--subsets" in sys.argv:
    SUBSETS = sys.argv[sys.argv.index("--subsets") + 1].split(",")
if "--setups" in sys.argv:
    SETUPS = {k: SETUPS[k] for k in sys.argv[sys.argv.index("--setups") + 1].split(",")}
LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None  # tasks per run (smoke test)


def results(kind, subset, tag):
    rows = {}
    for d in sorted(glob.glob(str(ROOT / "runs" / f"*-{kind}-cooperbench-{subset}-gpt-oss-120b-{tag}"))):
        res = Path(d, "results.jsonl")
        for line in (open(res) if res.exists() else []):
            r = json.loads(line)
            if r["id"] not in rows or not str(r["stop"]).startswith(INFRA):
                rows[r["id"]] = (Path(d), r)
    return [(d, r) for d, r in rows.values() if not str(r["stop"]).startswith(INFRA)]


def model_v(agent, toks):
    lat = vclock.Latency()
    return sum(lat(agent, p, c) for p, c in toks)


def single_task(d, r):
    tr = json.load(open(d / "traces" / f"{r['id']}.json"))
    msgs = tr if isinstance(tr, list) else tr.get("messages", [])
    cmds = []
    for m in msgs:
        for c in (m.get("tool_calls") or []) if isinstance(m, dict) else []:
            f = c.get("function", {})
            if f.get("name") == "execute_bash":
                try:
                    cmds.append(json.loads(f.get("arguments") or "{}").get("command", ""))
                except (ValueError, AttributeError):
                    cmds.append("")
    real = sum(r.get("call_seconds") or []) or r.get("model_seconds") or 0  # as cb_ladder.dedicated
    mv = model_v("agent", r.get("call_tokens") or [])
    tool = max(0.0, r["work_seconds"] - real)
    return {"task_min": (tool + mv) / 60, "model_min": mv / 60, "tool_min": tool / 60, "wait_min": 0.0,
            "bash": len(cmds), "tests": sum(map(is_test, cmds)), "tests_refused": 0, "tool_s": tool}


def team_task(d, r):
    tr = json.load(open(d / "traces" / f"{r['id']}.json"))
    c, ev = r["comm"], tr["events"]
    sim = bool(c.get("sim_clock"))
    agents = sorted({e["agent"] for e in ev if e.get("agent")})
    toks, secs = tr.get("call_tokens") or {}, tr.get("call_seconds") or {}
    per = {}
    for a in agents:
        mine = [e for e in ev if e.get("agent") == a]
        start = next((e["t"] for e in mine if e["kind"] == "active"), mine[0]["t"])
        end = next((e["t"] for e in reversed(mine) if e["kind"] == "idle"), mine[-1]["t"])
        wait = sum(e.get("waited", 0) for e in mine if e["kind"] == "wal_wait")
        mv = model_v(a, toks.get(a, []))
        model_real = mv if sim else sum(secs.get(a, []))  # on the clock a call already took its dedicated latency
        per[a] = {"end": end, "model": mv, "wait": wait, "tool": max(0.0, (end - start) - model_real - wait)}
    cmds = [e.get("command", "") for e in ev if e["kind"] == "bash"]
    refused = sum(e["kind"] == "wal_refused" and e.get("rule") == "release_before_test" for e in ev)
    if sim:
        task_s = c.get("team_seconds", 0)
    else:  # agents one at a time (L7): working time with each call at its dedicated latency, as cb_ladder.dedicated
        task_s = c.get("team_seconds", 0) - sum(sum(v) for v in secs.values()) + sum(p["model"] for p in per.values())
    out = {"task_min": task_s / 60, "model_min": sum(p["model"] for p in per.values()) / 60,
           "tool_min": sum(p["tool"] for p in per.values()) / 60, "wait_min": sum(p["wait"] for p in per.values()) / 60,
           "bash": len(cmds), "tests": sum(map(is_test, cmds)), "tests_refused": refused,
           "tool_s": sum(p["tool"] for p in per.values())}
    if sim and per:
        last = max(per.values(), key=lambda p: p["end"])
        out.update({"crit_model_min": last["model"] / 60, "crit_tool_min": last["tool"] / 60,
                    "crit_wait_min": last["wait"] / 60})
    return out


def main():
    table = {}
    cols = ["task_min", "model_min", "tool_min", "wait_min", "crit_model_min", "crit_tool_min", "crit_wait_min",
            "bash", "tests", "tests_refused"]
    for subset in SUBSETS:
        for setup, kind in SETUPS.items():
            rows = []
            for tag in TAGS:
                for d, r in results(kind, subset, tag)[:LIMIT]:
                    try:
                        rows.append(team_task(d, r) if r.get("comm") else single_task(d, r))
                    except (OSError, KeyError, ValueError) as e:
                        print(f"skip {subset} {setup} {tag} {r['id'][:40]}: {type(e).__name__} {e}"[:200], file=sys.stderr)
            if not rows:
                continue
            row = {"tasks": len(rows)}
            for k in cols:
                vals = [x[k] for x in rows if k in x]
                if vals:
                    row[k] = round(st.mean(vals), 2)
            bash = sum(x["bash"] for x in rows)
            row["s_per_bash"] = round(sum(x["tool_s"] for x in rows) / bash, 1) if bash else None
            row["task_min_median"] = round(st.median(x["task_min"] for x in rows), 2)
            table[f"{subset} {setup}"] = row
            print(f"{subset:12s} {setup:10s} " + " ".join(f"{k}={row.get(k)}" for k in ["tasks", "task_min", "task_min_median"] + cols + ["s_per_bash"]), flush=True)
    if LIMIT is None:
        json.dump(table, open(ROOT / "analysis" / "cb_time_split.json", "w"), indent=1)


if __name__ == "__main__":
    main()
