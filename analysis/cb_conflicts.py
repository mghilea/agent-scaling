"""Code-level conflicts in CooperBench teams: what one agent's edits did to a teammate's, from every edit's exact text
(the agents' conversations) and the final patch. Team-vs-single runs (ow01-ow05: single, L6, L7) by default.

    python analysis/cb_conflicts.py [--tags ow01,...] [--setups single,L6,L7] [--ctx/--no-ctx]

Per task run:
- lost updates: edits by one agent whose added lines a teammate's later edit removed, and that the final code lacks
- touched a teammate's lines: edits whose replaced text includes lines a teammate had added (rewrites of their code,
  lost or not)
- stale edit failures: edits that failed (their `old` text no longer there) on a file a teammate edited last
- duplicate definitions: a function, class or method defined twice in one file of the final patch (def/class/func/fn/
  function/type names among its added lines); cross-agent: the two definitions were added by different agents
- duplicate lines: a substantial added line (12+ characters, not a comment) added twice to one file of the final patch
The single agent has no teammates: its duplicates are the floor of what this detection finds without any.
Edits are matched to the log's order through their events; a task whose edit outputs were trimmed from the
conversation is left out (counted). Only ids and numbers are printed (CooperBench's license is unknown).
"""
import glob
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1].split(",") if k in sys.argv else d  # noqa: E731
TAGS = arg("--tags", [f"ow0{i}" for i in range(1, 6)])
SETUPS = arg("--setups", ["single", "L6", "L7"])
CTX = "" if "--no-ctx" in sys.argv else "-ctx128k"
SUBSET = arg("--subset", ["flash"])[0]   # e.g. --subset sep or coup (separable / coupled pairs, runs sc01-sc05)
SIM = "--sim" in sys.argv   # the concurrent teams' runs ended in -sim (the simulated clock)
KIND = {"single": "sas-et-rc", "L0": "agent-driven-none-rc", **{f"L{i}": f"agent-driven-none-L{i}-rc" for i in range(1, 8)},
        "L6fn": "agent-driven-none-L6-fn-rc"}
INFRA = ("error: CalledProcessError: Command '['apptainer'", "error: RuntimeError: building ")
EDIT_TOOLS = ("write_file", "replace_in_file", "delete_file")
DEF = re.compile(r"^\s*(?:async\s+)?(?:def|class|func|fn|function|type|struct|interface)\s+(?:\([^)]*\)\s*)?([A-Za-z_][\w]*)")
DROPPED = "[This older tool output was removed"


def substantive(line, n=8):
    s = line.strip()
    return len(s) >= n and not s.startswith(("#", "//", "*", "/*"))


def args_of(tc):
    a = (tc.get("function") or {}).get("arguments") or "{}"
    try:
        return json.loads(a) if isinstance(a, str) else a
    except json.JSONDecodeError:
        return None


def applied_edits(messages):
    """An agent's edit tool calls that went through, in order: (tool, path, old, new); None if an output was trimmed."""
    outs = {m.get("tool_call_id"): str(m.get("content") or "") for m in messages if m.get("role") == "tool"}
    edits = []
    for m in messages:
        for tc in m.get("tool_calls") or [] if m.get("role") == "assistant" else []:
            name = (tc.get("function") or {}).get("name", "").split("<|")[0].strip()
            if name not in EDIT_TOOLS:
                continue
            out = outs.get(tc.get("id"), "")
            if out.startswith(DROPPED):
                return None
            if not out or out.startswith(("[error]", "[WAL]", "The team's time")):
                continue
            a = args_of(tc) or {}
            edits.append((name, str(a.get("path", "")), str(a.get("old", "")) if name == "replace_in_file" else "",
                          str(a.get("content", a.get("new", ""))) if name != "delete_file" else ""))
    return edits


def patch_added(patch):
    added, f = defaultdict(list), None
    for line in patch.splitlines():
        if line.startswith("+++ "):
            f = line[6:] if line.startswith("+++ b/") else line[4:]
        elif line.startswith("+") and f:
            added[f].append(line[1:])
    return added


def duplicates(added, origin=None):
    """(duplicate definitions, cross-agent ones, duplicate substantial lines) in the final patch's added lines."""
    defs = cross = lines = 0
    for f, ls in added.items():
        names = Counter(m.group(1) for line in ls if (m := DEF.match(line)))
        for name, k in names.items():
            if k > 1:
                defs += 1
                who = {a for (ff, ln), agents in (origin or {}).items() if ff.endswith(f) or f.endswith(ff)
                       for a in agents if DEF.match(ln) and DEF.match(ln).group(1) == name}
                cross += len(who) > 1
        c = Counter(line.strip() for line in ls if substantive(line, 12) and not DEF.match(line))
        lines += sum(1 for k in c.values() if k > 1)
    return defs, cross, lines


def team_task(d, r):
    tr = json.load(open(d / "traces" / f"{r['id']}.json"))
    per_agent = {a: applied_edits(ms) for a, ms in tr["conversations"].items()}
    if any(v is None for v in per_agent.values()):
        return None
    ok_events = [e for e in tr["events"] if e["kind"] == "edit" and str(e["ok"]) == "True"]
    queues = {a: list(v) for a, v in per_agent.items()}
    order = []
    for e in ok_events:  # the k-th successful edit event of an agent is its k-th applied edit
        q = queues.get(e["agent"])
        if not q:
            return None
        order.append((e["agent"], e["file"], *q.pop(0)))
    if any(queues.values()):
        return None
    pf = d / "patches" / f"{r['id']}.patch"
    added = patch_added(pf.read_text() if pf.exists() else "")
    final = {f: {ln.strip() for ln in ls} for f, ls in added.items()}
    owner = {}            # (file, line) -> agent who last added it
    origin = defaultdict(set)
    lost = touched = 0
    for agent, f, tool, path, old, new in order:
        new_lines = [ln for ln in new.splitlines() if substantive(ln)]
        old_lines = [ln for ln in old.splitlines() if substantive(ln)]
        if tool == "write_file":
            gone = [k for k in owner if k[0] == f and k[1].strip() not in {ln.strip() for ln in new_lines}]
            hit = [k for k in owner if k[0] == f]
        elif tool == "delete_file":
            gone = hit = [k for k in owner if k[0] == f]
        else:
            new_set = {ln.strip() for ln in new_lines}
            hit = [k for k in owner if k[0] == f and k[1].strip() in {ln.strip() for ln in old_lines}]
            gone = [k for k in hit if k[1].strip() not in new_set]
        by_mate_hit = [k for k in hit if owner[k] != agent]
        by_mate_gone = [k for k in gone if owner[k] != agent]
        touched += bool(by_mate_hit)
        fin = next((v for ff, v in final.items() if ff.endswith(f) or f.endswith(ff)), set())
        lost += bool([k for k in by_mate_gone if k[1].strip() not in fin])
        for k in gone:
            owner.pop(k, None)
        added_here = [ln for ln in new_lines if ln.strip() not in {o.strip() for o in old_lines}]
        for ln in added_here:
            owner[(f, ln)] = agent
            origin[(f, ln)].add(agent)
    stale = 0
    last = {}
    for e in tr["events"]:
        if e["kind"] != "edit":
            continue
        if str(e["ok"]) == "True":
            last[e["file"]] = e["agent"]
        else:
            stale += last.get(e["file"]) not in (None, e["agent"])
    defs, cross, dup_lines = duplicates(added, origin)
    return {"lost": lost, "touched": touched, "stale": stale, "dup_defs": defs, "cross_defs": cross, "dup_lines": dup_lines}


def single_task(d, r):
    pf = d / "patches" / f"{r['id']}.patch"
    defs, _, dup_lines = duplicates(patch_added(pf.read_text() if pf.exists() else ""))
    return {"dup_defs": defs, "dup_lines": dup_lines}


print(f"code-level conflicts per task run ({SUBSET}, runs {', '.join(TAGS)}); in brackets, the share of task runs with any")
cols = [("lost", "lost updates"), ("touched", "touched a teammate's lines"), ("stale", "stale edit failures"),
        ("dup_defs", "duplicate definitions"), ("cross_defs", "  of which by two agents"), ("dup_lines", "duplicate lines")]
for setup in SETUPS:
    stats, skipped = [], 0
    for tag in TAGS:
        for d in glob.glob(str(ROOT / "runs" / f"*-{KIND[setup]}{CTX}{'-sim' if SIM and setup in ('L0', 'L6', 'L6fn', 'L6s') else ''}-cooperbench-{SUBSET}-gpt-oss-120b-{tag}")):
            f = Path(d, "results.jsonl")
            for line in (open(f) if f.exists() else []):
                r = json.loads(line)
                if str(r["stop"]).startswith(INFRA):
                    continue
                s = (single_task if setup == "single" else team_task)(Path(d), r)
                if s is None:
                    skipped += 1
                else:
                    stats.append(s)
    if not stats:
        continue
    print(f"\n{setup}: {len(stats)} task runs" + (f" ({skipped} left out: edit outputs trimmed or unmatched)" if skipped else ""))
    for k, label in cols:
        if k in stats[0]:
            v = [s[k] for s in stats]
            print(f"  {label:28s} {st.mean(v):5.2f}  [{sum(x > 0 for x in v) / len(v):.0%}]")
