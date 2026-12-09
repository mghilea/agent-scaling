"""Why features fail in team runs (user, 2026-12-08): their own agent's work, or the teammates'?

    $COOPERBENCH_PYTHON scripts/cb_failures.py [--workers 8] [RUN_DIR ...]   # default: the coupling runs (cp*, cu*)
    python3 scripts/cb_failures.py --summary [RUN_DIR ...]                    # the table, from what is scored so far

For each task a team failed, its agents' edits are replayed from the trace on a fresh copy of the repository: each edit
tool call's arguments (the conversation keeps them even when the context limit drops the tool's output), in the order
the edits happened (the trace's edit events; a call that the log refused, or that failed, made no edit). The replay must
give the run's own patch, else the task's failures are "unreplayable". Then for each feature the team failed:
  again  the run's patch scored again on the feature's tests: if it passes now the failure was flaky (left out)
  alone  the changes of the agent working on the feature, without its teammates', on a fresh copy, scored the same
         way. Each of its edits is carried over as the lines it changed (its replace_in_file calls often quote a
         teammate's lines as context, so they can't simply be run again on a copy without them): the changed lines go
         where the same neighbouring lines are; teammates' lines it removed aren't there to remove.
and the failure gets one category:
  no_edits     its agent changed nothing
  own          it fails alone too: its agent's own work
  entangled    it fails alone, but its agent rewrote lines a teammate wrote, so "alone" is only part of its work
  overwritten  it passes alone; teammates changed or removed lines its agent added
  combined     it passes alone and its agent's lines are all still there, but it fails with the teammates' changes
Single-agent runs: each failed feature is scored again too (flaky or own), so the rates compare.

Writes analysis/cb_failures.jsonl (ids, categories and counts only: the dataset's license is unknown, so no task
contents) and the failing test outputs to runs/cb_failures/ (not in git). Rerunning skips the tasks already done.
"""
import collections
import difflib
import glob
import json
import re
import subprocess
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "cb_failures.jsonl"
LOGS = ROOT / "runs" / "cb_failures"
DEFAULT = "runs/*-cooperbench-cpl*-gpt-oss-120b-c[pu]0[1-9]"
EDITS = ("write_file", "replace_in_file", "delete_file")
DROPPED = "[This older tool output was removed to keep the conversation within your context limit.]"  # agent.CONTEXT_DROPPED
CATEGORIES = ("flaky", "unreplayable", "no_edits", "entangled", "own", "overwritten", "combined", "error")


def kind_of(run):
    return re.match(r"\d{8}-\d{6}-(.+?)-cooperbench-", Path(run).name).group(1)


def setup_of(kind):
    if kind.startswith("sas"):
        return "single"
    m = re.search(r"none-(L\d+s?)(?:-(fnx|fn))?-rc", kind)
    return m.group(1) + (m.group(2) or "") if m else "L0" if "-none-rc" in kind else kind


def budget_of(kind):
    return "equal" if "-ctx" in kind else "per-agent" if "-cpa" in kind else "-"


def results(run):
    """The run's scored tasks (an infrastructure error is not a failure)."""
    path = Path(run) / "results.jsonl"
    rows = [json.loads(line) for line in open(path)] if path.exists() else []
    return [r for r in rows if r.get("features") and not r.get("eval_error")]


def edit_calls(conversation):
    """An agent's edit tool calls in order: {tool, args, result (None if its output was dropped)}."""
    told = {m.get("tool_call_id"): m.get("content") for m in conversation if m.get("role") == "tool"}
    calls = []
    for m in conversation:
        for tc in (m.get("tool_calls") or []) if m.get("role") == "assistant" else []:
            fn = tc.get("function") or {}
            if fn.get("name") not in EDITS:
                continue
            args = fn.get("arguments")
            try:
                args = args if isinstance(args, dict) else json.loads(args or "{}")
            except json.JSONDecodeError:
                args = None
            out = told.get(tc.get("id"))
            calls.append({"tool": fn["name"], "args": args, "result": None if out in (None, DROPPED) else str(out)})
    return calls


def apply(ws, call):
    a = call["args"]
    try:
        if call["tool"] == "write_file":
            return ws.write_file(a["path"], a["content"])
        if call["tool"] == "replace_in_file":
            return ws.replace_in_file(a["path"], a["old"], a["new"])
        return ws.delete_file(a["path"])
    except (KeyError, TypeError) as e:
        return f"[error] bad arguments: {e}"


def resolve(ws, call):
    try:
        return ws._resolve(call["args"]["path"])
    except (KeyError, TypeError):
        return None, None


def replay_team(cb, task, trace):
    """The team's edits on a fresh copy, in the order they happened: (workspace, {agent: its calls that made an edit},
    [{agent, rel, before, after}: each edit's file before and after it], problem or None). Each edit event is matched to
    its agent's next call of that tool whose output, replayed, is the event's; calls the log refused (their output says
    so) are skipped."""
    ws = cb.workspace(task)
    calls = {a: edit_calls(c) for a, c in trace["conversations"].items()}
    nxt, made, records = {a: 0 for a in calls}, {a: [] for a in calls}, []
    for e in sorted((e for e in trace["events"] if e["kind"] == "edit" and e["ok"]), key=lambda e: e["seq"]):
        a = e["agent"]
        for j in range(nxt.get(a, 0), len(calls.get(a, []))):
            c = calls[a][j]
            if c["tool"] != e["tool"] or c["args"] is None or (c["result"] is not None
                                                                and not c["result"].startswith(e["out"])):
                continue
            target, rel = resolve(ws, c)
            before = target.read_bytes() if target is not None and target.is_file() else None
            if apply(ws, c)[:300] == e["out"]:
                made[a].append(c)
                records.append({"agent": a, "rel": rel, "before": _text(before),
                                "after": target.read_text(errors="replace") if target.is_file() else None})
                nxt[a] = j + 1
                break
            if target is not None:  # not this call: undo it
                if before is not None:
                    target.write_bytes(before)
                elif target.is_file():
                    target.unlink()
        else:
            return ws, made, records, f"edit #{e['seq']} of {a} ({e['tool']} {e['file']}) not found"
    return ws, made, records, None


def _text(data):
    return None if data is None else data.decode("utf-8", errors="replace")


def transplant(before, after, solo):
    """One edit, made on the team's file (before -> after), applied to the file as it is without the teammates'
    changes (solo): its changed lines go where the same neighbouring lines are. Returns (the new solo file, teammates'
    lines the edit removed, of them those it rewrote: replaced with lines of its own)."""
    if after is None:
        return None, 0, 0
    if before is None:
        return after, 0, 0
    b, a, s = before.splitlines(keepends=True), after.splitlines(keepends=True), (solo or "").splitlines(keepends=True)
    pos = {}
    for i, j, n in difflib.SequenceMatcher(None, b, s, autojunk=False).get_matching_blocks():
        pos.update({i + k: j + k for k in range(n)})
    last, prev = [], -1  # last[i]: where in solo the last of before's lines up to i-1 found there is
    for i in range(len(b) + 1):
        last.append(prev)
        if i in pos:
            prev = pos[i]
    changes, removed, rewritten = [], 0, 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, b, a, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        mine = [pos[i] for i in range(i1, i2) if i in pos]
        theirs = (i2 - i1) - len(mine)
        removed += theirs
        rewritten += theirs if j2 > j1 else 0
        at = min(mine) if mine else pos[i1] if i1 in pos else last[i1] + 1
        changes.append((at, mine, a[j1:j2]))
    for at, mine, lines in sorted(changes, key=lambda c: -c[0]):
        for j in sorted(mine, reverse=True):
            del s[j]
        s[at:at] = lines
    return "".join(s), removed, rewritten


def part_patch(patch, name):
    """A two-codebase task's patch, the part of one repository (paths without its name)."""
    blocks = [b for b in re.split(r"(?m)^(?=diff --git )", patch) if b.startswith(f"diff --git a/{name}/")]
    n = re.escape(name)
    return "".join(re.sub(rf"(?m)^(diff --git a/|--- a/|\+\+\+ b/){n}/", r"\1", re.sub(rf" b/{n}/", " b/", b, count=1))
                   for b in blocks)


def score(cb, task, i, patch=None, ws=None):
    """Feature i's tests on a patch (or a workspace's changes): (passed, test output)."""
    if "parts" in task:
        p = task["parts"][i]
        r = cb.score_features(p, ws.part_patches()[p["name"]] if ws else part_patch(patch, p["name"]))
    else:
        r = cb.score_features({**task, "features": [task["features"][i]]}, ws.patch() if ws else patch)
    return bool(r["features_passed"]), next(iter(r["_test_output"].values()), "")


def base_text(ws, rel):
    """The file at the base commit (None if it isn't there)."""
    target = ws._resolve(rel)[0]
    repo = next(p for p in target.parents if p.name == "repo" and p.parent.name == "workspace")
    r = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), "show", f"HEAD:{target.relative_to(repo)}"],
                       capture_output=True)
    return _text(r.stdout) if r.returncode == 0 else None


def alone_files(ws, records, agent):
    """The files the agent edited, with its edits only: ({rel: text, None if deleted}, teammates' lines removed, of
    them rewritten)."""
    files, removed, rewritten = {}, 0, 0
    for rec in records:
        if rec["agent"] == agent:
            if rec["rel"] not in files:
                files[rec["rel"]] = base_text(ws, rec["rel"])
            files[rec["rel"]], rm, rw = transplant(rec["before"], rec["after"], files[rec["rel"]])
            removed, rewritten = removed + rm, rewritten + rw
    return files, removed, rewritten


def added_lines(base, after):
    a, b = (base or "").splitlines(), (after or "").splitlines()
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    return [line.strip() for tag, _, _, j1, j2 in ops if tag in ("replace", "insert") for line in b[j1:j2] if line.strip()]


def lost_lines(ws, files):
    """(lines the agent added, of them not in the team's final files): per file it edited, by content."""
    added = lost = 0
    for rel, text in files.items():
        theirs = ws._resolve(rel)[0]
        have = collections.Counter(line.strip() for line in theirs.read_text(errors="replace").splitlines()) \
            if theirs.is_file() else collections.Counter()
        for line in added_lines(base_text(ws, rel), text):
            added += 1
            if have[line] > 0:
                have[line] -= 1
            else:
                lost += 1
    return added, lost


def process(cb, run, task, r):
    """One task's rows: one per feature the run failed."""
    kind = kind_of(run)
    n = len(task["features"])
    failed = [i for i in range(n) if not r.get(f"feature{i + 1}_passed")]
    saved = (run / "patches" / f"{task['id']}.patch").read_text()
    head = {"run": run.name, "setup": setup_of(kind), "budget": budget_of(kind), "subset": r.get("_subset"),
            "tag": run.name.rsplit("-", 1)[-1], "task": task["id"], "features": n}
    log = LOGS / run.name
    log.mkdir(parents=True, exist_ok=True)
    again = {}
    for i in failed:
        again[i], out = score(cb, task, i, patch=saved)
        if not again[i]:
            (log / f"{task['id']}-{i + 1}-again.txt").write_text(out)
    label = lambda i: str(task["features"][i])  # noqa: E731
    if setup_of(kind) == "single":
        return [{**head, "feature": label(i), "category": "flaky" if again[i] else "own"} for i in failed]
    trace = json.load(open(run / "traces" / f"{task['id']}.json"))
    agents = list(trace["features"])
    stops = (r.get("comm") or {}).get("agent_stops", {})
    rows = []
    ws, made, records, problem = (None, {}, [], None) if all(again.values()) else replay_team(cb, task, trace)
    try:
        if ws is not None and not problem and ws.patch().strip() != saved.strip():
            problem = "the replay's patch differs from the run's"
        for i in failed:
            a = agents[i]
            row = {**head, "feature": label(i), "agent": a, "stop": stops.get(a), "edits": len(made.get(a, []))}
            if again[i]:
                row["category"] = "flaky"
            elif problem:
                row.update(category="unreplayable", problem=problem)
            elif not made[a]:
                row["category"] = "no_edits"
            else:
                files, removed, rewritten = alone_files(ws, records, a)
                alone = cb.workspace(task)
                try:
                    for rel, text in files.items():
                        if text is not None:
                            alone.write_file(rel, text)
                        elif alone._resolve(rel)[0].is_file():
                            alone.delete_file(rel)
                    passed, out = score(cb, task, i, ws=alone)
                finally:
                    alone.remove()
                added, lost = lost_lines(ws, files)
                if not passed:
                    (log / f"{task['id']}-{i + 1}-alone.txt").write_text(out)
                row.update(alone=passed, theirs_removed=removed, theirs_rewritten=rewritten, added=added, lost=lost,
                           category=("entangled" if rewritten else "own") if not passed else
                           "overwritten" if lost else "combined")
            rows.append(row)
    finally:
        if ws is not None:
            ws.remove()
    return rows


def runs_of(argv):
    paths = [a for a in argv if not a.startswith("--") and Path(a).is_dir()]
    return sorted(Path(p) for p in (paths or glob.glob(str(ROOT / DEFAULT))))


def done():
    """(run, task) pairs already in the output, but not those that ended in an error."""
    if not OUT.exists():
        return set()
    rows = [json.loads(line) for line in open(OUT)]
    return {(x["run"], x["task"]) for x in rows if x["category"] != "error"}


def main(argv):
    sys.path.insert(0, str(ROOT))
    import cooperbench_bench as cb
    workers = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else 8
    skip, jobs, specs = done(), [], {}
    for run in runs_of(argv):
        cfg = json.load(open(run / "config.json"))
        if cfg["subset"] not in specs:
            specs[cfg["subset"]] = {t["id"]: t for t in cb.load_tasks(cfg["subset"])}
        for r in results(run):
            if r["features_passed"] < r["features"] and (run.name, r["id"]) not in skip and r["id"] in specs[cfg["subset"]]:
                if setup_of(kind_of(run)) == "single" or (run / "traces" / f"{r['id']}.json").exists():
                    jobs.append((run, specs[cfg["subset"]][r["id"]], {**r, "_subset": cfg["subset"]}))
    # interleaved across runs (each run's first task, then each run's second, ...), so a stopped job leaves every setup
    # partly done rather than some done and others untouched
    rank = collections.Counter()
    jobs = [j for _, j in sorted(((rank.update([j[0]]) or rank[j[0]], k), j) for k, j in enumerate(jobs))]
    jobs = jobs[:int(argv[argv.index("--limit") + 1])] if "--limit" in argv else jobs
    print(f"{len(jobs)} failed tasks to look at, {workers} at a time", flush=True)
    lock = threading.Lock()

    def one(job):
        run, task, r = job
        try:
            rows = process(cb, run, task, r)
        except Exception as e:  # noqa: BLE001 - one task's trouble shouldn't stop the rest
            rows = [{"run": run.name, "task": task["id"], "category": "error",
                     "error": f"{type(e).__name__}: {str(e)[:300]}"}]
            traceback.print_exc()
        with lock:
            with open(OUT, "a") as f:
                f.writelines(json.dumps(x) + "\n" for x in rows)
            print(run.name[16:], task["id"], [x["category"] for x in rows], flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))


def summary(argv):
    """Per (budget, subset, setup): failed features per 100, by category. The failure rate is over every task; the
    categories split it in the shares found among the failed features looked at so far (tasks are looked at in an
    order interleaved across runs, so a partial pass is a sample of the failures, not of the tasks)."""
    rows = {}
    for line in open(OUT) if OUT.exists() else []:
        x = json.loads(line)
        if x["category"] != "error":
            rows[(x["run"], x["task"], x["feature"])] = x
    seen = {(x["run"], x["task"]) for x in rows.values()}
    table = collections.defaultdict(lambda: collections.Counter())
    for run in runs_of(argv):
        kind = kind_of(run)
        subset = json.load(open(run / "config.json"))["subset"]
        key = (budget_of(kind), subset, setup_of(kind))
        t = table[key]
        t[f"tag:{run.name.rsplit('-', 1)[-1]}"] = 1
        for r in results(run):
            t["features"] += r["features"]
            t["failed"] += r["features"] - r["features_passed"]
            if r["features_passed"] < r["features"] and (run.name, r["id"]) not in seen:
                t["pending"] += r["features"] - r["features_passed"]
    for x in rows.values():
        t = table[(x["budget"], x["subset"], x["setup"])]
        t[x["category"]] += 1
    cols = ["flaky", "unreplayable", "no_edits", "entangled", "own", "overwritten", "combined"]
    print("failed features per 100 features (all tasks), split by the categories' shares among the failures looked at "
          "so far; interf = overwritten + combined")
    print(f"{'budget':10s} {'subset':12s} {'setup':7s} {'runs':>4s} {'feats':>6s} {'failed':>6s} "
          + " ".join(f"{c[:8]:>8s}" for c in cols) + f" {'interf':>6s} {'pending':>7s}")
    out = {}
    order = {"single": 0, "L0": 1, "L1": 2, "L6": 3, "L6fn": 4, "L6fnx": 5, "L7": 6}
    for key in sorted(table, key=lambda k: (k[0], k[1], order.get(k[2], 9), k[2])):
        t = table[key]
        runs = sum(1 for k in t if k.startswith("tag:"))
        f = t["features"] or 1
        looked = sum(t[c] for c in cols) or 1
        per = {"failed": round(100 * t["failed"] / f, 1)}
        per.update({c: round(100 * t["failed"] / f * t[c] / looked, 1) for c in cols})
        per["interference"] = round(100 * t["failed"] / f * (t["overwritten"] + t["combined"]) / looked, 1)
        out[" ".join(key)] = {"runs": runs, "features": t["features"], "pending": t["pending"], **per}
        print(f"{key[0]:10s} {key[1]:12s} {key[2]:7s} {runs:4d} {t['features']:6d} {per['failed']:6.1f} "
              + " ".join(f"{per[c]:8.1f}" for c in cols) + f" {per['interference']:6.1f} {t['pending']:7d}")
    if "--write" in argv:
        (ROOT / "analysis" / "cb_failures_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    (summary if "--summary" in sys.argv else main)(sys.argv[1:])
