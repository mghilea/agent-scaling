"""Export the equal-budget coupling results (suites/cb-cpl) as row files for the results page. Aggregates only.

Reads analysis/cb_cpl.json and cb_cpl_paired.json (analysis/cb_ladder.py --cpl), analysis/cb_locks.json plus the
team-time ratios printed by analysis/cb_locks.py (saved as analysis/cpl_page/locks.txt),
analysis/cb_failures_summary.json (scripts/cb_failures.py --summary --write), the run directories, and squeue.
Writes cells.json, paired.json, locks.json, failures.json to analysis/cpl_page/, for the "CooperBench Coupling Ladder" page.

    python3 analysis/cb_ladder.py --cpl; python3 scripts/cb_failures.py --summary --write
    python3 analysis/cb_locks.py >| analysis/cpl_page/locks.txt; python3 analysis/cb_cpl_page.py
"""
import collections
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path.home() / "agent-scaling"
OUT = ROOT / "analysis" / "cpl_page"  # cells/paired/locks/failures.json for the results page; locks.txt: analysis/cb_locks.py output
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))
import cb_failures as cf  # noqa: E402

SUBSETS = {"cpl_heavy": "heavy", "cpl_medium": "medium", "cpl_sep": "separate"}
SETUPS = ["single", "L1", "L6", "L6fnx", "L7"]
PLANNED_RUNS, TASKS_PER_RUN = 5, 30

# tasks done per (subset, setup, tag): a run is a job of three 10-task slices, each its own directory
done = collections.Counter()
for d in sorted(ROOT.glob("runs/*-ctx128k*-cooperbench-cpl_*-gpt-oss-120b-cp0[1-5]")):
    kind = cf.kind_of(d)
    subset = re.search(r"cooperbench-(cpl_\w+?)-gpt", d.name).group(1)
    setup = cf.setup_of(kind)
    if subset in SUBSETS and setup in SETUPS and "-ttl" not in kind and "-rel" not in kind:
        done[(subset, setup, d.name.rsplit("-", 1)[1])] += len(cf.results(d))

jobs = collections.Counter()
q = subprocess.run(["squeue", "--me", "-h", "-o", "%j %T"], capture_output=True, text=True).stdout
for line in q.splitlines():
    name, state = line.split()
    m = re.fullmatch(r"ow-(heavy|medium|sep)-(single|L1|L6|L6fnx|L7)-cp0[1-5]", name)
    if m:
        jobs[("cpl_" + m.group(1), m.group(2), state)] += 1

cells_in = json.load(open(ROOT / "analysis/cb_cpl.json"))
cells = []
for subset, label in SUBSETS.items():
    for setup in SETUPS:
        c = cells_in.get(f"{subset} {setup}", {})
        tags = {t: n for (s, u, t), n in done.items() if s == subset and u == setup}
        row = {"key": f"{label}.{setup}", "coupling": label, "setup": setup,
               "runs_complete": sum(1 for n in tags.values() if n >= TASKS_PER_RUN),
               "runs_partial": sum(1 for n in tags.values() if 0 < n < TASKS_PER_RUN),
               "tasks_done": sum(tags.values()), "tasks_planned": PLANNED_RUNS * TASKS_PER_RUN,
               "jobs_running": jobs[(subset, setup, "RUNNING")], "jobs_pending": jobs[(subset, setup, "PENDING")]}
        if c:
            row.update({"solved_pct": round(100 * c["solved"]), "ci_lo_pct": round(100 * c["solved_ci"][0]),
                        "ci_hi_pct": round(100 * c["solved_ci"][1]), "features_pct": round(100 * c["features"]),
                        "calls": round(c["calls"]), "tokens_k": round(c["tokens_k"]),
                        "tasks_scored": c["tasks"], "minutes": round(c["vwork_min"], 1)})
            if setup != "single":
                row.update({"edits": round(c["edits"], 1), "crossed": round(c["crossed"], 1),
                            "overwrites": round(c["overwrites"], 2), "waits": round(c["waits"], 1),
                            "wait_min": round(c["wait_s"] / 60, 1)})
        cells.append(row)

paired = []
for k, p in json.load(open(ROOT / "analysis/cb_cpl_paired.json")).items():
    subset, pair = k.split(" ", 1)
    a, b = pair.split("-", 1)
    if subset not in SUBSETS:
        continue
    paired.append({"key": f"{SUBSETS[subset]}.{pair}", "coupling": SUBSETS[subset], "a": a, "b": b,
                   "tasks": p["tasks"], "diff_pts": round(100 * p["diff"], 1), "lo_pts": round(100 * p["lo"], 1),
                   "hi_pts": round(100 * p["hi"], 1),
                   "excludes_zero": "yes" if p["lo"] > 0 or p["hi"] < 0 else "no"})

ratios = {}
for line in open(OUT / "locks.txt"):
    m = re.match(r"\s+(cpl_\w+)\s+(\S+)\s+([\d.]+)\s+\[(\d+)\]", line)
    if m:
        ratios[(m.group(1), m.group(2))] = (float(m.group(3)), int(m.group(4)))
locks = []
for k, v in json.load(open(ROOT / "analysis/cb_locks.json")).items():
    subset, setup = k.split()
    if subset not in SUBSETS:
        continue
    other = 100 - v["work"] - v["protocol"] - v["wait_blocked"] - v["finished"]
    ratio = ratios.get((subset, setup))
    locks.append({"key": f"{SUBSETS[subset]}.{setup}", "coupling": SUBSETS[subset], "setup": setup,
                  "tasks": v["tasks"], "parallelism": round(v["parallelism"], 2),
                  "work_pct": round(v["work"], 1), "log_protocol_pct": round(v["protocol"], 1),
                  "blocked_pct": round(v["wait_blocked"], 1), "finished_early_pct": round(v["finished"], 1),
                  "other_pct": round(other, 1),
                  "hold_after_last_edit_pct": round(v["hold_after_pct"], 1),
                  "claims_never_edited_pct": round(v["holds_no_edit_pct"], 1),
                  "blocked_saved_ttl60_pct": round(v["ttl60_pct"], 1),
                  "team_time_vs_L1": ratio[0] if ratio else None})

failures = []
for k, v in json.load(open(ROOT / "analysis/cb_failures_summary.json")).items():
    budget, subset, setup = k.split()
    if budget != "equal" or subset not in SUBSETS:
        continue
    failed_feats = v["failed"] * v["features"] / 100
    failures.append({"key": f"{SUBSETS[subset]}.{setup}", "coupling": SUBSETS[subset], "setup": setup,
                     "features": v["features"], "failed_per100": v["failed"], "own_per100": v["own"],
                     "entangled_per100": v["entangled"], "interference_per100": v["interference"],
                     "other_per100": round(v["flaky"] + v["unreplayable"] + v["no_edits"], 1),
                     "looked_at_pct": round(100 * (1 - v["pending"] / failed_feats)) if failed_feats else 100})

commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
inputs = {"cells": "analysis/cb_cpl.json (analysis/cb_ladder.py --cpl), run directories, squeue",
          "paired": "analysis/cb_cpl_paired.json (analysis/cb_ladder.py --cpl)",
          "locks": "analysis/cb_locks.json and the ratios analysis/cb_locks.py prints",
          "failures": "analysis/cb_failures_summary.json (scripts/cb_failures.py --summary --write)"}
code = Path(__file__).read_text()
now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
for name, rows in [("cells", cells), ("paired", paired), ("locks", locks), ("failures", failures)]:
    meta = [{"label": "cb_cpl_page.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Input", "value": inputs[name]}, {"label": "Commit", "value": commit},
            {"label": "Exported", "value": now}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, indent=1))
    print(name, len(rows))
