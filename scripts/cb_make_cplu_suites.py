"""Suite files for the medium coupling level with an unequal budget, at team sizes 2, 4 and 6 (user, 2026-12-08):
cooperbench/subsets/cpl_medium.json (30 pairs), cpl4_medium.json (30 groups of 4), cpl6_medium.json (18 groups of 6;
scripts/cb_make_cpl_groups.py), five runs (tags cu01-cu05).

Budget: every agent its own 131,072-token window (--context-per-agent) and 100 model calls; the single agent one window
and 100 calls per feature (as in the 4/8-agent experiment). Setups at each size n:
- single: one agent, all n features
- L1:     n agents at once, write-ahead log with nothing enforced
- L6:     n agents at once, write-ahead log with file locks
- L6fnx:  L6 with enforced function locks (--lock-grain function-only)
- L7:     the n agents taking turns
The concurrent teams run on the simulated clock (as if each agent had a model server of its own). A job is one
setup x size x run: its tasks as three lines at once on one 2-GPU model server.

    python scripts/cb_make_cplu_suites.py     # writes suites/cb-cplu/*.txt and jobs.tsv (submission order: by run)
    DIR=suites/cb-cplu bash scripts/cb_submit_own.sh
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
out = ROOT / "suites" / "cb-cplu"
out.mkdir(parents=True, exist_ok=True)
for f in out.glob("*"):
    f.unlink()
SIM = "--sim-clock --sim-latency 0.06,8221,142.9"
TEAM = "--topology agent-driven --comm none"
SETUPS = {
    "single": lambda n: f"--edit-tools --max-turns {100 * n}",
    "L1": lambda n: f"{TEAM} --wal-level L1 {SIM}",
    "L6": lambda n: f"{TEAM} --wal-level L6 {SIM}",
    "L6fnx": lambda n: f"{TEAM} --wal-level L6 --lock-grain function-only {SIM}",
    "L7": lambda n: f"{TEAM} --wal-level L7",
}
SIZES = {2: ("cpl_medium", "05:00:00"), 4: ("cpl4_medium", "06:00:00"), 6: ("cpl6_medium", "08:00:00")}
jobs = []
for i in range(1, 6):
    run = f"cu{i:02d}"
    for n, (subset, limit) in SIZES.items():
        spec = json.load(open(ROOT / "cooperbench" / "subsets" / f"{subset}.json"))
        total = sum(len(t.get("pairs") or t.get("groups")) for t in spec["tasks"])
        per_line = -(-total // 3)
        for setup, args in SETUPS.items():
            a = args(n) + (" --seq-reverse" if setup == "L7" and i % 2 == 0 else "")
            name = f"m{n}-{setup}-{run}"
            (out / f"{name}.txt").write_text("".join(
                f"--benchmark cooperbench --subset {subset} --context-per-agent 131072 --repair-calls {a} "
                f"--offset {off} --limit {per_line} --tag {run}\n" for off in range(0, total, per_line)))
            jobs.append(f"{name}\t1\t2\t16\t120G\t{limit}")
(out / "jobs.tsv").write_text("\n".join(jobs) + "\n")
print(len(jobs), "suite files in", out)
