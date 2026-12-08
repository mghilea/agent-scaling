"""Suite files for the three coupling levels (user, 2026-12-07): heavy, medium and separable feature pairs
(cooperbench/subsets/cpl_{heavy,medium,sep}.json from scripts/cb_make_coupling_subsets.py), five runs (tags cp01-cp05).

Setups (the team-vs-single budget: one 131k-token context and 200 model calls per pair, split evenly among a team's
agents; the concurrent teams on the simulated clock, as if each agent had a model server of its own):
- single: one agent, both features (--edit-tools, 200 calls)
- L1:     two agents at once, write-ahead log with nothing enforced (added by the user, 2026-12-07)
- L6:     two agents at once, write-ahead log with file locks
- L6fnx:  L6 with enforced function locks (--lock-grain function-only: claims on single functions only)
- L7:     the two agents taking turns
- L0:     two agents at once, no log (only with --l0)
A job is one set x setup x run: its pairs in lines of 10 at once on one 2-GPU model server.

    python scripts/cb_make_cpl_suites.py [--l0]   # writes suites/cb-cpl/*.txt and jobs.tsv (submission order: by run)
    DIR=suites/cb-cpl bash scripts/cb_submit_own.sh
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
out = ROOT / "suites" / "cb-cpl"
out.mkdir(parents=True, exist_ok=True)
for f in out.glob("*"):
    f.unlink()
SIM = "--sim-clock --sim-latency 0.06,8221,142.9"
TEAM = "--topology agent-driven --comm none"
SETUPS = {
    "single": "--edit-tools --max-turns 200",
    "L1": f"{TEAM} --wal-level L1 {SIM}",
    "L6": f"{TEAM} --wal-level L6 {SIM}",
    "L6fnx": f"{TEAM} --wal-level L6 --lock-grain function-only {SIM}",
    "L7": f"{TEAM} --wal-level L7",
}
if "--l0" in sys.argv:
    SETUPS["L0"] = f"{TEAM} {SIM}"
jobs = []
for i in range(1, 6):
    run = f"cp{i:02d}"
    for subset in ("cpl_heavy", "cpl_medium", "cpl_sep"):
        spec = json.load(open(ROOT / "cooperbench" / "subsets" / f"{subset}.json"))
        n = sum(len(t["pairs"]) for t in spec.get("tasks", [])) + len(spec.get("multi", []))
        for setup, args in SETUPS.items():
            a = args + (" --seq-reverse" if setup == "L7" and i % 2 == 0 else "")
            name = f"{subset[4:]}-{setup}-{run}"
            (out / f"{name}.txt").write_text("".join(
                f"--benchmark cooperbench --subset {subset} --context-total 131072 --repair-calls {a} "
                f"--offset {off} --limit 10 --tag {run}\n" for off in range(0, n, 10)))
            jobs.append(f"{name}\t1\t2\t16\t120G\t05:00:00")
(out / "jobs.tsv").write_text("\n".join(jobs) + "\n")
print(len(jobs), "suite files in", out)
