"""Suite files for the load experiment (user, 2026-12-12): heavy, medium and separable features at team sizes 2, 4 and
6, five runs (tags ld01-ld05).

Subsets: 2 agents cpl_heavy, cpl_medium, cpl_sep (30 pairs each; scripts/cb_make_coupling_subsets.py); 4 agents
cpl4_heavy, cpl4_medium, cpl4_sep (30 groups each); 6 agents cpl6_heavy, cpl6_medium, cpl6_sep (18 groups each, all the
medium groups of 6 there are; scripts/cb_make_cpl_groups.py, scripts/cb_make_load_groups.py). Medium groups of 8
features don't exist in CooperBench (one), hence 6.

Budget (as suites/cb-cplu): every agent its own 131,072-token window (--context-per-agent) and 100 model calls; the
single agent one window and 100 calls per feature. Setups at each size n:
- single:     one agent, all n features at once
- single-seq: one agent, the features one at a time in one conversation (--sequential-features), 100 calls each
- L0:         n agents at once, no log
- L6:         n agents at once, the L6 arm from 2026-12-12 on (L6lean): enforced function locks, 60 s claims, shared
              imports, claim on edit, release on test, short log
- L7:         exactly L6 with the agents taking turns (half the runs in reverse order, as before)
The concurrent teams (L0, L6) run on the simulated clock (as if each agent had a model server of its own). A job is one
load x size x setup x run: its tasks as three lines at once on one 2-GPU model server.

    python scripts/cb_make_load_suites.py     # writes suites/cb-load/*.txt and jobs.tsv (submission order: by run)
    DIR=suites/cb-load bash scripts/cb_submit_own.sh

Setups added later, with the same subsets, runs and layout, each in a directory of its own (suites/cb-load-<setup>):
- L6fnxrel (user, 2026-12-14): the 2026-12-11 L6 arm, enforced function locks, 60 s claims, release before tests
  (wal_release; test commands refused while holding claims), shared imports
- L6srel (user, 2026-12-14): L6 with --catchup-skip-releases (unread releases don't refuse an intent or an edit)

    python scripts/cb_make_load_suites.py --add L6fnxrel    # writes suites/cb-load-l6fnxrel
    python scripts/cb_make_load_suites.py --add L6srel      # writes suites/cb-load-l6srel
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ADD = sys.argv[sys.argv.index("--add") + 1] if "--add" in sys.argv else None
SIM = "--sim-clock --sim-latency 0.06,8221,142.9"
TEAM = "--topology agent-driven --comm none"
LEAN = ("--lock-grain function-only --claim-ttl 60 --shared-imports --claim-on-edit --release-on-test --short-log")
SETUPS = {
    "single": lambda n: f"--edit-tools --max-turns {100 * n}",
    "single-seq": lambda n: f"--edit-tools --sequential-features --max-turns {100 * n}",
    "L0": lambda n: f"{TEAM} {SIM}",
    "L6": lambda n: f"{TEAM} --wal-level L6 {LEAN} {SIM}",
    "L7": lambda n: f"{TEAM} --wal-level L7 {LEAN}",
}
EXTRA = {
    "L6fnxrel": lambda n: (f"{TEAM} --wal-level L6 --lock-grain function-only --claim-ttl 60 --release-before-tests "
                           f"--shared-imports {SIM}"),
    "L6srel": lambda n: f"{TEAM} --wal-level L6 {LEAN} --catchup-skip-releases {SIM}",
}
if ADD:
    SETUPS = {ADD: EXTRA[ADD]}
out = ROOT / "suites" / (f"cb-load-{ADD.lower()}" if ADD else "cb-load")
out.mkdir(parents=True, exist_ok=True)
for f in out.glob("*"):
    f.unlink()
LOADS = {"heavy": "h", "medium": "m", "sep": "s"}
SIZES = {2: ("cpl", "06:00:00"), 4: ("cpl4", "08:00:00"), 6: ("cpl6", "10:00:00")}


def units(spec):
    return sum(len(t.get("pairs") or t.get("groups")) for t in spec.get("tasks", [])) + len(spec.get("multi", []))


jobs = []
for i in range(1, 6):
    run = f"ld{i:02d}"
    for n, (prefix, limit) in SIZES.items():
        for load, short in LOADS.items():
            subset = f"{prefix}_{load}"
            total = units(json.load(open(ROOT / "cooperbench" / "subsets" / f"{subset}.json")))
            per_line = -(-total // 3)
            for setup, args in SETUPS.items():
                a = args(n) + (" --seq-reverse" if setup == "L7" and i % 2 == 0 else "")
                name = f"{short}{n}-{setup}-{run}"
                (out / f"{name}.txt").write_text("".join(
                    f"--benchmark cooperbench --subset {subset} --context-per-agent 131072 --repair-calls {a} "
                    f"--offset {off} --limit {per_line} --tag {run}\n" for off in range(0, total, per_line)))
                jobs.append(f"{name}\t1\t2\t16\t120G\t{limit}")
(out / "jobs.tsv").write_text("\n".join(jobs) + "\n")
print(len(jobs), "suite files in", out)
