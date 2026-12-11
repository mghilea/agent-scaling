"""Suite files adding two setups to the 2/4/6-agent medium experiment (suites/cb-cplu, runs cu01-cu05; user, 2026-12-11),
with the same subsets, budget and job layout (scripts/cb_make_cplu_suites.py):
- single-seq: the single agent given the features one at a time in one conversation (--sequential-features), with the
              single agent's budget: one 131,072-token window and 100 model calls per feature (each feature its 100)
- L6fnxrel:   the L6 arm from 2026-12-11 on: enforced function locks, 60 s claims, release before tests, shared imports

    python scripts/cb_make_cplu2_suites.py     # writes suites/cb-cplu2/*.txt and jobs.tsv (submission order: by run)
    DIR=suites/cb-cplu2 bash scripts/cb_submit_own.sh
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
out = ROOT / "suites" / "cb-cplu2"
out.mkdir(parents=True, exist_ok=True)
for f in out.glob("*"):
    f.unlink()
SIM = "--sim-clock --sim-latency 0.06,8221,142.9"
TEAM = "--topology agent-driven --comm none"
SETUPS = {
    "single-seq": lambda n: f"--edit-tools --sequential-features --max-turns {100 * n}",
    "L6fnxrel": lambda n: (f"{TEAM} --wal-level L6 --lock-grain function-only --claim-ttl 60 --release-before-tests "
                           f"--shared-imports {SIM}"),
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
            name = f"m{n}-{setup}-{run}"
            (out / f"{name}.txt").write_text("".join(
                f"--benchmark cooperbench --subset {subset} --context-per-agent 131072 --repair-calls {args(n)} "
                f"--offset {off} --limit {per_line} --tag {run}\n" for off in range(0, total, per_line)))
            jobs.append(f"{name}\t1\t2\t16\t120G\t{limit}")
(out / "jobs.tsv").write_text("\n".join(jobs) + "\n")
print(len(jobs), "suite files in", out)
