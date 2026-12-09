"""Suite files for shorter claims (user, 2026-12-09), on the heavy and medium pairs of the coupling experiment
(cooperbench/subsets/cpl_{heavy,medium}.json), five runs with the coupling runs' tags (cp01-cp05) and their budget
(one 131k-token context and 200 model calls per pair, split between the two agents; on the simulated clock):
- L6rel:     L6 (file locks) with a 60 s claim lifetime (--claim-ttl 60) and test commands refused while holding claims
             (--release-before-tests: release with wal_release first)
- L6fnxrel:  L6fnx (enforced function locks) with the same, and imports a shared claim target (--shared-imports)
To compare with L6 and L6fnx of suites/cb-cpl, on the same pairs (analysis/cb_ladder.py --cpl, analysis/cb_locks.py).

    python scripts/cb_make_rel_suites.py      # writes suites/cb-rel/*.txt and jobs.tsv (submission order: by run)
    DIR=suites/cb-rel bash scripts/cb_submit_own.sh
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
out = ROOT / "suites" / "cb-rel"
out.mkdir(parents=True, exist_ok=True)
for f in out.glob("*"):
    f.unlink()
SIM = "--sim-clock --sim-latency 0.06,8221,142.9"
TEAM = "--topology agent-driven --comm none"
REL = "--claim-ttl 60 --release-before-tests"
SETUPS = {
    "L6rel": f"{TEAM} --wal-level L6 {REL} {SIM}",
    "L6fnxrel": f"{TEAM} --wal-level L6 --lock-grain function-only {REL} --shared-imports {SIM}",
}
jobs = []
for i in range(1, 6):
    run = f"cp{i:02d}"
    for subset in ("cpl_heavy", "cpl_medium"):
        spec = json.load(open(ROOT / "cooperbench" / "subsets" / f"{subset}.json"))
        n = sum(len(t["pairs"]) for t in spec.get("tasks", []))
        for setup, args in SETUPS.items():
            name = f"{subset[4:]}-{setup}-{run}"
            (out / f"{name}.txt").write_text("".join(
                f"--benchmark cooperbench --subset {subset} --context-total 131072 --repair-calls {args} "
                f"--offset {off} --limit 10 --tag {run}\n" for off in range(0, n, 10)))
            jobs.append(f"{name}\t1\t2\t16\t120G\t05:00:00")
(out / "jobs.tsv").write_text("\n".join(jobs) + "\n")
print(len(jobs), "suite files in", out)
