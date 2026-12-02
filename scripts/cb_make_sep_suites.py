"""Suite files for separable vs coupled feature pairs (user, 2026-12-02): the team-vs-single setups of
scripts/cb_make_own_suites.py (single, L6, L6fn, L7; a model server per agent; one 131k-token budget and 200 calls per
pair, split evenly among a team's agents), on cooperbench/subsets/sep.json and coup.json (scripts/cb_make_sep_subsets.py),
five runs (tags sc01-sc05), chunks of 10 pairs, one pair at a time per job.

    python scripts/cb_make_sep_suites.py       # writes suites/cb-sep/*.txt and jobs.tsv (submission order: by run)
    DIR=suites/cb-sep bash scripts/cb_submit_own.sh
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
out = ROOT / "suites" / "cb-sep"
out.mkdir(parents=True, exist_ok=True)
for f in out.glob("*"):
    f.unlink()
SETUPS = {  # args, servers, GPUs, CPUs, memory, time limit
    "single": ("--edit-tools --max-turns 200", 1, 2, 12, "60G", "03:00:00"),
    "L6": ("--topology agent-driven --comm none --wal-level L6", 2, 4, 16, "100G", "03:30:00"),
    "L6fn": ("--topology agent-driven --comm none --wal-level L6 --lock-grain function", 2, 4, 16, "100G", "03:30:00"),
    "L7": ("--topology agent-driven --comm none --wal-level L7", 1, 2, 12, "60G", "04:00:00"),
}
jobs = []
for i in range(1, 6):
    run = f"sc{i:02d}"
    for subset in ("sep", "coup"):
        n = sum(len(t["pairs"]) for t in json.load(open(ROOT / "cooperbench" / "subsets" / f"{subset}.json"))["tasks"])
        for setup, (args, servers, gpus, cpus, mem, limit) in SETUPS.items():
            a = args + (" --seq-reverse" if setup == "L7" and i % 2 == 0 else "")
            for off in range(0, n, 10):
                name = f"{subset}-{setup}-{run}-{off:02d}"
                (out / f"{name}.txt").write_text(f"--benchmark cooperbench --subset {subset} --context-total 131072 "
                                                 f"--repair-calls {a} --offset {off} --limit 10 --tag {run}\n")
                jobs.append(f"{name}\t{servers}\t{gpus}\t{cpus}\t{mem}\t{limit}")
(out / "jobs.tsv").write_text("\n".join(jobs) + "\n")
print(len(jobs), "suite files in", out)
