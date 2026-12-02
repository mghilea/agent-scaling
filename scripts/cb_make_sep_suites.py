"""Suite files for separable vs coupled feature pairs (user, 2026-12-02): the team-vs-single setups of
scripts/cb_make_own_suites.py (single, L6, L6fn, L7; a model server per agent; one 131k-token budget and 200 calls per
pair, split evenly among a team's agents), on cooperbench/subsets/sep.json and coup.json (scripts/cb_make_sep_subsets.py),
five runs (tags sc01-sc05). See SETUPS for how the jobs are laid out.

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
SIM = "--sim-clock --sim-latency 0.06,8221,142.9"
SETUPS = {  # 2026-12-02 evening (user: results by 11am): one job per set x setup x run, its pairs as 3 lines of 10 at once
    # on one 2-GPU server; the concurrent teams on the simulated clock (as dedicated servers), single and L7 without
    # concurrency (their dedicated-server times from their logged calls). 40 jobs instead of 120 (60 of them 4 GPUs).
    "single": "--edit-tools --max-turns 200",
    "L6": f"--topology agent-driven --comm none --wal-level L6 {SIM}",
    "L6fn": f"--topology agent-driven --comm none --wal-level L6 --lock-grain function {SIM}",
    "L7": "--topology agent-driven --comm none --wal-level L7",
}
jobs = []
for i in range(1, 6):
    run = f"sc{i:02d}"
    for subset in ("sep", "coup"):
        n = sum(len(t["pairs"]) for t in json.load(open(ROOT / "cooperbench" / "subsets" / f"{subset}.json"))["tasks"])
        for setup, args in SETUPS.items():
            a = args + (" --seq-reverse" if setup == "L7" and i % 2 == 0 else "")
            name = f"{subset}-{setup}-{run}"
            (out / f"{name}.txt").write_text("".join(
                f"--benchmark cooperbench --subset {subset} --context-total 131072 --repair-calls {a} "
                f"--offset {off} --limit 10 --tag {run}\n" for off in range(0, n, 10)))
            jobs.append(f"{name}\t1\t2\t16\t100G\t04:00:00")
(out / "jobs.tsv").write_text("\n".join(jobs) + "\n")
print(len(jobs), "suite files in", out)
