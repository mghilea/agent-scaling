"""Suite files for teams of 4 and 8 on the simulated clock (user, 2026-12-02): CooperBench big4 / big8 (the 10 codebases
with >= 8 jointly usable features; nested groups), five runs (tags sx01-sx05).

Setups, at each size n:
- single: one agent, all n features, 100 model calls per feature (--max-turns 100 n)
- L0:     n agents at once, no log
- L6:     n agents at once, write-ahead log with file locks
- L6fn:   L6 with function-level locks (--lock-grain function)
- L6s:    L6 with publish-subscribe catch-up (an agent reads only new entries about what it follows)
- L7:     the n agents taking turns (no concurrency)
Every agent, a team's each, gets a 131,072-token window (--context-per-agent: old tool outputs dropped at the limit) and
a team agent 100 calls. The concurrent teams (L0, L6, L6fn, L6s) run on the simulated clock (--sim-clock, latency
calibrated on dedicated servers): their interleaving and times are those of a model server per agent. Single and L7 have
no concurrency; their dedicated-server times come from their logged calls in the analysis.
A job is one setup x size x run: its 10 tasks as two lines of 5 at once on one model server.

    python scripts/cb_make_scale_suites.py     # writes suites/cb-scale/*.txt and jobs.tsv (submission order: by run)
    DIR=suites/cb-scale bash scripts/cb_submit_own.sh
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
out = ROOT / "suites" / "cb-scale"
out.mkdir(parents=True, exist_ok=True)
for f in out.glob("*"):
    f.unlink()
SIM = "--sim-clock --sim-latency 0.06,8221,142.9"
TEAM = "--topology agent-driven --comm none"
SETUPS = {
    "single": lambda n: f"--edit-tools --max-turns {100 * n}",
    "L0": lambda n: f"{TEAM} {SIM}",
    "L6": lambda n: f"{TEAM} --wal-level L6 {SIM}",
    "L6fn": lambda n: f"{TEAM} --wal-level L6 --lock-grain function {SIM}",
    "L6s": lambda n: f"{TEAM} --wal-level L6s {SIM}",
    "L7": lambda n: f"{TEAM} --wal-level L7",
}
jobs = []
for i in range(1, 6):
    run = f"sx{i:02d}"
    for n in (4, 8):
        for setup, args in SETUPS.items():
            a = args(n) + (" --seq-reverse" if setup == "L7" and i % 2 == 0 else "")
            name = f"big{n}-{setup}-{run}"
            (out / f"{name}.txt").write_text("".join(
                f"--benchmark cooperbench --subset big{n} --context-per-agent 131072 --repair-calls {a} "
                f"--offset {off} --limit 5 --tag {run}\n" for off in (0, 5)))
            jobs.append(f"{name}\t1\t2\t16\t100G\t{'10:00:00' if n == 8 else '06:00:00'}")
(out / "jobs.tsv").write_text("\n".join(jobs) + "\n")
print(len(jobs), "suite files in", out)
