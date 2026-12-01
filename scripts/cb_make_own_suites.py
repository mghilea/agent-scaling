"""Suite files for "do agent teams beat the single agent?" (user, 2026-11-30): CooperBench flash (50 feature pairs),
gpt-oss-120b, three setups, five runs (tags ow01-ow05), every agent with a model server of its own, and one budget per setup:

- single: one agent, both features: 131,072 tokens of context, 200 model calls; 1 server (2 GPUs)
- L6:     two agents at once (one feature each, write-ahead log with locks): 65,536 tokens and 100 calls each; 2 servers
- L6fn:   L6 with function-level claims (--lock-grain function, regions.py): a claim locks one function, method or class,
          or a file's code outside them, instead of the whole file; 2 servers
- L7:     the same two agents taking turns (L6 run one agent at a time: no concurrency); 1 server, used by one agent at a time.
          Order alternates: agent_1 first in ow01, ow03, ow05; agent_2 first in ow02, ow04 (--seq-reverse).

Each job runs one chunk of 10 tasks, one task at a time, so no server ever serves two agents at once.

    python scripts/cb_make_own_suites.py     # writes suites/cb-own/main/*.txt and jobs.tsv (submission order: by run)
    bash scripts/cb_submit_own.sh            # submits them
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
out = ROOT / "suites" / "cb-own" / "main"
out.mkdir(parents=True, exist_ok=True)
for f in out.glob("*"):
    f.unlink()
COMMON = "--benchmark cooperbench --subset flash --context-total 131072 --repair-calls"
SETUPS = {  # args, servers, GPUs, CPUs, memory, time limit
    "single": ("--edit-tools --max-turns 200", 1, 2, 12, "60G", "03:00:00"),
    "L6": ("--topology agent-driven --comm none --wal-level L6", 2, 4, 16, "100G", "03:30:00"),
    "L7": ("--topology agent-driven --comm none --wal-level L7", 1, 2, 12, "60G", "04:00:00"),
    # added 2026-12-01 (user): L6 with function-level claims instead of file-level ones; everything else as L6
    "L6fn": ("--topology agent-driven --comm none --wal-level L6 --lock-grain function", 2, 4, 16, "100G", "03:30:00"),
}
jobs = []
for i in range(1, 6):
    run = f"ow{i:02d}"
    for setup, (args, servers, gpus, cpus, mem, limit) in SETUPS.items():
        if setup == "L7" and i % 2 == 0:
            args += " --seq-reverse"
        for off in range(0, 50, 10):
            name = f"{setup}-{run}-{off:02d}"
            (out / f"{name}.txt").write_text(f"{COMMON} {args} --offset {off} --limit 10 --tag {run}\n")
            jobs.append(f"{name}\t{servers}\t{gpus}\t{cpus}\t{mem}\t{limit}")
(out / "jobs.tsv").write_text("\n".join(jobs) + "\n")
print(len(jobs), "suite files in", out)
