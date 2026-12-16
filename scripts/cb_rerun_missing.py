"""Rerun only the tasks a suite job didn't finish (e.g. cut short when the home quota filled, 2026-12-15).

For each job name, reads its suite file (one agent.py command line per part), finds the tasks of each part (the
subset's order, --offset/--limit) that have no result yet under that run kind and tag, and writes a new suite file
whose lines are the same commands plus --only <missing ids>, with a jobs.tsv line copied from the original (named
<name>-<suffix>). A task that errored before its agents started (its image couldn't be unpacked) counts as missing,
and so does one that failed because the disk was full (OSError Errno 28: no agents ran, nothing was scored).
analysis/cb_ladder.py then reads the new runs with the old ones (same kind and tag).

    python scripts/cb_rerun_missing.py --suite suites/cb-load-l6srel --out suites/cb-load-rerun \
        --kind agent-driven-none-L6-fnx-ttl60-imp-coe-rot-slog-srel-rc-cpa128k-sim h6-L6srel-ld04 ...
    DIR=suites/cb-load-rerun bash scripts/cb_submit_own.sh <name filter>

Only ids are read (CooperBench's dataset license is unknown).
"""
import argparse
import glob
import json
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INFRA = ("error: CalledProcessError: Command '['apptainer'", "error: RuntimeError: building ")  # as in cb_ladder.py
REDO = INFRA + ("error: OSError: [Errno 28]",)  # also rerun: the home quota was full (2026-12-15)


def subset_ids(subset):
    """Task ids in the subset's order, as cooperbench_bench.load_tasks makes them (our subsets only)."""
    spec = json.load(open(ROOT / "cooperbench" / "subsets" / f"{subset}.json"))
    ids = [f"{t['repo']}-{t['task_id']}-" + "-".join(f"f{f}" for f in fs)
           for t in spec.get("tasks", []) for fs in (t.get("pairs") or t.get("groups") or [])]
    ids += ["+".join(f"{p['repo']}-{p['task_id']}-f{p['feature']}" for p in m["parts"]) for m in spec.get("multi", [])]
    return ids


def done_ids(kind, subset, tag):
    done = set()
    for d in glob.glob(str(ROOT / "runs" / f"*-{kind}-cooperbench-{subset}-gpt-oss-120b-{tag}")):
        res = Path(d, "results.jsonl")
        for line in (open(res) if res.exists() else []):
            r = json.loads(line)
            if not str(r["stop"]).startswith(REDO):
                done.add(r["id"])
    return done


def opt(words, name, default=None):
    return words[words.index(name) + 1] if name in words else default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", required=True, help="the run folders' kind, e.g. agent-driven-none-L6-...-cpa128k-sim")
    ap.add_argument("--suffix", default="r1")
    ap.add_argument("names", nargs="+")
    a = ap.parse_args()
    suite, out = ROOT / a.suite, ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    jobs = {line.split("\t")[0]: line.rstrip("\n").split("\t") for line in open(suite / "jobs.tsv")}
    for name in a.names:
        lines, missing_total = [], 0
        for cmd in open(suite / f"{name}.txt").read().splitlines():
            if not cmd.strip():
                continue
            w = shlex.split(cmd)
            subset, tag = opt(w, "--subset"), opt(w, "--tag")
            off, lim = int(opt(w, "--offset", 0)), opt(w, "--limit")
            ids = subset_ids(subset)[off:]
            ids = ids[:int(lim)] if lim else ids
            missing = [i for i in ids if i not in done_ids(a.kind, subset, tag)]
            missing_total += len(missing)
            if missing:
                lines.append(f"{cmd} --only {','.join(missing)}")
        new = f"{name}-{a.suffix}"
        print(f"{name}: {missing_total} tasks missing in {len(lines)} parts -> {a.out}/{new}.txt")
        if lines:
            (out / f"{new}.txt").write_text("\n".join(lines) + "\n")
            row = [new] + jobs[name][1:]
            tsv = out / "jobs.tsv"
            old = [l for l in (open(tsv).read().splitlines() if tsv.exists() else []) if l.split("\t")[0] != new]
            tsv.write_text("\n".join(old + ["\t".join(row)]) + "\n")


if __name__ == "__main__":
    main()
