"""Medium-coupled groups of 4 and 6 features, for teams of 4 and 6 at the medium coupling level (user, 2026-12-08).

A group is medium-coupled when every feature shares a file with another feature of the group, but not every feature
touches the same files (the pair definition of cooperbench/subsets/cpl_medium.json, extended to groups). Only features
whose references pass their own tests and the task's combined reference (scripts/cb_gold_check.py results: cpl_all
and big_all). Medium groups are rare: over the 18 checked tasks there are 99 of 4 features (9 tasks), 29 of 6 (3 tasks)
and 1 of 8. At most CAP[n] groups per task, chosen (seeded) to spread the features as evenly as they can.

    python scripts/cb_make_cpl_groups.py   # writes cooperbench/subsets/cpl4_medium.json, cpl6_medium.json

Ids only (the dataset's license is unknown).
"""
import glob
import itertools
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("COOPERBENCH_SRC", f"/scratch/{os.environ.get('USER', 'mg3117')}/cooperbench-src")) / "dataset"
CAP = {4: 4, 6: 10}
SEED = 11

own, together = {}, {}
for fn in glob.glob(str(ROOT / "analysis" / "cb_gold_check_cpl_all_*.json")) + \
        glob.glob(str(ROOT / "analysis" / "cb_gold_check_big_all_*.json")):
    for row in json.load(open(fn)):
        m = re.match(r"(.+_task)-(\d+)-((?:f\d+-?)+)$", row["id"])
        repo, task = m.group(1), int(m.group(2))
        for i, f in enumerate(int(x) for x in re.findall(r"f(\d+)", m.group(3))):
            own[(repo, task, f)] = row.get(f"f{f}_own") is True
            comb = row.get("combined")
            together[(repo, task, f)] = isinstance(comb, list) and comb[i] is True


def files(repo, task, f):
    patch = DATA / repo / f"task{task}" / f"feature{f}" / "feature.patch"
    return {line.split(" b/", 1)[1].strip() for line in open(patch, errors="replace") if line.startswith("diff --git")}


def medium(group, F):
    union = set().union(*(F[f] for f in group))
    return all(any(F[a] & F[b] for b in group if b != a) for a in group) and any(F[f] != union for f in group)


rng = random.Random(SEED)
tasks = sorted({(r, t) for r, t, _ in own})
for n, cap in CAP.items():
    out, counts = [], {}
    for repo, task in tasks:
        fs = sorted(f for (r, t, f) in own if (r, t) == (repo, task) and own[(r, t, f)] and together[(r, t, f)])
        F = {f: files(repo, task, f) for f in fs}
        groups = [g for g in itertools.combinations(fs, n) if medium(g, F)]
        rng.shuffle(groups)
        chosen, seen = [], Counter()
        while groups and len(chosen) < cap:   # spread the features: the group whose features were used least
            g = min(groups, key=lambda g: sum(seen[f] for f in g))
            groups.remove(g)
            chosen.append(list(g))
            seen.update(g)
        if chosen:
            out.append({"repo": repo, "task_id": task, "groups": chosen})
            counts[f"{repo.removesuffix('_task')}-{task}"] = len(chosen)
    (ROOT / "cooperbench" / "subsets" / f"cpl{n}_medium.json").write_text(json.dumps({
        "description": f"Medium coupling, {n} features: each shares a file with another, not all touch the same files "
                       "(scripts/cb_make_cpl_groups.py). Feature ids only.", "tasks": out}, indent=1))
    print(f"cpl{n}_medium: {sum(counts.values())} groups", counts)
