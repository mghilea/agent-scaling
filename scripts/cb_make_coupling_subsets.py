"""Three coupling levels of feature pairs (user, 2026-12-07), matched feature by feature:

- heavy:     the two features change the same files and a function in common (CooperBench pairs whose reference
             solutions touch the same set of files, with a hunk of each in the same function or a merge conflict);
- medium:    some files in common, some not (pairs whose references share some files but not all: CooperBench has 61);
- separable: completely different files: the two features come from different codebases, each worked on in its own
             repository, side by side (cooperbench_bench.MultiWorkspace).

Built around the medium pairs, the rarest. Each medium pair (A, B) has an anchor feature A with a heavy partner C in
the same task, so the heavy pair is (A, C) (each heavy pair used once); its separable pair is (A, B') with B' the other feature of a medium pair from
a different codebase (a seeded permutation), so the separable set has the medium set's features. Every pair keeps the
anchor of its medium pair: compare the three sets pair by pair (triplets), or the anchors' own pass rates.

Valid pairs only: each feature's reference passes its own tests, and (heavy, medium) both pass under the task's
combined reference (scripts/cb_gold_check.py: --subset cpl_all for the medium codebases' tasks; big_all for outlines
1706). At most CAP medium pairs per task, chosen to cover as many different features as they can.

    python scripts/cb_make_coupling_subsets.py   # writes cooperbench/subsets/cpl_{heavy,medium,sep}.json, analysis/cb_cpl_sets.json

Ids and numbers only (the dataset's license is unknown).
"""
import glob
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path("/scratch/mg3117/cooperbench-src/dataset")
OUT = ROOT / "cooperbench" / "subsets"
CAP = int(sys.argv[sys.argv.index("--cap") + 1]) if "--cap" in sys.argv else 5
SEED = 7


def hunks(repo, task, f):
    """file -> [(first, last original line, enclosing function from the hunk header)]"""
    out, cur = {}, None
    for line in open(DATA / repo / f"task{task}" / f"feature{f}" / "feature.patch", errors="replace"):
        if line.startswith("diff --git"):
            cur = line.split(" b/", 1)[1].strip()
            out.setdefault(cur, [])
        elif line.startswith("@@") and cur:
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+\S+ @@ ?(.*)", line)
            a, n = int(m.group(1)), int(m.group(2) or 1)
            out[cur].append((a, a + max(n, 1), m.group(3).strip()))
    return out


# ---- the reference checks ----------------------------------------------------------------------------------------
own, together = {}, {}   # (repo, task, f) -> passes alone; (repo, task, f) -> passes under the combined reference
for fn in glob.glob(str(ROOT / "analysis" / "cb_gold_check_cpl_all_*.json")) + \
        glob.glob(str(ROOT / "analysis" / "cb_gold_check_big_all_*.json")):
    for row in json.load(open(fn)):
        m = re.match(r"(.+_task)-(\d+)-((?:f\d+-?)+)$", row["id"])
        repo, task = m.group(1), int(m.group(2))
        fs = [int(x) for x in re.findall(r"f(\d+)", m.group(3))]
        for i, f in enumerate(fs):
            own[(repo, task, f)] = row.get(f"f{f}_own") is True
            comb = row.get("combined")
            together[(repo, task, f)] = isinstance(comb, list) and comb[i] is True

report = json.load(open(DATA / "gold_conflict_report.json"))["all_results"]
heavy, medium = defaultdict(list), defaultdict(list)   # (repo, task) -> [(f1, f2)]
for r in report:
    repo, task, f1, f2 = r["repo"], r["task_id"], r["f1"], r["f2"]
    if not all(own.get((repo, task, f)) and together.get((repo, task, f)) for f in (f1, f2)):
        continue
    a, b = hunks(repo, task, f1), hunks(repo, task, f2)
    shared = set(a) & set(b)
    if not shared:
        continue
    same_fn = any(x[2] and x[2] == y[2] for f in shared for x in a[f] for y in b[f])
    if set(a) == set(b) and (same_fn or r["has_conflict"]):
        heavy[(repo, task)].append((f1, f2))
    elif set(a) != set(b):
        medium[(repo, task)].append((f1, f2))

rng = random.Random(SEED)


def partners(key, f):
    return sorted(g for p in heavy[key] if f in p for g in p if g != f)


triplets = []
for key in sorted(medium):
    pairs = [p for p in medium[key] if partners(key, p[0]) or partners(key, p[1])]
    rng.shuffle(pairs)
    chosen, seen = [], Counter()
    while pairs and len(chosen) < CAP + 3:   # cover as many different features as possible (extras: some find no heavy pair)
        p = min(pairs, key=lambda q: (seen[q[0]] + seen[q[1]]))
        pairs.remove(p)
        chosen.append(p)
        seen.update(p)
    used_heavy = set()   # every heavy pair at most once: no set has a pair twice
    for f1, f2 in chosen:
        options = [(a, c) for a in (f1, f2) for c in partners(key, a)
                   if c not in (f1, f2) and tuple(sorted((a, c))) not in used_heavy]
        if not options:
            continue
        a, c = rng.choice(options)
        b = f2 if a == f1 else f1
        used_heavy.add(tuple(sorted((a, c))))
        triplets.append({"repo": key[0], "task_id": key[1], "anchor": a, "medium": [f1, f2], "other": b,
                         "heavy": sorted((a, c))})
        if sum(t["task_id"] == key[1] and t["repo"] == key[0] for t in triplets) == CAP:
            break

# separable: each anchor with another triplet's medium partner from a different codebase (a seeded permutation)
for attempt in range(10000):
    perm = list(range(len(triplets)))
    rng.shuffle(perm)
    if all(triplets[i]["repo"] != triplets[j]["repo"] for i, j in enumerate(perm)):
        break
else:
    sys.exit("no permutation pairs every anchor with another codebase")
for i, j in enumerate(perm):
    t, u = triplets[i], triplets[j]
    t["sep"] = [{"repo": t["repo"], "task_id": t["task_id"], "feature": t["anchor"]},
                {"repo": u["repo"], "task_id": u["task_id"], "feature": u["other"]}]


def pair_subset(name, key, description):
    by = defaultdict(list)
    for t in triplets:
        by[(t["repo"], t["task_id"])].append(t[key])
    (OUT / f"{name}.json").write_text(json.dumps({"description": description, "tasks": [
        {"repo": r, "task_id": k, "pairs": ps} for (r, k), ps in sorted(by.items())]}, indent=1))


pair_subset("cpl_heavy", "heavy", "Heavy coupling: the same files, a function in common (scripts/cb_make_coupling_subsets.py). "
            "Feature ids only.")
pair_subset("cpl_medium", "medium", "Medium coupling: some files in common, some not (scripts/cb_make_coupling_subsets.py). "
            "Feature ids only.")
(OUT / "cpl_sep.json").write_text(json.dumps({
    "description": "Separable: two features from different codebases, each in its own repository side by side "
                   "(scripts/cb_make_coupling_subsets.py). Feature ids only.",
    "multi": [{"parts": t["sep"]} for t in sorted(triplets, key=lambda t: (t["repo"], t["task_id"]))]}, indent=1))
(ROOT / "analysis" / "cb_cpl_sets.json").write_text(json.dumps(triplets, indent=1))

print(f"{len(triplets)} triplets (CAP {CAP} medium pairs per task)")
for key, n in sorted(Counter((t["repo"], t["task_id"]) for t in triplets).items()):
    print(f"  {key[0]:28s} {key[1]:6d}  {n} triplets  (valid: {len(medium[key])} medium, {len(heavy[key])} heavy pairs)")
missing = sorted({(r["repo"], r["task_id"]) for r in report if (r["repo"], r["task_id"], r["f1"]) not in own})
print("tasks without reference checks:", len(missing))
