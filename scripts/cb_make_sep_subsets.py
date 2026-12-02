"""Separable vs tightly coupled feature pairs (user, 2026-12-02), matched by codebase.

    python scripts/cb_make_sep_subsets.py candidates   # writes cooperbench/subsets/{sep,coup}_cand.json, analysis/cb_sep_pairs.json
    python scripts/cb_make_sep_subsets.py final        # after the reference checks: cooperbench/subsets/{sep,coup}.json

CooperBench's gold_conflict_report.json says, for each of the 652 feature pairs of its 30 codebases, whether the two
reference solutions merge cleanly (153) or conflict (499). No pair touches disjoint files: every pair shares a file.
Separable: a clean merge whose changes are in different functions (the enclosing function git names in each hunk
header) and at least MIN_GAP lines apart, the most separated first. Coupled: a merge conflict inside a function both
change. For each codebase with both kinds, up to CAP of each (coupled: a seeded draw), so the sets are matched.

final: a pair stays if each feature's reference passes its own tests and both pass under the codebase's combined
reference (scripts/cb_gold_check.py on the candidate subsets); a codebase keeps as many pairs in each set as both sets
have valid ones, so they stay matched. Ids and numbers only (the dataset's license is unknown).
"""
import glob
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path("/scratch/mg3117/cooperbench-src/dataset")
OUT = ROOT / "cooperbench" / "subsets"
CAP = 5
MIN_GAP = 10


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


def separation(repo, task, f1, f2):
    """(shared files, smallest distance in lines between the two features' hunks in a shared file (None if none),
    whether a hunk of each is in the same enclosing function)."""
    a, b = hunks(repo, task, f1), hunks(repo, task, f2)
    shared = set(a) & set(b)
    dist = [max(0, max(x[0], y[0]) - min(x[1], y[1])) for f in shared for x in a[f] for y in b[f]]
    same_fn = any(x[2] and x[2] == y[2] for f in shared for x in a[f] for y in b[f])
    return len(shared), (min(dist) if dist else None), same_fn


def write(name, pairs, description):
    by = defaultdict(list)
    for repo, task, f1, f2 in pairs:
        by[(repo, task)].append([f1, f2])
    (OUT / f"{name}.json").write_text(json.dumps({"description": description, "tasks": [
        {"repo": r, "task_id": t, "pairs": ps} for (r, t), ps in sorted(by.items())]}, indent=1))
    print(f"{name}: {len(pairs)} pairs over {len(by)} codebases")


if sys.argv[1:] == ["candidates"]:
    report = json.load(open(DATA / "gold_conflict_report.json"))["all_results"]
    by = defaultdict(lambda: {"clean": [], "conflict": []})
    meta = []
    for x in report:
        if x.get("error") or x.get("patch1_apply_failed") or x.get("patch2_apply_failed"):
            continue
        shared, dist, same_fn = separation(x["repo"], x["task_id"], x["f1"], x["f2"])
        p = (x["repo"], x["task_id"], x["f1"], x["f2"])
        if not x["has_conflict"] and not same_fn and (dist is None or dist >= MIN_GAP):
            by[(x["repo"], x["task_id"])]["clean"].append((p, shared, dist))
        elif x["has_conflict"] and same_fn:
            by[(x["repo"], x["task_id"])]["conflict"].append((p, shared, dist))
        meta.append({"id": f"{x['repo']}-{x['task_id']}-f{x['f1']}-f{x['f2']}", "merge_conflict": x["has_conflict"],
                     "shared_files": shared, "min_hunk_distance": dist, "same_function": same_fn})
    rng = random.Random(20261202)
    sep, coup = [], []
    for key in sorted(by):
        clean = sorted(by[key]["clean"], key=lambda c: (c[1], -(c[2] if c[2] is not None else 10 ** 6)))
        n = min(CAP, len(clean), len(by[key]["conflict"]))
        if not n:
            continue
        sep += [c[0] for c in clean[:n]]
        coup += [c[0] for c in rng.sample(by[key]["conflict"], n)]
    (ROOT / "analysis" / "cb_sep_pairs.json").write_text(json.dumps(meta, indent=1))
    write("sep_cand", sep, "Separable candidates: clean merge, different functions, >= 10 lines apart (scripts/cb_make_sep_subsets.py)")
    write("coup_cand", coup, "Coupled candidates: merge conflict inside a function both change, matched by codebase to sep_cand")
    chosen = {f"{r}-{t}-f{a}-f{b}" for r, t, a, b in sep}
    m = [x for x in meta if x["id"] in chosen]
    gaps = sorted(x["min_hunk_distance"] for x in m if x["min_hunk_distance"] is not None)
    print(f"separable candidates: changes {gaps[0]}-{gaps[-1]} lines apart (median {gaps[len(gaps) // 2]}), no shared function")
elif sys.argv[1:] == ["final"]:
    ok = {}
    for f in glob.glob(str(ROOT / "analysis" / "cb_gold_check_*_cand*.json")):
        for row in json.load(open(f)):
            feats = [int(x) for x in re.findall(r"-f(\d+)", row["id"])]
            ok[row["id"]] = all(row.get(f"f{x}_own") is True for x in feats) and isinstance(row.get("combined"), list) \
                and all(row["combined"])
    sets = {}
    for name in ("sep", "coup"):
        spec = json.load(open(OUT / f"{name}_cand.json"))
        sets[name] = defaultdict(list)
        for t in spec["tasks"]:
            for f1, f2 in t["pairs"]:
                pid = f"{t['repo']}-{t['task_id']}-f{f1}-f{f2}"
                if ok.get(pid):
                    sets[name][(t["repo"], t["task_id"])].append((t["repo"], t["task_id"], f1, f2))
    unchecked = [p for n in ("sep", "coup") for t in json.load(open(OUT / f"{n}_cand.json"))["tasks"]
                 for p in t["pairs"] if f"{t['repo']}-{t['task_id']}-f{p[0]}-f{p[1]}" not in ok]
    if unchecked:
        sys.exit(f"{len(unchecked)} candidate pairs have no reference check yet")
    sep, coup = [], []
    for key in sorted(set(sets["sep"]) & set(sets["coup"])):
        n = min(len(sets["sep"][key]), len(sets["coup"][key]))
        sep += sets["sep"][key][:n]
        coup += sets["coup"][key][:n]
    write("sep", sep, "Separable pairs (clean merge, most separated; references pass alone and combined), matched to coup")
    write("coup", coup, "Coupled pairs (merge conflict; references pass alone and combined), matched to sep by codebase")
else:
    sys.exit(__doc__)
