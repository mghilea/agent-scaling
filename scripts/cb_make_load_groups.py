"""Heavy and separable groups of 4 and 6 features, matched to the medium groups (cooperbench/subsets/cpl4_medium.json,
cpl6_medium.json; scripts/cb_make_cpl_groups.py), for the load experiment at team sizes 2, 4 and 6 (user, 2026-12-12;
teams of 2 use the pair sets cpl_heavy, cpl_medium and cpl_sep of scripts/cb_make_coupling_subsets.py).

- heavy:     every pair of the group is heavy (the pair definition of cpl_heavy: the same files, and a hunk of each in
             the same function or a merge conflict). Each medium group gets one from its own task: the heavy group with
             the most features in common with it (ties: the features used least so far), each heavy group at most once;
             a medium group whose task has none left gets one from another task (the task used least so far).
- separable: n features from n different codebases, each in its own repository side by side (MultiWorkspace). Each
             medium group's first feature, with n - 1 features from other codebases (seeded; the codebases used
             least so far, in each the feature used least, the medium and heavy groups' features first).
So each set has as many groups as the medium set (30 of 4, 18 of 6) and, as far as the tasks allow, the same tasks
and features. Valid features only: each reference passes its own tests and (heavy) the task's combined reference
(scripts/cb_gold_check.py results: cpl_all and big_all).

    python scripts/cb_make_load_groups.py   # writes cooperbench/subsets/cpl{4,6}_{heavy,sep}.json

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
SUBSETS = ROOT / "cooperbench" / "subsets"
DATA = Path(os.environ.get("COOPERBENCH_SRC", f"/scratch/{os.environ.get('USER', 'mg3117')}/cooperbench-src")) / "dataset"
SEED = 13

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
conflict = {(r["repo"], r["task_id"], min(r["f1"], r["f2"]), max(r["f1"], r["f2"])): r["has_conflict"]
            for r in json.load(open(DATA / "gold_conflict_report.json"))["all_results"]}


def hunks(repo, task, f):
    """file -> [enclosing function of each hunk, from its header]"""
    out, cur = {}, None
    for line in open(DATA / repo / f"task{task}" / f"feature{f}" / "feature.patch", errors="replace"):
        if line.startswith("diff --git"):
            cur = line.split(" b/", 1)[1].strip()
            out.setdefault(cur, [])
        elif line.startswith("@@") and cur:
            out[cur].append(re.match(r"@@ -\d+(?:,\d+)? \+\S+ @@ ?(.*)", line).group(1).strip())
    return out


def heavy_pair(repo, task, a, b, H):
    if set(H[a]) != set(H[b]):
        return False
    same_fn = any(x and x == y for f in H[a] for x in H[a][f] for y in H[b][f])
    return same_fn or conflict.get((repo, task, min(a, b), max(a, b)), False)


def valid(repo, task, f, combined=True):
    return own.get((repo, task, f)) is True and (not combined or together.get((repo, task, f)) is True)


tasks = sorted({(r, t) for r, t, _ in own})
rng = random.Random(SEED)
for n in (4, 6):
    medium = [(t["repo"], t["task_id"], g) for t in json.load(open(SUBSETS / f"cpl{n}_medium.json"))["tasks"]
              for g in t["groups"]]
    # ---- heavy ------------------------------------------------------------------------------------------------
    heavy_groups = {}
    for repo, task in tasks:
        fs = [f for f in sorted({f for r, t, f in own if (r, t) == (repo, task)}) if valid(repo, task, f)]
        H = {f: hunks(repo, task, f) for f in fs}
        hp = {p: heavy_pair(repo, task, *p, H) for p in itertools.combinations(fs, 2)}
        gs = [g for g in itertools.combinations(fs, n) if all(hp[p] for p in itertools.combinations(g, 2))]
        rng.shuffle(gs)
        if gs:
            heavy_groups[(repo, task)] = gs
    used, seen, heavy, task_use = set(), Counter(), [], Counter()
    for repo, task, g in medium:
        key = (repo, task)
        options = [h for h in heavy_groups.get(key, []) if (key, h) not in used]
        if not options:   # another task's: the one used least so far (ties: most heavy groups left)
            key = min((k for k in heavy_groups if any((k, h) not in used for h in heavy_groups[k])),
                      key=lambda k: (task_use[k], -sum((k, h) not in used for h in heavy_groups[k])))
            options = [h for h in heavy_groups[key] if (key, h) not in used]
        h = max(options, key=lambda h: (len(set(h) & set(g)) if key == (repo, task) else 0,
                                        -sum(seen[(key, f)] for f in h)))
        used.add((key, h))
        task_use[key] += 1
        seen.update((key, f) for f in h)
        heavy.append((key, list(h)))
    by = {}
    for (repo, task), h in heavy:
        by.setdefault((repo, task), []).append(h)
    (SUBSETS / f"cpl{n}_heavy.json").write_text(json.dumps({
        "description": f"Heavy coupling, {n} features: every pair the same files and a function in common, matched to "
                       f"cpl{n}_medium (scripts/cb_make_load_groups.py). Feature ids only.",
        "tasks": [{"repo": r, "task_id": t, "groups": gs} for (r, t), gs in sorted(by.items())]}, indent=1))
    same_task = sum(k == (r, t) for (k, _), (r, t, _) in zip(heavy, medium))
    shared = sum(len(set(h) & set(g)) for (k, h), (r, t, g) in zip(heavy, medium) if k == (r, t))
    print(f"cpl{n}_heavy: {len(heavy)} groups, {same_task} in the medium group's task, {shared} of "
          f"{n * len(medium)} features shared with it;", {f"{r.removesuffix('_task')}-{t}": len(v) for (r, t), v in sorted(by.items())})
    # ---- separable --------------------------------------------------------------------------------------------
    preferred = {(r, t, f) for r, t, g in medium for f in g} | {(*k, f) for k, h in heavy for f in h}
    pool = sorted((r, t, f) for (r, t, f) in own if valid(r, t, f, combined=False))
    rng.shuffle(pool)
    use, repo_use, sep = Counter(), Counter(), []
    for repo, task, g in medium:
        parts, repos = [(repo, task, g[0])], {repo}
        use[(repo, task, g[0])] += 1
        repo_use[repo] += 1
        for _ in range(n - 1):   # the codebase used least, then its feature used least
            c = min((p for p in pool if p[0] not in repos), key=lambda p: (repo_use[p[0]], use[p], p not in preferred))
            parts.append(c)
            repos.add(c[0])
            use[c] += 1
            repo_use[c[0]] += 1
        sep.append(parts)
    (SUBSETS / f"cpl{n}_sep.json").write_text(json.dumps({
        "description": f"Separable, {n} features: from {n} different codebases, each in its own repository side by side, "
                       f"matched to cpl{n}_medium (scripts/cb_make_load_groups.py). Feature ids only.",
        "multi": [{"parts": [{"repo": r, "task_id": t, "feature": f} for r, t, f in parts]} for parts in sep]}, indent=1))
    print(f"cpl{n}_sep: {len(sep)} groups, codebases used", dict(Counter(p[0].removesuffix('_task') for s in sep for p in s)),
          "| features used more than once:", sum(v > 1 for v in use.values()))
