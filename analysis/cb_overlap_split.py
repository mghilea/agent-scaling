"""Team vs single (runs ow01-ow05) split by how much the two features' reference solutions share files: tasks where they
touch disjoint files (separable work) vs the same files (coupled work). Solved, time, paired differences.
Reads file paths of the reference patches only (no task contents printed)."""
import glob, json, random, re, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
D = Path("/scratch/mg3117/cooperbench-src/dataset")
KIND = {"single": "sas-et-rc", "L6": "agent-driven-none-L6-rc", "L7": "agent-driven-none-L7-rc"}
def hunks(repo, task, f):
    """file -> [(start, end)] of the original lines each hunk of the reference patch changes"""
    out, cur = {}, None
    for l in open(D / repo / f"task{task}" / f"feature{f}" / "feature.patch"):
        if l.startswith("diff --git"):
            cur = l.split(" b/", 1)[1].strip(); out.setdefault(cur, [])
        elif l.startswith("@@") and cur:
            m = re.match(r"@@ -(\d+)(?:,(\d+))? ", l)
            a, n = int(m.group(1)), int(m.group(2) or 1)
            out[cur].append((a, a + max(n, 1)))
    return out
res = {k: {} for k in KIND}
for k, kind in KIND.items():
    for d in glob.glob(str(ROOT / "runs" / f"*-{kind}-ctx128k-cooperbench-flash-gpt-oss-120b-ow0[1-5]")):
        for l in open(Path(d, "results.jsonl")):
            r = json.loads(l)
            t = (r.get("comm") or {}).get("team_seconds") or r.get("work_seconds")
            res[k].setdefault(r["id"], []).append((float(bool(r["correct"])), t / 60))
group = {}
for tid in res["single"]:
    m = re.match(r"(.+_task)-(\d+)-f(\d+)-f(\d+)$", tid)
    a, b = hunks(m.group(1), m.group(2), m.group(3)), hunks(m.group(1), m.group(2), m.group(4))
    near = any(x0 <= y1 + 10 and y0 <= x1 + 10 for f in set(a) & set(b) for x0, x1 in a[f] for y0, y1 in b[f])
    group[tid] = "same region of a file" if near else "different parts of the files"
rng = random.Random(0)
def boot(xs):
    bs = sorted(st.mean(rng.choices(xs, k=len(xs))) for _ in range(5000))
    return f"{st.mean(xs)*100:+5.1f} [{bs[125]*100:+5.1f}, {bs[4874]*100:+5.1f}]"
for g in ("different parts of the files", "same region of a file"):
    ids = [i for i in group if group[i] == g]
    print(f"\n{g}: {len(ids)} tasks")
    for k in KIND:
        sv = [x for i in ids for x, _ in res[k].get(i, [])]; tm = [t for i in ids for _, t in res[k].get(i, [])]
        print(f"  {k:6s} solved {st.mean(sv):.0%}, time mean {st.mean(tm):.1f} min, median {st.median(tm):.1f}")
    for a, b in (("L6", "single"), ("L7", "single"), ("L6", "L7")):
        d = [st.mean(x for x, _ in res[a][i]) - st.mean(x for x, _ in res[b][i]) for i in ids if i in res[a] and i in res[b]]
        dt = [st.mean(t for _, t in res[a][i]) - st.mean(t for _, t in res[b][i]) for i in ids if i in res[a] and i in res[b]]
        print(f"  {a}-{b:6s} solved {boot(d)} pts, time {st.mean(dt):+.1f} min")
