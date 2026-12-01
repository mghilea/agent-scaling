"""Extra numbers for the team-vs-single experiment (runs ow01-ow05) and its shared-server L6 control (sh01-sh05):
per-setup time breakdown (each agent's span, overlap, lock waits) and L6 with a server per agent vs shared servers.

    python analysis/cb_own_extra.py

Only ids and numbers are read."""
import glob, json, random, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
INFRA = ("error: CalledProcessError: Command '['apptainer'", "error: RuntimeError: building ")


def rows(kind, tags):
    out = []
    for tag in tags:
        for d in glob.glob(str(ROOT / "runs" / f"*-{kind}-ctx128k-cooperbench-flash-gpt-oss-120b-{tag}")):
            f = Path(d, "results.jsonl")
            for l in (open(f) if f.exists() else []):
                r = json.loads(l)
                if not str(r["stop"]).startswith(INFRA):
                    out.append((Path(d), r))
    return out


def spans(tr):
    s = {}
    for e in tr["events"]:
        if e["kind"] == "active": s.setdefault(e["agent"], [float(e["t"]), None])
        if e["kind"] == "idle" and e["agent"] in s: s[e["agent"]][1] = float(e["t"])
    return sorted(b - a for a, b in s.values() if b is not None)


OW = [f"ow0{i}" for i in range(1, 6)]
SH = [f"sh0{i}" for i in range(1, 6)]
print("time per task (means, minutes)")
for name, kind, tags in (("L6 own servers", "agent-driven-none-L6-rc", OW), ("L6fn own servers", "agent-driven-none-L6-fn-rc", OW),
                         ("L7 own servers", "agent-driven-none-L7-rc", OW),
                         ("L6 shared", "agent-driven-none-L6-rc", SH)):
    t = {"team": [], "short": [], "long": [], "wait": [], "overlap": [], "model": []}
    for d, r in rows(kind, tags):
        tr = json.load(open(d / "traces" / f"{r['id']}.json"))
        sp = spans(tr)
        if len(sp) != 2: continue
        c = r["comm"]
        t["team"].append(c["team_seconds"] / 60); t["short"].append(sp[0] / 60); t["long"].append(sp[1] / 60)
        t["wait"].append(sum(float(e.get("waited", 0)) for e in tr["events"] if e["kind"] == "wal_wait") / 60)
        t["overlap"].append(c.get("overlap", 0)); t["model"].append(sum(c.get("model_seconds", {}).values()) / 60)
    print(f"  {name:15s} n={len(t['team'])}: team {st.mean(t['team']):.1f} (median {st.median(t['team']):.1f}), agents {st.mean(t['short']):.1f} + "
          f"{st.mean(t['long']):.1f}, lock waits {st.mean(t['wait']):.1f}, both working {st.mean(t['overlap']):.0%}, model {st.mean(t['model']):.1f}")
s = rows("sas-et-rc", OW)
print(f"  single          n={len(s)}: work {st.mean(r['work_seconds'] for _, r in s)/60:.1f} (median {st.median(r['work_seconds'] for _, r in s)/60:.1f}), "
      f"model {st.mean(r['model_seconds'] for _, r in s)/60:.1f}")

print("\nL6: a server per agent vs shared servers (same budget)")
by = {}
for label, tags in (("own", OW), ("shared", SH)):
    rs = rows("agent-driven-none-L6-rc", tags)
    by[label] = {}
    for _, r in rs:
        by[label].setdefault(r["id"], []).append(float(bool(r["correct"])))
    c = [r["comm"] for _, r in rs]
    print(f"  {label:6s} {len(rs)} task runs: solved {st.mean(bool(r['correct']) for _, r in rs):.1%}, crossed {st.mean(x['crossed_edits'] for x in c):.2f}, "
          f"overwrites {st.mean(x['overwrites'] for x in c):.2f}, conflict refusals {st.mean(x.get('wal_refused_no_conflict', 0) for x in c):.2f}, "
          f"team time {st.mean(x['team_seconds'] for x in c)/60:.1f} min")
ids = sorted(set(by["own"]) & set(by["shared"])); rng = random.Random(0)
d = [st.mean(by["own"][i]) - st.mean(by["shared"][i]) for i in ids]
bs = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(10000))
print(f"  paired own - shared, solved: {st.mean(d)*100:+.1f} points [{bs[250]*100:+.1f}, {bs[9749]*100:+.1f}] over {len(ids)} tasks")
