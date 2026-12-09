"""Do the locks stifle the team's parallelism? (user, 2026-12-09) Where each agent's time goes, from the traces of the
concurrent teams on the simulated clock (dedicated-server seconds), with no locks (L1), file locks (L6) and enforced
function locks (L6fnx); and how long claims are held after their last edit, with what a shorter claim lifetime would
have saved.

    python3 analysis/cb_locks.py                    # the coupling runs (cp01-cp05, a 131k window split among the team)
    python3 analysis/cb_locks.py --scale            # teams of 4 and 8 (sx01-sx05: L6 file locks, L6fn function locks allowed)

An agent's time, from its start to its last action, goes to the action that ends each stretch (the model call that
chose it, then running it):
  work      bash and edits (and the final reply)
  protocol  the log's own calls: wal_intend, wal_read, wal_regions, and edits or intents refused for a rule other
            than a conflict (no intent claiming it, unread entries)
  conflict  a call refused because a teammate's claim covers it
  wait      wal_wait: the call, and the time blocked until the claim was freed (or the wait timed out)
and after its last action it is done, waiting for the team to finish (finished). Parallelism: agent-seconds not blocked
and not finished, over the team's time (2 at most for a pair).

Claims: each (agent, target) from the intent that claims it to its release (a later intent without it, the agent
stopping, or 600 s without an edit). Hold after the last edit: the part of that time after the claim's last edit.
TTL X: the waits and conflicts that fell where a claim had gone X seconds without an edit under it, i.e. that a claim
lifetime of X seconds (instead of 600) would have avoided (not counting the re-claims it would cost).
"""
import glob
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCALE = "--scale" in sys.argv
TAGS = [f"sx{i:02d}" for i in range(1, 6)] if SCALE else [f"cp{i:02d}" for i in range(1, 6)]
SUBSETS = ["big4", "big8"] if SCALE else ["cpl_heavy", "cpl_medium", "cpl_sep"]
BUDGET = "cpa128k" if SCALE else "ctx128k"
SETUPS = {"L1": "agent-driven-none-L1-rc", "L6": "agent-driven-none-L6-rc",
          **({"L6fn": "agent-driven-none-L6-fn-rc"} if SCALE else {"L6fnx": "agent-driven-none-L6-fnx-rc",
                                                                   "L6rel": "agent-driven-none-L6-ttl60-rel-rc",
                                                                   "L6fnxrel": "agent-driven-none-L6-fnx-ttl60-rel-imp-rc"}),
          **({"L0": "agent-driven-none-rc"} if SCALE else {})}
TTLS = (30, 60, 120, 300)
CONFLICT = ("no_conflict", "no_redo")
CLAIM = re.compile(r"(agent_\d+)'s open claim repo\.edit (\S+)")


def tasks(kind, subset):
    """{task id: (run dir, result)}: the latest run of each task per tag, infrastructure errors left out."""
    out = []
    for tag in TAGS:
        rows = {}
        for d in sorted(glob.glob(str(ROOT / "runs" / f"*-{kind}-{BUDGET}-sim-cooperbench-{subset}-gpt-oss-120b-{tag}"))):
            for line in open(Path(d) / "results.jsonl") if (Path(d) / "results.jsonl").exists() else []:
                r = json.loads(line)
                if r.get("comm", {}).get("sim_clock") and not str(r.get("stop", "")).startswith("error: "):
                    rows[r["id"]] = (Path(d), r)
        out += [(tag, i, d, r) for i, (d, r) in rows.items()]
    return out


def holds(log, end):
    """[(owner, target, start, stop, [edit times])] from the log's intents, releases and changes."""
    held, done = {}, []  # (owner, target) -> [start, edits]
    for e in sorted(log, key=lambda e: e["id"]):
        if e["kind"] == "intent":
            now = {c["target"] for c in e.get("claims") or []}
            for (o, tg) in [k for k in held if k[0] == e["agent"] and k[1] not in now]:
                s, ed = held.pop((o, tg))
                done.append((o, tg, s, e["t"], ed))
            for tg in now:
                held.setdefault((e["agent"], tg), [e["t"], []])
        elif e["kind"] == "release":
            k = (e["owner"], e["claim"].removeprefix("repo.edit "))
            if k in held:
                s, ed = held.pop(k)
                done.append((*k, s, e["t"], ed))
        elif e["kind"] == "change":
            for tg in e.get("ids") or []:
                if (e["agent"], tg) in held:
                    held[(e["agent"], tg)][1].append(e["t"])
    done += [(o, tg, s, max(end, s), ed) for (o, tg), (s, ed) in held.items()]
    return done


def expired(hold, ttl):
    """The stretches of a hold in which its claim had gone ttl seconds without an edit."""
    _, _, s, e, ed = hold
    marks = [s, *sorted(ed), e]
    return [(a + ttl, b) for a, b in zip(marks, marks[1:]) if b - a > ttl]


def overlap(a, b, spans):
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y in spans)


def per_task(d, r):
    tr = json.load(open(d / "traces" / f"{r['id']}.json"))
    T = r["comm"]["team_seconds"]
    agents = list(tr["features"])
    ev = defaultdict(list)
    for e in sorted(tr["events"], key=lambda e: e["seq"]):
        ev[e["agent"]].append(e)
    hs = holds(tr.get("wal_log") or [], T)
    by_key = defaultdict(list)
    for h in hs:
        by_key[(h[0], h[1])].append(h)
    time = Counter()
    saved = Counter()
    n_conf = n_wait = 0
    for a in agents:
        prev, last_claim = 0.0, None
        for e in ev[a]:
            dt = max(0.0, e["t"] - prev)
            prev = max(prev, e["t"])
            k = e["kind"]
            if k == "wal_wait":
                n_wait += 1
                w = min(e["waited"], dt)
                time["wait_blocked"] += w
                time["wait_call"] += dt - w
                # what it waited on: a teammate's claim released as the wait ended (it was freed), else the claim it
                # was last refused on; with several, the wait ends only when all are past a shorter lifetime
                freed = [h for h in hs if h[0] != a and e.get("free") and abs(h[3] - e["t"]) < 1.0]
                on = freed or (by_key[last_claim] if last_claim else [])
                if on and w > 0:
                    for ttl in TTLS:
                        saved[f"wait{ttl}"] += min(overlap(e["t"] - w, e["t"], expired(h, ttl)) for h in on)
                    saved["wait_attributed"] += w
            elif k == "wal_refused" and e["rule"] in CONFLICT:
                n_conf += 1
                time["conflict"] += dt
                m = CLAIM.search(str(e.get("reason", "")))
                if m:
                    last_claim = (m.group(1), m.group(2))
                    for ttl in TTLS:
                        saved[f"conflict{ttl}"] += dt * any(x <= e["t"] <= y for h in by_key[last_claim]
                                                            for x, y in expired(h, ttl))
                    saved["conflict_attributed"] += dt
            elif k in ("wal_refused", "wal_intend", "wal_read", "wal_release"):
                time["protocol"] += dt
            else:
                time["work"] += dt
        time["finished"] += max(0.0, T - prev)
    busy = time["work"] + time["protocol"] + time["conflict"] + time["wait_call"]
    hold_s = sum(e - s for _, _, s, e, _ in hs)
    after = sum(e - (max(ed) if ed else s) for _, _, s, e, ed in hs)
    no_edit = sum(1 for h in hs if not h[4])
    return {"T": T, "agents": len(agents), "parallelism": busy / T if T else 0, **time,
            "conflicts": n_conf, "waits": n_wait, "calls": r["turns"],
            "log_calls": sum(1 for e in tr["events"] if e["kind"] in ("wal_intend", "wal_read", "wal_wait", "wal_refused")),
            "holds": len(hs), "hold_s": hold_s, "hold_after_s": after, "holds_no_edit": no_edit, **saved}


def main():
    rows, paired = {}, defaultdict(dict)
    for subset in SUBSETS:
        for name, kind in SETUPS.items():
            got = [(tag, i, per_task(d, r)) for tag, i, d, r in tasks(kind, subset)]
            if not got:
                continue
            for tag, i, s in got:
                paired[(subset, tag, i)][name] = s["T"]
            S = [s for _, _, s in got]
            tot = lambda k: sum(s.get(k, 0) for s in S)  # noqa: E731
            agent_s = sum(s["T"] * s["agents"] for s in S)
            blocked = tot("wait_blocked")
            rows[(subset, name)] = {
                "tasks": len(S), "team_min_median": st.median(s["T"] for s in S) / 60,
                "parallelism": tot("parallelism") / len(S),
                **{k: 100 * tot(k) / agent_s for k in ("work", "protocol", "conflict", "wait_call", "wait_blocked", "finished")},
                "conflicts": tot("conflicts") / len(S), "waits": tot("waits") / len(S),
                "blocked_s": blocked / len(S), "log_calls_pct": 100 * tot("log_calls") / tot("calls"),
                "hold_s": tot("hold_s") / max(1, tot("holds")), "hold_after_pct": 100 * tot("hold_after_s") / max(1, tot("hold_s")),
                "holds_no_edit_pct": 100 * tot("holds_no_edit") / max(1, tot("holds")),
                **{f"ttl{x}_pct": 100 * (tot(f"wait{x}") + tot(f"conflict{x}")) / max(1e-9, tot("wait_attributed") + tot("conflict_attributed"))
                   for x in TTLS},
                "lock_s": (blocked + tot("wait_call") + tot("conflict")) / len(S),
                "attributed_pct": 100 * (tot("wait_attributed") + tot("conflict_attributed")) / max(1e-9, blocked + tot("conflict"))}
    print(f"gpt-oss-120b, CooperBench {', '.join(SUBSETS)}, runs {TAGS[0]}-{TAGS[-1]}; concurrent teams on the simulated "
          "clock (dedicated-server time). Share of agent time (agents x team time), %:")
    hdr = (f"{'subset':11s} {'setup':6s} {'tasks':>5s} {'team_m':>6s} {'par':>5s} {'work':>5s} {'proto':>5s} {'confl':>5s} "
           f"{'waitc':>5s} {'blockd':>6s} {'finish':>6s} | {'lock_s':>6s} {'confl#':>6s} {'waits#':>6s} {'log%':>5s} | "
           f"{'hold_s':>6s} {'after%':>6s} {'noedit%':>7s} | " + " ".join(f"{'ttl' + str(x):>6s}" for x in TTLS) + f" {'attr%':>5s}")
    print(hdr)
    for (subset, name), v in rows.items():
        print(f"{subset:11s} {name:6s} {v['tasks']:5d} {v['team_min_median']:6.1f} {v['parallelism']:5.2f} {v['work']:5.1f} "
              f"{v['protocol']:5.1f} {v['conflict']:5.1f} {v['wait_call']:5.1f} {v['wait_blocked']:6.1f} {v['finished']:6.1f} | "
              f"{v['lock_s']:6.1f} {v['conflicts']:6.2f} {v['waits']:6.2f} {v['log_calls_pct']:5.1f} | {v['hold_s']:6.0f} "
              f"{v['hold_after_pct']:6.1f} {v['holds_no_edit_pct']:7.1f} | " + " ".join(f"{v[f'ttl{x}_pct']:6.1f}" for x in TTLS)
              + f" {v['attributed_pct']:5.0f}")
    base = "L0" if SCALE else "L1"
    print(f"\nteam time against no locks ({base}) on the same tasks and runs: median ratio, [tasks]")
    names = [n for n in SETUPS if n != base]
    for subset in SUBSETS:
        for name in names:
            ratios = [v[name] / v[base] for (s, _, _), v in paired.items() if s == subset and name in v and v.get(base)]
            if ratios:
                print(f"  {subset:11s} {name:6s} {st.median(ratios):5.2f}  [{len(ratios)}]")
    (ROOT / "analysis" / f"cb_locks{'_scale' if SCALE else ''}.json").write_text(
        json.dumps({f"{s} {n}": {k: round(x, 3) for k, x in v.items()} for (s, n), v in rows.items()}, indent=1))


if __name__ == "__main__":
    main()
