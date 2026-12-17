"""How long each tool call took, from a concurrent team's trace on the simulated clock (user, 2026-12-16: why is
L6srel slower than L6fnxrel?).

Every tool call is one action on the clock, and its events are stamped with the action's start. Matching each agent's
tool calls (its conversation, in order) to the distinct start times of its events gives every action's start; an
action lasts until the agent's next action starts, less the dedicated-server latency of the model calls in between
(vclock.Latency, as cb_ladder). Calls are matched to start times by the kind of event their tool logs; a call that
logs none (wal_regions, an unknown tool name, a call rejected with "[error]" before acting) is folded into the action before
it (such calls take no time). Agents
whose calls and event times don't match one to one are skipped and counted (skipped_agents).

    python analysis/cb_tool_time.py --setups L0,L6,L6srel,L6fnxrel     # the load grid (cb_time_split's options)

Per setup and cell, per task:
- tests: test commands run (cooperbench_team.is_test), test_s: their mean seconds (test_s_med: median), test_min: their
  minutes over all agents; broad: share of test runs naming no test file or test (a whole suite or directory)
- other_bash, other_bash_s, other_bash_min: the same for the other commands; edit_min: edits; wal_min: the log's tools
  (wal_wait included); refused_tests: test commands refused while holding claims (they take ~0 s)
- crit_*: the same minutes for the agent that finished last, which sets the task's time (crit_model_min: its model calls
  at dedicated-server latency; crit_edit_wal_min: edits and log tools; crit_wait_min: wal_wait), over the crit_tasks
  tasks whose last agent was matched. Teams that take turns (L7, real clock; actions_real) sum every agent's turn.
Only ids and numbers are printed (CooperBench's dataset license is unknown).
"""
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cb_time_split as ts  # noqa: E402  (its --tags/--subsets/--setups/--limit apply here too)
import vclock  # noqa: E402

NOT_ACTIONS = {"active", "idle", "unmade_reminder"}
EDITS = {"write_file", "replace_in_file", "delete_file"}
REFUSED_TEST = "[WAL] Refused: you hold claims"
RAN_ERRORS = ("[error] the command timed out", "[error] `old` occurs", "[error] no such file")  # these acted (and logged)
TARGETED = re.compile(r"::|\s-k\s|\s-run\s|(^|[\s/])(test_[^\s/]*|[^\s/]*_test)\.(py|go|js|ts)\b|\.test\.[jt]sx?\b|\.spec\.[jt]sx?\b")


EXPECT = {"execute_bash": {"bash", "wal_refused"}, "replace_in_file": {"edit", "wal_refused"},
          "write_file": {"edit", "wal_refused"}, "delete_file": {"edit", "wal_refused"},
          "wal_intend": {"wal_intend", "wal_refused"}, "wal_read": {"wal_read"}, "wal_wait": {"wal_wait"},
          "wal_release": {"wal_release"}}  # the events a tool's action logs; any other name is an unknown tool


PRIMARY = set().union(*EXPECT.values())


def actions_real(conv, secs, events, agent):
    """actions() for a team on the real clock (L7, agents taking turns): an action's event is logged when it ends, so a
    call lasts from the end of the agent's previous action (or its start) to its own event, less the real seconds of
    the model calls in between. Each action logs one event of a PRIMARY kind (others ride along in the same action)."""
    results = {m.get("tool_call_id"): str(m.get("content", "")) for m in conv if m.get("role") == "tool"}
    asst = [m for m in conv if m.get("role") == "assistant"]
    mine = sorted((e for e in events if e.get("agent") == agent), key=lambda e: e["seq"])
    acts = [e for e in mine if e["kind"] in PRIMARY]
    start = next((e["t"] for e in mine if e["kind"] == "active"), None)
    if start is None or len(secs) < len(asst):
        return None
    out, j, prev, prev_turn = [], 0, start, -1
    for turn, m in enumerate(asst):
        for c in m.get("tool_calls") or []:
            name = c.get("function", {}).get("name", "")
            res = results.get(c.get("id"), "")
            if name not in EXPECT or (res.startswith("[error]") and not res.startswith(RAN_ERRORS)):
                continue
            if j < len(acts) and acts[j]["kind"] in EXPECT[name]:
                try:
                    cmd = json.loads(c["function"].get("arguments") or "{}").get("command", "") if name == "execute_bash" else ""
                except (ValueError, AttributeError):
                    cmd = ""
                d = acts[j]["t"] - prev - sum(secs[prev_turn + 1:turn + 1])
                if d < -1.0:
                    return None
                out.append((name, cmd, max(0.0, d), res.startswith(REFUSED_TEST)))
                prev, prev_turn, j = acts[j]["t"], turn, j + 1
            elif name == "execute_bash":
                return None
    return out if j == len(acts) else None


def actions(conv, toks, events, agent):
    """[(name, command, seconds, refused_test)] for one agent's tool calls, or None if calls and events don't match.
    Calls are matched to the agent's action start times in order, by the kind of event each tool logs; a call whose
    kind isn't at the next start time logged no event (it failed before acting) and is folded into the one before."""
    results = {m.get("tool_call_id"): str(m.get("content", "")) for m in conv if m.get("role") == "tool"}
    asst = [m for m in conv if m.get("role") == "assistant"]
    mine = [e for e in events if e.get("agent") == agent]
    kinds = defaultdict(set)
    for e in mine:
        if e["kind"] not in NOT_ACTIONS:
            kinds[e["t"]].add(e["kind"])
    starts = sorted(kinds)
    if len(toks) < len(asst):
        return None
    calls, j = [], 0
    for turn, m in enumerate(asst):
        for c in m.get("tool_calls") or []:
            name = c.get("function", {}).get("name", "")
            res = results.get(c.get("id"), "")
            if name not in EXPECT or (res.startswith("[error]") and not res.startswith(RAN_ERRORS)):
                continue  # rejected before acting (bad arguments, a log tool's usage error): no event
            if j < len(starts) and kinds[starts[j]] & EXPECT[name]:
                try:
                    cmd = json.loads(c["function"].get("arguments") or "{}").get("command", "") if name == "execute_bash" else ""
                except (ValueError, AttributeError):
                    cmd = ""
                calls.append((turn, name, cmd, res.startswith(REFUSED_TEST), starts[j]))
                j += 1
            elif name == "execute_bash":  # a command always logs an event: out of step
                return None
    if j != len(starts):
        return None
    lat = vclock.Latency()
    lats = [lat(agent, p, c) for p, c in toks]
    idle = next((e["t"] for e in reversed(mine) if e["kind"] == "idle"), None)
    out = []
    for k, (turn, name, cmd, refused, start) in enumerate(calls):
        if k + 1 < len(calls):
            end, next_turn = calls[k + 1][4], calls[k + 1][0]
        elif idle is not None:
            end, next_turn = idle, len(lats) - 1
        else:
            break
        d = end - start - sum(lats[turn + 1:next_turn + 1])
        if d < -1.0:  # misaligned
            return None
        out.append((name, cmd, max(0.0, d), refused))
    return out


def task_split(d, r):
    tr = json.load(open(d / "traces" / f"{r['id']}.json"))
    if not isinstance(tr, dict) or not r.get("comm"):  # no team ran (e.g. the disk was full, 2026-12-15)
        raise ValueError("no team trace")
    ev, toks, conv = tr["events"], tr.get("call_tokens") or {}, tr.get("conversations") or {}
    sim = bool(r["comm"].get("sim_clock"))
    waited = defaultdict(float)
    for e in ev:
        if e["kind"] == "wal_wait":
            waited[e.get("agent")] += e.get("waited", 0.0)
    lat = vclock.Latency()
    per, skipped = {}, 0
    ends = {a: next((e["t"] for e in reversed(ev) if e.get("agent") == a and e["kind"] == "idle"), 0) for a in conv}
    last = max(ends, key=ends.get) if ends else None
    for a in sorted(conv):
        acts = (actions(conv[a], toks.get(a, []), ev, a) if sim else
                actions_real(conv[a], (tr.get("call_seconds") or {}).get(a, []), ev, a))
        if acts is None:
            skipped += 1
            continue
        tests = [(s, c) for n, c, s, ref in acts if n == "execute_bash" and not ref and ts.is_test(c)]
        other = [s for n, c, s, ref in acts if n == "execute_bash" and not ref and not ts.is_test(c)]
        per[a] = {"tests": [s for s, _ in tests], "broad": sum(not TARGETED.search(c) for _, c in tests),
                  "other": other, "edit": sum(s for n, _, s, _ in acts if n in EDITS),
                  # waiting: the wal_wait events' own seconds (on the simulated clock a wait can be stamped at its
                  # end, which puts its time on the call before); the rest of the log tools' time is "wal"
                  "wal": max(0.0, sum(s for n, _, s, _ in acts if n.startswith("wal_")) - waited.get(a, 0.0)),
                  "wait": waited.get(a, 0.0),
                  "refused_tests": sum(ref for *_, ref in acts), "last": a == last,
                  "model": sum(lat(a, p, c) for p, c in toks.get(a, []))}
    if not sim:  # agents one at a time: the task's time is every agent's turn, so the "last agent" is all of them
        if skipped:
            for a in per.values():
                a["last"] = False
        else:
            whole = {"last": True, "tests": [x for a in per.values() for x in a["tests"]]}
            for k in ("other",):
                whole[k] = [x for a in per.values() for x in a[k]]
            for k in ("broad", "edit", "wal", "wait", "refused_tests", "model"):
                whole[k] = sum(a[k] for a in per.values())
            per = {**{a: {**v, "last": False} for a, v in per.items()}, "_all": whole}
    return per, skipped


def main():
    table = {}
    for subset in ts.SUBSETS:
        for setup, kind in ts.SETUPS.items():
            if kind.startswith("sas-"):  # single agents: their traces don't time each call
                continue
            rows, skipped, agents = [], 0, 0
            for tag in ts.TAGS:
                for d, r in ts.results(kind, subset, tag)[:ts.LIMIT]:
                    try:
                        per, sk = task_split(d, r)
                    except (OSError, KeyError, ValueError) as e:
                        print(f"skip {subset} {setup} {tag} {r['id'][:40]}: {type(e).__name__}", file=sys.stderr)
                        continue
                    skipped += sk
                    agents += sk + len([a for a in per if a != "_all"])
                    if per:
                        rows.append(per)
            if not rows:
                continue
            rows_all = rows
            rows = [{a: v for a, v in p.items() if a != "_all"} for p in rows_all]
            tests = [s for p in rows for a in p.values() for s in a["tests"]]
            other = [s for p in rows for a in p.values() for s in a["other"]]
            n = len(rows)
            tot = lambda k: sum((len(a[k]) if isinstance(a[k], list) else a[k]) for p in rows for a in p.values()) / n
            mins = lambda k: sum((sum(a[k]) if isinstance(a[k], list) else a[k]) for p in rows for a in p.values()) / n / 60
            crit = [a for p in rows_all for a in p.values() if a["last"]]  # tasks whose last agent was matched
            cm = lambda k: st.mean((sum(c[k]) if isinstance(c[k], list) else c[k]) for c in crit) / 60
            row = {"tasks": n, "skipped_agents": f"{skipped}/{agents}", "crit_tasks": len(crit),
                   "tests": round(tot("tests"), 1), "test_s": round(st.mean(tests), 1) if tests else None,
                   "test_s_med": round(st.median(tests), 1) if tests else None,
                   "broad": round(sum(a["broad"] for p in rows for a in p.values()) / max(1, len(tests)), 2),
                   "test_min": round(mins("tests"), 2), "other_bash": round(tot("other"), 1),
                   "other_bash_s": round(st.mean(other), 1) if other else None, "other_bash_min": round(mins("other"), 2),
                   "edit_min": round(mins("edit"), 2), "wal_min": round(mins("wal"), 2),
                   "refused_tests": round(tot("refused_tests"), 1),
                   "crit_tests": round(st.mean(len(c["tests"]) for c in crit), 1),
                   "crit_test_min": round(cm("tests"), 2), "crit_other_bash_min": round(cm("other"), 2),
                   "crit_edit_wal_min": round(cm("edit") + cm("wal"), 2), "crit_wait_min": round(cm("wait"), 2),
                   "crit_model_min": round(cm("model"), 2)}
            table[f"{subset} {setup}"] = row
            print(f"{subset:12s} {setup:9s} " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    if ts.LIMIT is None:
        json.dump(table, open(Path(__file__).resolve().parent / "cb_tool_time.json", "w"), indent=1)


if __name__ == "__main__":
    main()
