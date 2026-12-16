"""What agents do around test runs, from team conversations (user, 2026-12-16: why do agents under L6fnxrel run fewer
tests?). L6fnxrel refuses a test command while the agent holds claims (--release-before-tests): it must wal_release
first and wal_intend again to edit after; L6lean/L6srel release on the test and claim on the next edit by themselves.

    python analysis/cb_test_cycle.py --setups L6,L6srel,L6fnxrel     # the load grid (cb_time_split's options)

Per agent (means), by setup and team size:
- tests: test commands run (cooperbench_team.is_test); untested: share of agents that never ran one
- mid: tests run between the agent's first and last successful edit (testing while still changing code); end: after its
  last edit; pre: before its first edit
- refused: test commands refused while holding claims; after a refusal: rel3 = share followed by wal_release within 3
  calls, test5 = share followed by a test run within 5 calls, never = share after which the agent never ran a test
- cycle_calls: per mid-work test, the log calls (wal_*) and refused calls between the agent's last edit before the
  test and its next edit (the protocol price of testing mid-change); cycle_refused: refused edits/intents among them
- calls: model calls; at_limit: share of agents that used all 100; protocol: share of tool calls that are wal_* or
  refused
Only ids and numbers are printed (CooperBench's dataset license is unknown).
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cb_time_split as ts  # noqa: E402

EDITS = {"write_file", "replace_in_file", "delete_file"}
REFUSED_TEST = "[WAL] Refused: you hold claims"


def agent_calls(conv):
    res = {m.get("tool_call_id"): str(m.get("content", "")) for m in conv if m.get("role") == "tool"}
    out = []
    for m in conv:
        if m.get("role") != "assistant":
            continue
        for c in m.get("tool_calls") or []:
            name = c.get("function", {}).get("name", "")
            r = res.get(c.get("id"), "")
            cmd = ""
            if name == "execute_bash":
                try:
                    cmd = json.loads(c["function"].get("arguments") or "{}").get("command", "")
                except (ValueError, AttributeError):
                    pass
            refused = r.startswith("[WAL] Refused") or r.startswith("[WAL] Not posted")
            kind = ("test_refused" if name == "execute_bash" and r.startswith(REFUSED_TEST) else
                    "test" if name == "execute_bash" and ts.is_test(cmd) and not r.startswith("[error] arguments") else
                    "edit" if name in EDITS and not refused and not r.startswith("[error]") else
                    "refused" if refused else
                    "wal" if name.startswith("wal_") else "other")
            out.append((kind, name))
    return out


def agent_stats(conv):
    calls = agent_calls(conv)
    kinds = [k for k, _ in calls]
    edits = [i for i, k in enumerate(kinds) if k == "edit"]
    tests = [i for i, k in enumerate(kinds) if k == "test"]
    first, last = (edits[0], edits[-1]) if edits else (None, None)
    s = {"tests": len(tests), "untested": not tests,
         "mid": sum(first < i < last for i in tests) if edits else 0,
         "end": sum(i > last for i in tests) if edits else len(tests),
         "pre": sum(i < first for i in tests) if edits else 0,
         "refused": kinds.count("test_refused"),
         "calls": sum(1 for m in conv if m.get("role") == "assistant"),
         "protocol": sum(k in ("wal", "refused", "test_refused") for k in kinds), "tool_calls": len(kinds),
         "after_refusal": [], "cycles": []}
    s["at_limit"] = s["calls"] >= 100
    for i, k in enumerate(kinds):
        if k == "test_refused":
            nxt = kinds[i + 1:]
            s["after_refusal"].append(("wal_release" in [n for _, n in calls[i + 1:i + 4]], "test" in nxt[:5],
                                       "test" not in nxt))
        if k == "test" and edits and first < i < last:
            before = max(e for e in edits if e < i)
            after = min(e for e in edits if e > i)
            window = kinds[before + 1:after]
            s["cycles"].append((sum(w in ("wal", "refused", "test_refused") for w in window),
                                sum(w == "refused" for w in window)))
    return s


def main():
    by = defaultdict(list)
    for subset in ts.SUBSETS:
        size = 6 if subset.startswith("cpl6") else 4 if subset.startswith("cpl4") else 2
        for setup, kind in ts.SETUPS.items():
            for tag in ts.TAGS:
                for d, r in ts.results(kind, subset, tag)[:ts.LIMIT]:
                    if not r.get("comm"):
                        continue
                    try:
                        tr = json.load(open(d / "traces" / f"{r['id']}.json"))
                    except (OSError, ValueError):
                        continue
                    if not isinstance(tr, dict):
                        continue
                    for conv in (tr.get("conversations") or {}).values():
                        by[(setup, size)].append(agent_stats(conv))
    for (setup, size), rows in sorted(by.items(), key=lambda x: (x[0][1], x[0][0])):
        m = lambda k: round(st.mean(float(r[k]) for r in rows), 2)
        aft = [a for r in rows for a in r["after_refusal"]]
        cyc = [c for r in rows for c in r["cycles"]]
        row = {"agents": len(rows), "tests": m("tests"), "untested": m("untested"), "pre": m("pre"), "mid": m("mid"),
               "end": m("end"), "refused": m("refused"),
               "rel3": round(st.mean(a[0] for a in aft), 2) if aft else None,
               "test5": round(st.mean(a[1] for a in aft), 2) if aft else None,
               "never": round(st.mean(a[2] for a in aft), 2) if aft else None,
               "cycle_calls": round(st.mean(c[0] for c in cyc), 2) if cyc else None,
               "cycle_refused": round(st.mean(c[1] for c in cyc), 2) if cyc else None,
               "calls": m("calls"), "at_limit": m("at_limit"),
               "protocol": round(sum(r["protocol"] for r in rows) / max(1, sum(r["tool_calls"] for r in rows)), 2)}
        print(f"{size} agents {setup:9s} " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)


if __name__ == "__main__":
    main()
