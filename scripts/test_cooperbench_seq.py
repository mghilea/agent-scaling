"""Offline test of the sequential CooperBench team (agent.py --wal-level L7: L6 with the agents taking turns) and of the
per-agent model servers, with scripted agents, no model.

    $COOPERBENCH_PYTHON scripts/test_cooperbench_seq.py

On the core pair dottxt_ai_outlines 1655 f1+f3, each scripted agent reads the log, claims one file, adds a marker line to
it and stops. Checks, in both orders (forward: agent_1 first; reverse: agent_2 first):
- the agents run one at a time, in order: the second becomes active only after the first is idle;
- the second starts from the first's edit (it sees the first's marker in the file);
- each agent is told it works in turn and in which order; the concurrent team's prompt says "at the same time";
- agent_i is given model server i-1 (make_agent's server argument), concurrent and sequential alike;
- the result records sequential, order and each agent's model time.
"""
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cooperbench_team as ct  # noqa: E402

TASK = {"id": "dottxt_ai_outlines_task-1655-f1-f3", "repo": "dottxt_ai_outlines_task", "task_id": 1655,
        "features": [1, 3]}
F = "outlines/types/__init__.py"
made = []   # every Fake, in creation order


class Fake:
    """Agent's interface (run, send, stats, limit_hits, messages, call_seconds) running a script instead of a model."""

    def __init__(self, name, tools, system_prompt, team_size=1, server=0, **_):
        self.name, self.tools, self.system_prompt, self.server, self.team_size = name, tools, system_prompt, server, team_size
        self.stats = {"turns": 0, "tool_calls": 0, "tool_errors": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "max_prompt_tokens": 0, "context_drops": 0, "model_seconds": 1.5}
        self.limit_hits, self.messages, self.max_turns, self.call_seconds = 0, [], 100, [0.5, 1.0]
        self.seen = None
        made.append(self)

    def call(self, tool, **kw):
        self.stats["tool_calls"] += 1
        out = self.tools[tool][0](**kw)
        print(f"  {self.name} {tool}({', '.join(f'{k}={str(v)[:40]!r}' for k, v in kw.items())}) -> {out[:120]!r}", flush=True)
        return out

    def send(self, text):
        return {"final": "done", "stop": "final", "messages": self.messages, **self.stats}

    def run(self, prompt):
        self.call("wal_read")
        assert "Posted" in self.call("wal_intend", plan=f"marker for {self.name}", files=[F])
        self.seen = self.call("execute_bash", command=f"grep -c 'marker' {F} || true")
        first = self.call("execute_bash", command=f"head -1 {F}").splitlines()[0]
        out = self.call("replace_in_file", path=F, old=first, new=f"{first}\n# marker {self.name}")
        assert "replaced" in out, out
        time.sleep(2)   # long enough that a concurrent teammate would overlap
        return {"final": f"{self.name} done", "stop": "final", "messages": self.messages, **self.stats}


def check(reverse):
    made.clear()
    order = ["agent_2", "agent_1"] if reverse else ["agent_1", "agent_2"]
    print(f"\n== sequential, order {order}")
    r = ct.run(TASK, lambda **kw: Fake(**kw), Path(tempfile.mkdtemp(prefix="cbseq-")), level="L6", sequential=True,
               reverse=reverse)
    ev, c, tr = r["trace"]["events"], r["comm"], r["trace"]
    t = {(e["agent"], e["kind"]): e["seq"] for e in ev if e["kind"] in ("active", "idle")}
    first, second = order
    assert t[(second, "active")] > t[(first, "idle")], "the second agent starts after the first has stopped"
    agents = {a.name: a for a in made}
    assert agents[first].seen.strip().startswith("0") and agents[second].seen.strip().startswith("1"), \
        (agents[first].seen, agents[second].seen)
    assert {a.name: a.server for a in made} == {"agent_1": 0, "agent_2": 1}
    for a in made:
        assert f"one after another, in this order: {', then '.join(order)}" in a.system_prompt, a.system_prompt[-900:]
        assert "at the same time" not in a.system_prompt
    assert c["sequential"] is True and c["order"] == order and tr["order"] == order and tr["sequential"] is True
    assert c["model_seconds"] == {"agent_1": 1.5, "agent_2": 1.5} and tr["call_seconds"]["agent_1"] == [0.5, 1.0]
    assert c["overlap"] == 0.0, c["overlap"]
    assert c["wal_refused_no_conflict"] == 0
    print("comm:", {k: c[k] for k in ("edits", "crossed_edits", "overlap", "sequential", "order", "model_seconds")})


check(reverse=False)
check(reverse=True)

print("\n== concurrent L6 (same scripted agents)")
made.clear()
r = ct.run(TASK, lambda **kw: Fake(**kw), Path(tempfile.mkdtemp(prefix="cbseq-")), level="L6")
assert {a.name: a.server for a in made} == {"agent_1": 0, "agent_2": 1}
assert all("at the same time" in a.system_prompt for a in made)
assert r["comm"]["sequential"] is False
print("sequential team test passed")
