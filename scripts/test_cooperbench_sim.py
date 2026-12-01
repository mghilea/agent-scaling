"""Offline test of the simulated clock in a CooperBench team (agent.py --sim-clock), with scripted agents, no model.

    $COOPERBENCH_PYTHON scripts/test_cooperbench_sim.py

On the core pair dottxt_ai_outlines 1655 f1+f3, at L6, both agents want the same file. agent_1's model calls return almost
at once in real time but are slow in virtual time; agent_2's are the opposite. In virtual time agent_2 reaches the file
first: with the clock it claims it, agent_1's claim is refused, agent_1 waits (wal_wait) and gets the file when agent_2
stops. Without the clock the real order wins and agent_1 claims first. Checks, with the clock:
- agent_2's intent is the log's first; agent_1's wait ends at agent_2's stop, in virtual time;
- events are stamped with virtual times that follow their order; the team time is virtual (tens of seconds, though the
  run takes a few real seconds), and the result records the clock and the real time.
"""
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cooperbench_team as ct  # noqa: E402
import vclock  # noqa: E402

TASK = {"id": "dottxt_ai_outlines_task-1655-f1-f3", "repo": "dottxt_ai_outlines_task", "task_id": 1655,
        "features": [1, 3]}
F = "outlines/types/__init__.py"


class Secs(vclock.Latency):
    """A call's completion tokens are its virtual seconds."""
    def __init__(self):
        super().__init__(c0=0.0, prefill=float("inf"), decode=1.0)

    def __call__(self, agent, prompt_tokens, completion_tokens):
        return float(completion_tokens)


# per agent: (virtual seconds, real seconds) of each model call, in order
SPEED = {"agent_1": [(5, 0.01), (1, 0.01), (1, 0.01), (1, 0.01), (1, 0.01), (20, 0.01)],
         "agent_2": [(1, 0.6), (1, 0.6), (30, 0.3), (1, 0.1), (1, 0.1), (1, 0.1)]}


class Fake:
    def __init__(self, name, tools, system_prompt, **_):
        self.name, self.tools = name, tools
        self.stats = {"turns": 0, "tool_calls": 0, "tool_errors": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "max_prompt_tokens": 0, "context_drops": 0, "model_seconds": 0.0}
        self.limit_hits, self.messages, self.max_turns, self.call_seconds, self.call_tokens = 0, [], 100, [], []
        self.clock, self.calls = None, iter(SPEED[name])

    def model(self):
        v, r = next(self.calls)
        if self.clock:
            self.clock.model_start(self.name)
        time.sleep(r)
        self.stats["turns"] += 1
        if self.clock:
            self.clock.model_end(self.name, 0, v)

    def call(self, tool, **kw):
        out = self.tools[tool][0](**kw)
        print(f"  {self.name} {tool}({', '.join(f'{k}={str(v)[:30]!r}' for k, v in kw.items())}) -> {out[:110]!r}", flush=True)
        return out

    def send(self, text):
        return {"final": "done", "stop": "final", "messages": self.messages, **self.stats}

    def run(self, prompt):
        self.model()
        self.call("wal_read")
        self.model()
        out = self.call("wal_intend", plan=f"edit for {self.name}", files=[F])
        if "Posted" not in out:          # refused: a teammate holds the file
            self.model()
            self.call("wal_wait", files=[F], timeout=300)
            self.model()
            self.call("wal_read")
            assert "Posted" in self.call("wal_intend", plan=f"edit for {self.name}", files=[F])
        self.model()
        first = self.call("execute_bash", command=f"head -1 {F}").splitlines()[0]
        assert "replaced" in self.call("replace_in_file", path=F, old=first, new=f"{first}\n# by {self.name}")
        self.model()
        return {"final": f"{self.name} done", "stop": "final", "messages": self.messages, **self.stats}


def team(latency):
    print(f"\n== {'with' if latency else 'without'} the simulated clock")
    t0 = time.time()
    r = ct.run(TASK, lambda **kw: Fake(**kw), Path(tempfile.mkdtemp(prefix="cbsim-")), level="L6", latency=latency)
    return r, time.time() - t0


r, real = team(Secs())
tr, c = r["trace"], r["comm"]
intents = [e for e in tr["wal_log"] if e["kind"] == "intent"]
print("intents:", [(e["agent"], e["t"]) for e in intents], "| team_seconds", c["team_seconds"], "| real", round(real, 1))
assert intents[0]["agent"] == "agent_2", "virtually first, though slower in real time"
waits = [e for e in tr["events"] if e["kind"] == "wal_wait"]
stop2 = next(float(e["t"]) for e in tr["events"] if e["kind"] == "idle" and e["agent"] == "agent_2")
assert len(waits) == 1 and waits[0]["agent"] == "agent_1" and waits[0]["free"], waits
# the wait's event is stamped when it ends (as Log.wait's): at agent_2's stop, having begun at agent_1's refusal (~7)
assert abs(float(waits[0]["t"]) - stop2) < 1.0 and abs(float(waits[0]["t"]) - float(waits[0]["waited"]) - 7) < 1.0, (waits, stop2)
ts = [float(e["t"]) for e in tr["events"]]
assert all(b >= a - 0.05 for a, b in zip(ts, ts[1:])), ts
assert c["team_seconds"] > 30 and c["sim_clock"].startswith("Latency"), (c["team_seconds"], c.get("sim_clock"))
assert c["real_team_seconds"] and c["real_team_seconds"] < c["team_seconds"]

r, _ = team(None)
intents = [e for e in r["trace"]["wal_log"] if e["kind"] == "intent"]
print("intents:", [(e["agent"], e["t"]) for e in intents])
assert intents[0]["agent"] == "agent_1", "in real time, agent_1 gets there first"
print("simulated clock team test passed")
