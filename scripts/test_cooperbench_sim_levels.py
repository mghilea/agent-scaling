"""Offline test: the simulated clock at L0 (no log), L6s (publish-subscribe catch-up) and L6 with function-level locks,
with scripted agents.

    $COOPERBENCH_PYTHON scripts/test_cooperbench_sim_levels.py

On dottxt_ai_outlines 1655 f1+f3, two agents whose real call speeds are the opposite of their virtual ones each edit a
file (L0: the same file; L6s: one file each, claimed first). Checks, at both levels: the team finishes; events are
stamped with virtual times in order; agent_2, virtually first, edits first though slower in real time; the result
records the clock.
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
FILES = {"agent_1": "outlines/types/__init__.py", "agent_2": "outlines/types/dsl.py"}
SPEED = {"agent_1": [(8, 0.01)] * 6, "agent_2": [(1, 0.5)] * 6}   # (virtual, real) seconds per model call


class Secs(vclock.Latency):
    def __init__(self):
        super().__init__(c0=0.0, prefill=float("inf"), decode=1.0)

    def __call__(self, agent, prompt_tokens, completion_tokens):
        return float(completion_tokens)


class Fake:
    def __init__(self, name, tools, system_prompt, **_):
        self.name, self.tools = name, tools
        self.stats = {"turns": 0, "tool_calls": 0, "tool_errors": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "max_prompt_tokens": 0, "context_drops": 0, "model_seconds": 0.0}
        self.limit_hits, self.messages, self.max_turns, self.call_seconds, self.call_tokens = 0, [], 100, [], []
        self.clock, self.calls = None, iter(SPEED[name])

    def model(self):
        v, r = next(self.calls)
        self.clock.model_start(self.name)
        time.sleep(r)
        self.clock.model_end(self.name, 0, v)

    def send(self, text):
        return {"final": "done", "stop": "final", "messages": self.messages, **self.stats}

    def run(self, prompt):
        f = FILES[self.name] if "wal_intend" in self.tools else FILES["agent_1"]
        self.model()
        if "wal_intend" in self.tools:
            self.tools["wal_read"][0]()
            self.model()
            if "Posted" not in self.tools["wal_intend"][0](plan="edit", files=[f]):  # L6: shown newer entries first
                assert "Posted" in self.tools["wal_intend"][0](plan="edit", files=[f])
        self.model()
        first = self.tools["execute_bash"][0](command=f"head -1 {f}").splitlines()[0]
        out = self.tools["replace_in_file"][0](path=f, old=first, new=f"{first}\n# by {self.name}")
        assert "replaced" in out, out
        self.model()
        return {"final": "done", "stop": "final", "messages": self.messages, **self.stats}


for level, grain in ((None, "file"), ("L6s", "file"), ("L6", "function")):
    r = ct.run(TASK, lambda **kw: Fake(**kw), Path(tempfile.mkdtemp(prefix="cbsimlv-")), level=level, latency=Secs(),
               grain=grain)
    ev, c = r["trace"]["events"], r["comm"]
    edits = [e for e in ev if e["kind"] == "edit" and e["ok"]]
    # every action but a command is instantaneous: in log order, their times never go back (a command is stamped with
    # its start but logged when it ends, so teammates' actions during it come first)
    ts = [float(e["t"]) for e in ev if e["kind"] != "bash"]
    print(level or "L0", grain, "edits:", [(e["agent"], e["t"]) for e in edits], "| team", c["team_seconds"], "| real", c["real_team_seconds"])
    assert len(edits) == 2 and edits[0]["agent"] == "agent_2", edits
    assert all(b >= a - 0.05 for a, b in zip(ts, ts[1:])), ts
    assert c["sim_clock"].startswith("Latency") and c["team_seconds"] > c["real_team_seconds"]
print("simulated clock at L0, L6s and L6 with function locks passed")
