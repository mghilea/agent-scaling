"""Offline test: the coupling experiment's new combinations on the simulated clock, with scripted agents: a two-codebase
(separable) task at L1 and at L6 with enforced function locks (--lock-grain function-only).

    $COOPERBENCH_PYTHON scripts/test_cooperbench_cpl_sim.py

Two agents, each in its own repository, whose real call speeds are the opposite of their virtual ones, each edit one
function (at L6, claimed first: a function, since whole files are refused). Checks: the team finishes; actions are in
virtual-time order; agent_2, virtually first, edits first though slower in real time; nobody waits; both edits are in
the patch, under their repositories' names.
"""
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cooperbench_team as ct  # noqa: E402
import vclock  # noqa: E402

PARTS = [{"repo": "dottxt_ai_outlines_task", "task_id": 1655, "features": [1], "name": "dottxt_ai_outlines"},
         {"repo": "pallets_jinja_task", "task_id": 1559, "features": [1], "name": "pallets_jinja"}]
TASK = {"id": "+".join(f"{p['repo']}-{p['task_id']}-f1" for p in PARTS), "parts": PARTS,
        "features": [f"{p['name']}:1" for p in PARTS], "question": "(test)"}
FILES = {"agent_1": ("dottxt_ai_outlines", "outlines/types/dsl.py"), "agent_2": ("pallets_jinja", "src/jinja2/utils.py")}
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
        repo, f = FILES[self.name]
        self.model()
        listing = self.tools["wal_regions"][0](path=f"{repo}/{f}") if "wal_regions" in self.tools else None
        a = b = target = None
        if listing:
            target, a, b = re.search(r"^(\S+::\w+)\s+\(lines (\d+)-(\d+)\)", listing, re.M).groups()
        self.model()
        if "wal_intend" in self.tools:
            self.tools["wal_read"][0]()
            claim = target or f"{repo}/{f}"
            out = self.tools["wal_intend"][0](plan="edit", files=[claim])
            if "Posted" not in out:   # L6: shown newer entries first
                assert "Posted" in self.tools["wal_intend"][0](plan="edit", files=[claim]), out
        self.model()
        cmd = f"sed -n '{a},{b}p' {f}" if a else f"head -1 {f}"
        text = self.tools["execute_bash"][0](command=cmd, repo=repo).rstrip("\n")
        new = f"{text}\n    # by {self.name}"
        out = self.tools["replace_in_file"][0](path=f"{repo}/{f}", old=text, new=new)
        if "you hadn't read" in out:
            out = self.tools["replace_in_file"][0](path=f"{repo}/{f}", old=text, new=new)
        assert "replaced" in out, out
        self.model()
        return {"final": "done", "stop": "final", "messages": self.messages, **self.stats}


for level, grain in (("L1", "file"), ("L6", "function-only")):
    r = ct.run(TASK, lambda **kw: Fake(**kw), Path(tempfile.mkdtemp(prefix="cbcplsim-")), level=level, latency=Secs(),
               grain=grain)
    ev, c = r["trace"]["events"], r["comm"]
    edits = [e for e in ev if e["kind"] == "edit" and e["ok"]]
    ts = [float(e["t"]) for e in ev if e["kind"] != "bash"]
    print(level, grain, "edits:", [(e["agent"], e["file"], e["t"]) for e in edits], "| team", c["team_seconds"],
          "| real", c["real_team_seconds"])
    assert len(edits) == 2 and edits[0]["agent"] == "agent_2", edits
    assert all(b >= a - 0.05 for a, b in zip(ts, ts[1:])), ts
    assert c["sim_clock"].startswith("Latency") and c["team_seconds"] > c["real_team_seconds"]
    assert not [e for e in ev if e["kind"] == "wal_wait"] and c.get("wal_refused_no_conflict", 0) == 0
    patch = r["verdict"]["_patch"]
    assert "# by agent_1" in patch and "# by agent_2" in patch and "+++ b/pallets_jinja/" in patch
print("two-codebase tasks on the simulated clock at L1 and L6 with enforced function locks passed")
