"""Offline test of function-level claims in CooperBench teams (agent.py --lock-grain function), with scripted agents.

    $COOPERBENCH_PYTHON scripts/test_cooperbench_fn.py

On the core pair dottxt_ai_outlines 1655 f1+f3, at L6 with function-level claims, the two agents work in one file, F, at
the same time, on two different methods A and B (found with wal_regions). Checks:
- both claims are posted and both edits made while the other agent holds its claim: nobody waits;
- agent_2's claim on A (held by agent_1), and its claim on the whole file F, are refused (no_conflict);
- an edit spanning more than agent_2 claims is refused, naming the regions (intent);
- agent_1 holds a whole other file G: agent_2's claim on a function of G that doesn't exist yet is refused;
- edit events record the regions they changed, and the final patch has both agents' edits.
"""
import re
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cooperbench_team as ct  # noqa: E402

TASK = {"id": "dottxt_ai_outlines_task-1655-f1-f3", "repo": "dottxt_ai_outlines_task", "task_id": 1655,
        "features": [1, 3]}
F, G = "outlines/types/dsl.py", "outlines/types/__init__.py"
held, done2 = threading.Event(), threading.Event()
shared = {}


class Fake:
    def __init__(self, name, tools, system_prompt, **_):
        self.name, self.tools, self.system_prompt = name, tools, system_prompt
        self.stats = {"turns": 0, "tool_calls": 0, "tool_errors": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "max_prompt_tokens": 0, "context_drops": 0, "model_seconds": 0.0}
        self.limit_hits, self.messages, self.max_turns, self.call_seconds, self.call_tokens = 0, [], 100, [], []
        self.clock = None

    def call(self, tool, **kw):
        out = self.tools[tool][0](**kw)
        print(f"  {self.name} {tool}({', '.join(f'{k}={str(v)[:50]!r}' for k, v in kw.items())}) -> {out[:150]!r}", flush=True)
        return out

    def send(self, text):
        return {"final": "done", "stop": "final", "messages": self.messages, **self.stats}

    def method_text(self, region):
        a, b = shared["lines"][region]
        return self.call("execute_bash", command=f"sed -n '{a},{b}p' {F}").rstrip("\n")

    def edit(self, region, mark):
        old = self.method_text(region)
        return self.call("replace_in_file", path=F, old=old, new=f"{old}\n        # {mark}")

    def run(self, prompt):
        if self.name == "agent_1":
            listing = self.call("wal_regions", path=F)
            rows = re.findall(r"^(\S+::(\w+)\.(\w+))\s+\(lines (\d+)-(\d+)\)", listing, re.M)
            methods = [(t, int(a), int(b)) for t, cls, m, a, b in rows]
            assert len(methods) >= 2, listing
            (A, a1, b1), (B, a2, b2) = methods[0], methods[1]
            shared.update(A=A, B=B, lines={A: (a1, b1), B: (a2, b2)})
            self.call("wal_read")
            assert "Posted" in self.call("wal_intend", plan="mark A", files=[A, G])
            assert "replaced" in self.edit(A, "agent_1 in A")
            held.set()
            assert done2.wait(120), "agent_2 never finished"
        else:
            assert held.wait(120)
            A, B = shared["A"], shared["B"]
            self.call("wal_read")
            t0 = time.time()
            assert "Posted" in self.call("wal_intend", plan="mark B", files=[B]), "a different function: no conflict"
            a2, b2 = shared["lines"][B]
            shared["lines"][B] = (a2 + 1, b2 + 1)  # agent_1's line in A, above, moved B down a line
            assert "replaced" in self.edit(B, "agent_2 in B")
            shared["waited"] = time.time() - t0
            assert "Not posted" in self.call("wal_intend", plan="take A", files=[A]), "A is agent_1's"
            assert "Not posted" in self.call("wal_intend", plan="take F", files=[F]), "F holds agent_1's A"
            assert "Not posted" in self.call("wal_intend", plan="new in G", files=[f"{G}::brand_new"]), "G is agent_1's"
            self.call("wal_read")
            assert "Posted" in self.call("wal_intend", plan="mark B", files=[B])
            first = self.call("execute_bash", command=f"head -3 {F}")
            out = self.call("replace_in_file", path=F, old=first, new=first + "# by agent_2 at the top\n")
            assert out.startswith("[WAL] Refused") and "::<module>" in out, out
            done2.set()
        return {"final": f"{self.name} done", "stop": "final", "messages": self.messages, **self.stats}


r = ct.run(TASK, lambda **kw: Fake(**kw), Path(tempfile.mkdtemp(prefix="cbfn-")), level="L6", grain="function")
c, tr = r["comm"], r["trace"]
edits = [e for e in tr["events"] if e["kind"] == "edit" and e["ok"]]
print("edits:", [(e["agent"], e.get("regions")) for e in edits])
print("refusals:", [(e["agent"], e["rule"]) for e in tr["events"] if e["kind"] == "wal_refused"])
assert len(edits) == 2 and {e["agent"] for e in edits} == {"agent_1", "agent_2"}
assert edits[0]["regions"] == [shared["A"]] and edits[1]["regions"] == [shared["B"]], edits
assert shared["waited"] < 30, "agent_2 edited F while agent_1 held its own function in it"
assert c["wal_refused_no_conflict"] >= 3 and c["wal_refused_intent"] >= 1, c
patch = r["verdict"]["_patch"]
assert "# agent_1 in A" in patch and "# agent_2 in B" in patch
print("function-level claims team test passed")
