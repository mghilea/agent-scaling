"""Offline test of publish-subscribe catch-up in CooperBench teams (agent.py --wal-level L6s), with scripted agents.

    $COOPERBENCH_PYTHON scripts/test_cooperbench_sub.py

At L6s with function-level claims, on dottxt_ai_outlines 1655 f1+f3: agent_1 works in F (method A); agent_2 in G.
1. agent_2 claims G although the log has agent_1's unread entry about F: it follows nothing of F, so no catch-up.
2. agent_2 reads F (cat): it now follows F; agent_1 edits A again; agent_2's next intent is refused and shown the
   entries about F (subscribed catch-up), then posts.
3. agent_2 unsubscribes from F; agent_1 edits A again; agent_2's intent posts without catch-up; wal_read still shows it.
"""
import re
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cooperbench_team as ct  # noqa: E402

TASK = {"id": "dottxt_ai_outlines_task-1655-f1-f3", "repo": "dottxt_ai_outlines_task", "task_id": 1655,
        "features": [1, 3]}
F, G = "outlines/types/dsl.py", "outlines/types/__init__.py"
step = [threading.Event() for _ in range(6)]
seen = {}


class Fake:
    def __init__(self, name, tools, system_prompt, **_):
        self.name, self.tools, self.system_prompt = name, tools, system_prompt
        self.stats = {"turns": 0, "tool_calls": 0, "tool_errors": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "max_prompt_tokens": 0, "context_drops": 0, "model_seconds": 0.0}
        self.limit_hits, self.messages, self.max_turns, self.call_seconds, self.call_tokens = 0, [], 100, [], []
        self.clock = None

    def call(self, tool, **kw):
        out = self.tools[tool][0](**kw)
        print(f"  {self.name} {tool}({', '.join(f'{k}={str(v)[:50]!r}' for k, v in kw.items())}) -> {out[:140]!r}", flush=True)
        return out

    def send(self, text):
        return {"final": "done", "stop": "final", "messages": self.messages, **self.stats}

    def edit_a(self, mark):
        rows = re.findall(r"^(\S+::\w+\.\w+)\s+\(lines (\d+)-(\d+)\)", self.call("wal_regions", path=F), re.M)
        target, a, b = rows[0]
        old = self.call("execute_bash", command=f"sed -n '{a},{b}p' {F}").rstrip("\n")
        assert "replaced" in self.call("replace_in_file", path=F, old=old, new=f"{old}\n        # {mark}")
        return target

    def run(self, prompt):
        w = lambda i: step[i].wait(120) or (_ for _ in ()).throw(AssertionError(f"step {i}"))  # noqa: E731
        if self.name == "agent_1":
            self.call("wal_read")
            rows = re.findall(r"^(\S+::\w+\.\w+)\s+\(lines", self.call("wal_regions", path=F), re.M)
            assert "Posted" in self.call("wal_intend", plan="A", files=[rows[0]])
            self.edit_a("one")
            step[0].set(); w(1)
            self.edit_a("two")
            step[2].set(); w(3)
            self.edit_a("three")
            step[4].set(); w(5)
        else:
            w(0)
            assert "Posted" in self.call("wal_intend", plan="G", files=[G]), "follows nothing of F: no catch-up"
            self.call("execute_bash", command=f"cat {F}")   # the whole file (cat F | head -1 would follow line 1 only)
            step[1].set(); w(2)
            out = self.call("wal_intend", plan="G again", files=[G])
            assert out.startswith("[WAL] Not posted") and "follow" in out and F in out, out
            seen["shown"] = out
            assert "Posted" in self.call("wal_intend", plan="G again", files=[G])
            assert F not in self.call("wal_unsubscribe", targets=[F])
            step[3].set(); w(4)
            assert "Posted" in self.call("wal_intend", plan="G, third", files=[G]), "unsubscribed: no catch-up"
            assert "agent_1" in self.call("wal_read"), "wal_read still shows everything"
            step[5].set()
        return {"final": f"{self.name} done", "stop": "final", "messages": self.messages, **self.stats}


r = ct.run(TASK, lambda **kw: Fake(**kw), Path(tempfile.mkdtemp(prefix="cbsub-")), level="L6s", grain="function")
c = r["comm"]
print("refusals:", {k: v for k, v in c.items() if k.startswith("wal_refused") and v}, "| followed:", c["followed"])
assert c["wal_refused_subscribed_catchup"] == 1 and c["wal_refused_read_before_post"] == 0
assert c["followed"]["agent_2"].get("claimed") and c["followed"]["agent_1"]  # a claimed target edited stays "claimed"
print("publish-subscribe team test passed")
