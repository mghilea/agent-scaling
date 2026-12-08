"""Offline test of enforced function locks in CooperBench teams (agent.py --lock-grain function-only), with scripted
agents.

    $COOPERBENCH_PYTHON scripts/test_cooperbench_fnx.py

On dottxt_ai_outlines 1655 f1+f3, at L6 with function-only claims, in one file F with a class's methods A and B:
- a claim on the whole file F is refused (error, nothing posted), for both agents;
- agent_1 claims A, agent_2 claims B: both edit at once, nobody waits;
- agent_2 inserts a new method N right after A, its `old` text the end of A kept unchanged: only N counts (claimed),
  though agent_1 holds A;
- agent_2 changing a line of A is refused: unclaimed (intent), and claiming A conflicts with agent_1 (no_conflict);
- write_file of F with one more line in B only: needs B alone (agent_2 has it);
- a new file needs its functions and <module>: write_file with only its function claimed is refused naming <module>;
- delete_file needs every region of the file;
- edit events record the regions they changed; the final patch has both agents' edits.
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
F, NEW = "outlines/types/dsl.py", "outlines/types/brand_new.py"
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
        print(f"  {self.name} {tool}({', '.join(f'{k}={str(v)[:50]!r}' for k, v in kw.items())}) -> {out[:160]!r}", flush=True)
        return out

    def send(self, text):
        return {"final": "done", "stop": "final", "messages": self.messages, **self.stats}

    def lines(self, region):
        listing = self.call("wal_regions", path=F)
        m = re.search(rf"^{re.escape(region)}\s+\(lines (\d+)-(\d+)\)", listing, re.M)
        return int(m.group(1)), int(m.group(2))

    def text(self, region):
        a, b = self.lines(region)
        return self.call("execute_bash", command=f"sed -n '{a},{b}p' {F}").rstrip("\n")

    def run(self, prompt):
        assert "a claim on a whole file is refused" in self.system_prompt
        out = self.call("wal_intend", plan="whole file", files=[F])
        assert out.startswith("[error]") and "not whole files" in out, out
        if self.name == "agent_1":
            listing = self.call("wal_regions", path=F)
            rows = re.findall(r"^(\S+::(\w+)\.(\w+))\s+\(lines (\d+)-(\d+)\)", listing, re.M)
            assert len(rows) >= 2, listing
            A, B, cls = rows[0][0], rows[1][0], rows[0][1]
            shared.update(A=A, B=B, cls=cls, N=f"{F}::{cls}.zz_new_method")
            self.call("wal_read")
            assert "Posted" in self.call("wal_intend", plan="mark A", files=[A])
            old = self.text(A)
            assert "replaced" in self.call("replace_in_file", path=F, old=old, new=f"{old}\n        # agent_1 in A")
            held.set()
            assert done2.wait(120), "agent_2 never finished"
        else:
            assert held.wait(120)
            A, B, N = shared["A"], shared["B"], shared["N"]
            self.call("wal_read")
            t0 = time.time()
            assert "Posted" in self.call("wal_intend", plan="mark B, add N", files=[B, N]), "different functions"
            old = self.text(B)
            assert "replaced" in self.call("replace_in_file", path=F, old=old, new=f"{old}\n        # agent_2 in B")
            shared["waited"] = time.time() - t0
            # a new method right after A, anchored on A's last line (kept unchanged): only N changes
            last = self.text(A).splitlines()[-1]
            new_method = f"{last}\n\n    def zz_new_method(self):\n        return 'agent_2'"
            assert "replaced" in self.call("replace_in_file", path=F, old=last, new=new_method)
            # changing a line of A: unclaimed, and A is agent_1's
            out = self.call("replace_in_file", path=F, old=last, new=last + "  # agent_2 touches A")
            assert out.startswith("[WAL] Refused") and A in out and "whole file" not in out, out
            assert "Not posted" in self.call("wal_intend", plan="take A", files=[A, B, N]), "A is agent_1's"
            self.call("wal_read")
            # write_file of F with one more line in B only
            cur = self.call("execute_bash", command=f"cat {F}")
            b_old = self.text(B)
            assert cur.count(b_old) == 1
            out = self.call("write_file", path=F, content=cur.replace(b_old, b_old + "\n        # agent_2 again in B"))
            assert out.startswith(F) and "replaced the whole file" in out, out
            # a new file: its function and <module>
            content = "import os\n\n\ndef brand_new():\n    return os.sep\n"
            assert "Posted" in self.call("wal_intend", plan="new file", files=[B, N, f"{NEW}::brand_new"])
            out = self.call("write_file", path=NEW, content=content)
            assert out.startswith("[WAL] Refused") and f"{NEW}::<module>" in out and f"{NEW}::brand_new" not in out, out
            assert "Posted" in self.call("wal_intend", plan="new file", files=[B, N, f"{NEW}::brand_new", f"{NEW}::<module>"])
            assert "created" in self.call("write_file", path=NEW, content=content)
            # delete it: every region (it has two: both claimed)
            self.call("wal_read")
            out = self.call("delete_file", path=NEW)
            assert "deleted" in out, out
            # delete F: needs all its regions
            out = self.call("delete_file", path=F)
            assert out.startswith("[WAL] Refused") and "<module>" in out, out
            done2.set()
        return {"final": f"{self.name} done", "stop": "final", "messages": self.messages, **self.stats}


r = ct.run(TASK, lambda **kw: Fake(**kw), Path(tempfile.mkdtemp(prefix="cbfnx-")), level="L6", grain="function-only")
c, tr = r["comm"], r["trace"]
edits = [e for e in tr["events"] if e["kind"] == "edit" and e["ok"]]
print("edits:", [(e["agent"], e["tool"], e.get("regions")) for e in edits])
print("refusals:", [(e["agent"], e["rule"], e.get("reason", "")[:80]) for e in tr["events"] if e["kind"] == "wal_refused"])
A, B, N = shared["A"], shared["B"], shared["N"]
assert [e["regions"] for e in edits[:4]] == [[A], [B], [N], [B]], edits
assert edits[4]["regions"] == [f"{NEW}::<module>", f"{NEW}::brand_new"] and edits[5]["tool"] == "delete_file", edits
assert shared["waited"] < 30, "agent_2 edited F while agent_1 held its own function in it"
assert c["wal_refused_no_conflict"] >= 1 and c["wal_refused_intent"] >= 3, c
patch = r["verdict"]["_patch"]
assert "# agent_1 in A" in patch and "# agent_2 in B" in patch and "zz_new_method" in patch and "agent_2 again in B" in patch
assert "brand_new" not in patch
print("enforced function-level claims team test passed")
