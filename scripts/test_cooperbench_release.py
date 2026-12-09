"""Offline test of the claim options (user, 2026-12-09): --release-before-tests, --shared-imports and a short
--claim-ttl, in CooperBench teams with enforced function locks (L6, function-only), with scripted agents.

    $COOPERBENCH_PYTHON scripts/test_cooperbench_release.py

Real clock, on dottxt_ai_outlines 1655 f1+f3, file F with a class's methods A and B:
- wal_regions lists F::<imports> as shared; both agents claim it (with A, B) and both add an import: no conflict, and
  an import edit changes F::<imports> only;
- agent_1 running tests while holding claims is refused (nothing run); grep and cat aren't tests;
- agent_2 claiming A while agent_1 holds it is refused; agent_1 releases with wal_release (a file releases its claims
  in it), then running tests is allowed;
- agent_2 claims A and edits it; agent_1 claiming A back is refused, wal_wait returns once agent_2 releases A (agent_2
  still holds B), and agent_1 edits A again.
Simulated clock, claim lifetime 60 s: agent_1 claims and edits A, then thinks for 200 virtual seconds; agent_2 waiting
for A wakes when the claim expires (60 s after the edit), not at agent_1's next action; with wal_release instead, at
the release.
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
import vclock  # noqa: E402

# the final repository isn't scored (its tests take minutes): its patch is what this test checks
ct.cb.score_task = lambda task, ws: (ws.patch(), {"correct": False, "features_passed": 0, "features": 2, "patch_lines": 0,
                                                  "eval_error": None, "_test_output": {}})
TASK = {"id": "dottxt_ai_outlines_task-1655-f1-f3", "repo": "dottxt_ai_outlines_task", "task_id": 1655,
        "features": [1, 3]}
F = "outlines/types/dsl.py"
IMP = f"{F}::<imports>"
sig = {k: threading.Event() for k in ("claimed", "tried_a", "refused_a", "released", "took_a")}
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
        print(f"  {self.name} {tool}({', '.join(f'{k}={str(v)[:50]!r}' for k, v in kw.items())}) -> {out[:150]!r}",
              flush=True)
        return out

    def send(self, text):
        return {"final": "done", "stop": "final", "messages": self.messages, **self.stats}

    def text(self, region):
        listing = self.call("wal_regions", path=F)
        a, b = map(int, re.search(rf"^{re.escape(region)}\s+\(lines (\d+)-(\d+)\)", listing, re.M).groups())
        return self.call("execute_bash", command=f"sed -n '{a},{b}p' {F}").rstrip("\n")

    def edit(self, **kw):
        """L6: read the log's new entries first; a teammate's entry can still land in between, so read and retry then,
        as an agent would. Returns the edit's own result, which must be a change."""
        for _ in range(4):
            self.call("wal_read")
            out = self.call("replace_in_file", **kw)
            if not out.startswith("[WAL] Refused: the WAL has"):
                break
        assert out.startswith(F + ":") and "replaced" in out, out
        return out

    def add_import(self, module):
        first = next(line for line in self.call("execute_bash", command=f"cat {F}").splitlines()
                     if line.startswith(("import ", "from ")))
        return self.edit(path=F, old=first + "\n", new=f"{first}\nimport {module}  # {self.name}\n")

    def done(self):
        return {"final": f"{self.name} done", "stop": "final", "messages": self.messages, **self.stats}

    def run(self, prompt):
        assert "wal_release before you run tests" in self.system_prompt and "<imports>" in self.system_prompt
        if self.name == "agent_1":
            listing = self.call("wal_regions", path=F)
            assert re.search(rf"^{re.escape(IMP)}\s+\(import statements.*shared", listing, re.M), listing
            rows = re.findall(r"^(\S+::\w+\.\w+)\s+\(lines", listing, re.M)
            A, B = rows[0], rows[1]
            shared.update(A=A, B=B)
            self.call("wal_read")
            assert "Posted" in self.call("wal_intend", plan="A and an import", files=[A, IMP])
            sig["claimed"].set()
            old = self.text(A)
            assert "replaced" in self.edit(path=F, old=old, new=f"{old}\n        # agent_1 in A")
            self.call("wal_read")
            assert "replaced" in self.add_import("fractions")
            out = self.call("execute_bash", command="timeout 60 python -m pytest --version")
            assert out.startswith("[WAL] Refused") and "wal_release" in out, out
            assert not self.call("execute_bash", command=f"grep -c import {F}").startswith("[WAL]")
            sig["tried_a"].set()
            assert sig["refused_a"].wait(120)
            out = self.call("wal_release", files=[F])
            assert out.startswith("Released") and A in out and IMP in out and "no claims now" in out, out
            out = self.call("execute_bash", command="timeout 60 python -m pytest --version")
            assert not out.startswith("[WAL]"), out
            sig["released"].set()
            assert sig["took_a"].wait(120)
            self.call("wal_read")
            assert "Not posted" in self.call("wal_intend", plan="A again", files=[A]), "agent_2 holds A"
            out = self.call("wal_wait", files=[A], timeout=120)
            assert out.startswith("Free now"), out
            self.call("wal_read")
            assert "Posted" in self.call("wal_intend", plan="A again", files=[A])
            old = self.text(A)
            assert "replaced" in self.edit(path=F, old=old, new=f"{old}\n        # agent_1 again in A")
        else:
            assert sig["claimed"].wait(120)
            A, B = shared["A"], shared["B"]
            self.call("wal_read")
            assert "Posted" in self.call("wal_intend", plan="B and an import", files=[B, IMP]), "imports are shared"
            old = self.text(B)
            self.call("wal_read")
            assert "replaced" in self.edit(path=F, old=old, new=f"{old}\n        # agent_2 in B")
            self.call("wal_read")
            assert "replaced" in self.add_import("decimal")
            assert sig["tried_a"].wait(120)
            self.call("wal_read")
            assert "Not posted" in self.call("wal_intend", plan="take A", files=[A, B, IMP]), "agent_1 holds A"
            sig["refused_a"].set()
            assert sig["released"].wait(120)
            self.call("wal_read")
            assert "Posted" in self.call("wal_intend", plan="A too", files=[A, B])
            old = self.text(A)
            self.call("wal_read")
            assert "replaced" in self.edit(path=F, old=old, new=f"{old}\n        # agent_2 in A")
            sig["took_a"].set()
            time.sleep(2)
            out = self.call("wal_release", files=[A])
            assert out.startswith(f"Released {A}.") and "still hold" in out and B in out, out
        return self.done()


r = ct.run(TASK, lambda **kw: Fake(**kw), Path(tempfile.mkdtemp(prefix="cbrel-")), level="L6", grain="function-only",
           release_tests=True, shared_imports=True)
c, tr = r["comm"], r["trace"]
edits = [e for e in tr["events"] if e["kind"] == "edit" and e["ok"]]
print("edits:", [(e["agent"], e.get("regions")) for e in edits])
print("refusals:", [(e["agent"], e["rule"]) for e in tr["events"] if e["kind"] == "wal_refused"])
A, B = shared["A"], shared["B"]
assert sum(e["regions"] == [IMP] for e in edits) == 2, edits
assert c["wal_refused_release_before_test"] == 1 and c["wal_release_calls"] == 2 and c["wal_released_released"] == 3, c
assert c["wal_refused_no_conflict"] >= 2, c
patch = r["verdict"]["_patch"]
for s in ("import fractions  # agent_1", "import decimal  # agent_2", "# agent_1 in A", "# agent_2 in B", "# agent_2 in A",
          "# agent_1 again in A"):
    assert s in patch, s
print("release and shared imports test passed (real clock)\n")


# ---- simulated clock, claim lifetime 60 s ----------------------------------------------------------------------------
class Secs(vclock.Latency):
    def __init__(self):
        super().__init__(c0=0.0, prefill=float("inf"), decode=1.0)

    def __call__(self, agent, prompt_tokens, completion_tokens):
        return float(completion_tokens)


def sim(mode):
    out = {}
    ct.cb.score_task = lambda task, ws: ("", {"correct": False, "features_passed": 0, "features": 2, "patch_lines": 0,
                                              "eval_error": None, "_test_output": {}})

    class SimFake(Fake):
        def model(self, v):
            self.clock.model_start(self.name)
            time.sleep(0.01)
            self.clock.model_end(self.name, 0, v)

        def run(self, prompt):
            self.model(1)
            listing = self.tools["wal_regions"][0](path=F)
            A = re.findall(r"^(\S+::\w+\.\w+)\s+\(lines", listing, re.M)[0]
            if self.name == "agent_1":
                self.tools["wal_read"][0]()
                self.model(1)
                assert "Posted" in self.tools["wal_intend"][0](plan="A", files=[A])
                self.model(1)
                old = self.text(A)
                self.model(1)
                assert "replaced" in self.tools["replace_in_file"][0](path=F, old=old, new=old + "\n        # sim")
                out["edit_t"] = self.clock.vnow(self.name)
                if mode == "release":
                    self.model(5)
                    assert self.tools["wal_release"][0]().startswith("Released")
                    out["release_t"] = self.clock.vnow(self.name)
                self.model(200)   # a long think, then it stops
            else:
                self.model(3)
                self.tools["wal_read"][0]()
                self.model(1)
                assert "Not posted" in self.tools["wal_intend"][0](plan="A", files=[A])
                self.model(1)
                start = self.clock.vnow(self.name)
                w = self.tools["wal_wait"][0](files=[A], timeout=300)
                assert w.startswith("Free now"), w
                out["wait"] = (start, self.clock.vnow(self.name))
            return self.done()

    r = ct.run(TASK, lambda **kw: SimFake(**kw), Path(tempfile.mkdtemp(prefix="cbrelsim-")), level="L6",
               grain="function-only", release_tests=True, claim_ttl=60, latency=Secs())
    rel = [e for e in r["trace"]["wal_log"] if e["kind"] == "release"]
    print(mode, "wait", out["wait"], "edit at", out["edit_t"], "releases", [(e["t"], e["reason"]) for e in rel])
    return out, rel


out, rel = sim("expire")
assert abs(out["wait"][1] - (out["edit_t"] + 60)) < 2, out          # woke when the claim expired, not at ~200
assert rel[0]["reason"] == "expired", rel
out, rel = sim("release")
assert abs(out["wait"][1] - out["release_t"]) < 1 and out["wait"][1] < out["edit_t"] + 30, out
assert rel[0]["reason"] == "released", rel
print("claim lifetime and release on the simulated clock test passed")
