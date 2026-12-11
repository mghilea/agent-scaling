"""Offline test of the token-saving log options (user, 2026-12-11): --claim-on-edit, --release-on-test and --short-log,
in CooperBench teams with enforced function locks (L6, function-only), shared imports and 60 s claims, with scripted
agents.

    $COOPERBENCH_PYTHON scripts/test_cooperbench_lean.py

Real clock, on dottxt_ai_outlines 1655 f1+f3, file F with a class's methods A and B:
- the system prompt says an edit claims what it changes and running tests releases claims; there is no wal_release;
- agent_1 edits A and adds an import without posting an intent: both edits go through and claim A and F::<imports>;
- agent_2 edits B and adds an import the same way (imports are shared); its edit of A is refused (agent_1 holds A), and
  nothing is claimed for it;
- agent_1 runs tests: its claims are released first (reason "tests") and the command runs; agent_2's edit of A then
  goes through, and agent_1's next edit of A is refused;
- compact entries: claims by an edit, edits without the tool name and "-> done", the two releases on one line.
Simulated clock: agent_2 waiting for A wakes when agent_1 runs tests, not at its next action 200 s later.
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

ct.cb.score_task = lambda task, ws: (ws.patch(), {"correct": False, "features_passed": 0, "features": 2, "patch_lines": 0,
                                                  "eval_error": None, "_test_output": {}})
TASK = {"id": "dottxt_ai_outlines_task-1655-f1-f3", "repo": "dottxt_ai_outlines_task", "task_id": 1655,
        "features": [1, 3]}
F = "outlines/types/dsl.py"
IMP = f"{F}::<imports>"
TEST = "timeout 60 python -m pytest --version"
OPTS = dict(level="L6", grain="function-only", shared_imports=True, claim_ttl=60, claim_on_edit=True,
            release_on_test=True, short_log=True)
sig = {k: threading.Event() for k in ("claimed", "refused_a", "released", "took_a")}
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
        print(f"  {self.name} {tool}({', '.join(f'{k}={str(v)[:50]!r}' for k, v in kw.items())}) -> {out[:160]!r}",
              flush=True)
        return out

    def send(self, text):
        return self.done()

    def text(self, region):
        listing = self.call("wal_regions", path=F)
        a, b = map(int, re.search(rf"^{re.escape(region)}\s+\(lines (\d+)-(\d+)\)", listing, re.M).groups())
        return self.call("execute_bash", command=f"sed -n '{a},{b}p' {F}").rstrip("\n")

    def try_edit(self, **kw):
        """Read the log's new entries, then edit; a teammate's entry can land in between: read and retry then."""
        for _ in range(4):
            self.call("wal_read")
            out = self.call("replace_in_file", **kw)
            if not out.startswith("[WAL] Refused: the WAL has"):
                return out
        return out

    def edit(self, **kw):
        out = self.try_edit(**kw)
        assert out.startswith(F + ":") and "replaced" in out, out
        return out

    def add_import(self, module):
        first = next(line for line in self.call("execute_bash", command=f"cat {F}").splitlines()
                     if line.startswith(("import ", "from ")))
        return self.edit(path=F, old=first + "\n", new=f"{first}\nimport {module}  # {self.name}\n")

    def done(self):
        return {"final": f"{self.name} done", "stop": "final", "messages": self.messages, **self.stats}

    def run(self, prompt):
        sp = self.system_prompt
        assert ct.BEFORE_AUTO in sp and ct.BEFORE not in sp, "intents are optional"
        assert "An edit claims for you every function it changes" in sp and "first releases every claim you hold" in sp
        assert "wal_release" not in self.tools and "wal_release" not in sp
        if self.name == "agent_1":
            rows = re.findall(r"^(\S+::\w+\.\w+)\s+\(lines", self.call("wal_regions", path=F), re.M)
            A, B = rows[0], rows[1]
            shared.update(A=A, B=B)
            old = self.text(A)
            self.edit(path=F, old=old, new=f"{old}\n        # agent_1 in A")     # no intent posted: claimed by the edit
            self.add_import("fractions")
            sig["claimed"].set()
            assert sig["refused_a"].wait(120)
            out = self.call("execute_bash", command=TEST)
            assert out.startswith("[WAL] Released your claims (") and A in out.splitlines()[0] and IMP in out, out
            assert "pytest" in out.split("\n", 1)[1], out          # and the command ran
            assert not self.call("execute_bash", command=f"grep -c import {F}").startswith("[WAL]"), "grep isn't a test"
            sig["released"].set()
            assert sig["took_a"].wait(120)
            old = self.text(A)
            out = self.try_edit(path=F, old=old, new=f"{old}\n        # agent_1 again in A")
            assert out.startswith("[WAL] Refused:") and "conflicts with agent_2's open claim" in out, out
            shared["log"] = self.call("wal_read", all=True)
        else:
            assert sig["claimed"].wait(120)
            A, B = shared["A"], shared["B"]
            old = self.text(B)
            self.edit(path=F, old=old, new=f"{old}\n        # agent_2 in B")
            self.add_import("decimal")                                          # imports are shared
            old = self.text(A)
            out = self.try_edit(path=F, old=old, new=f"{old}\n        # agent_2 in A")
            assert out.startswith("[WAL] Refused:") and "conflicts with agent_1's open claim" in out, out
            sig["refused_a"].set()
            assert sig["released"].wait(120)
            old = self.text(A)
            self.edit(path=F, old=old, new=f"{old}\n        # agent_2 in A")
            sig["took_a"].set()
            time.sleep(3)
        return self.done()


r = ct.run(TASK, lambda **kw: Fake(**kw), Path(tempfile.mkdtemp(prefix="cblean-")), **OPTS)
c, tr = r["comm"], r["trace"]
A, B = shared["A"], shared["B"]
auto = [(e["agent"], e["auto"]) for e in tr["wal_log"] if e["kind"] == "intent"]
print("claims by edits:", auto)
print("refusals:", [(e["agent"], e["rule"]) for e in tr["events"] if e["kind"] == "wal_refused"])
assert ("agent_1", [A]) in auto and ("agent_1", [IMP]) in auto and ("agent_2", [B]) in auto and ("agent_2", [IMP]) in auto
assert ("agent_2", [A]) in auto and len(auto) == 5, auto
last = [e for e in tr["wal_log"] if e["kind"] == "intent" and e["agent"] == "agent_2"][-1]
assert {x["target"] for x in last["claims"]} == {A, B, IMP}, "a claim by an edit keeps the agent's other claims"
assert c["wal_autoclaims"] == 5 and c["wal_autoreleases"] == 1 and c["wal_autoreleased_claims"] == 2, c
assert c["wal_released_tests"] == 2 and c["wal_intents"] == 0, c
assert c["wal_refused_intent"] == 0 and c["wal_refused_no_conflict"] >= 2, c
log = shared["log"]
assert re.search(rf"^#\d+ agent_1 claimed {re.escape(A)} \(by an edit\)$", log, re.M), log
assert re.search(rf"^#\d+-\d+ agent_1 released {re.escape(A)}, {re.escape(IMP)} \(tests\)$", log, re.M), log
assert re.search(rf"^#\d+ agent_2 {re.escape(F)}: replaced lines \d+-\d+ \(\d+ lines\) with \d+ lines\.$", log, re.M), log
assert "repo.edit" not in log and "-> done" not in log and "INTENT" not in log, log
patch = r["verdict"]["_patch"]
for s in ("import fractions  # agent_1", "import decimal  # agent_2", "# agent_1 in A", "# agent_2 in B", "# agent_2 in A"):
    assert s in patch, s
assert "# agent_1 again in A" not in patch
print("claim on edit, release on test and short log test passed (real clock)\n")


# ---- simulated clock: a teammate waiting for A wakes when agent_1 runs tests ------------------------------------------
class Secs(vclock.Latency):
    def __init__(self):
        super().__init__(c0=0.0, prefill=float("inf"), decode=1.0)

    def __call__(self, agent, prompt_tokens, completion_tokens):
        return float(completion_tokens)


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
        A = re.findall(r"^(\S+::\w+\.\w+)\s+\(lines", self.tools["wal_regions"][0](path=F), re.M)[0]
        if self.name == "agent_1":
            self.model(1)
            old = self.text(A)
            self.model(1)
            res = self.tools["replace_in_file"][0](path=F, old=old, new=old + "\n        # sim")
            assert res.startswith(F + ": replaced"), res
            out["edit_t"] = self.clock.vnow(self.name)
            self.model(40)    # holds A while agent_2 tries it (claims last 60 s without an edit)
            out["test_start"] = self.clock.vnow(self.name)
            res = self.tools["execute_bash"][0](command=TEST)
            assert res.startswith("[WAL] Released"), res
            out["test_t"] = self.clock.vnow(self.name)
            self.model(200)   # a long think, then it stops
        else:
            self.model(25)    # after agent_1's edit, whatever its commands take in real time
            self.tools["wal_read"][0]()
            self.model(1)
            old = self.text(A)
            self.model(1)
            res = self.tools["replace_in_file"][0](path=F, old=old, new=old + "\n        # sim 2")
            assert "conflicts with agent_1's open claim" in res, res
            self.model(1)
            start = self.clock.vnow(self.name)
            w = self.tools["wal_wait"][0](files=[A], timeout=300)
            assert w.startswith("Free now"), w
            out["wait"] = (start, self.clock.vnow(self.name))
        return self.done()


r = ct.run(TASK, lambda **kw: SimFake(**kw), Path(tempfile.mkdtemp(prefix="cbleansim-")), latency=Secs(), **OPTS)
rel = [e for e in r["trace"]["wal_log"] if e["kind"] == "release"]
if "wait" not in out:
    print("agent stops:", r["comm"]["agent_stops"])
    print([e for e in r["trace"]["events"] if e["kind"] in ("idle", "error", "agent_error")][-4:])
print("wait", out["wait"], "tests at", out["test_t"], "releases", [(e["t"], e["reason"]) for e in rel])
assert rel[0]["reason"] == "tests", rel
assert out["test_start"] - 0.5 <= out["wait"][1] <= out["test_t"] + 1 and out["wait"][1] < out["edit_t"] + 60, out
print("release on test on the simulated clock test passed")
