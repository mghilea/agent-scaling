"""Offline test of --catchup-skip-releases (user, 2026-12-14): at L6 with the 2026-12-12 options (function locks, 60 s
claims, shared imports, claim on edit, release on test, short log), unread releases don't refuse an edit; other unread
entries still do. Scripted agents, real clock, on dottxt_ai_outlines 1655 f1+f3 (file F, methods A and B).

    $COOPERBENCH_PYTHON scripts/test_cooperbench_skiprel.py

1. agent_1 edits A (claimed by the edit); agent_2 reads the log (agent_1's claim and edit).
2. agent_1 runs tests: its claims are released (release entries, unread by both).
3. agent_2 edits B: with the switch it goes through (the releases are passed over, an event notes them); its next
   wal_read shows them. Without the switch it is refused first (read_before_write) and shown them.
4. agent_1 reads the log (agent_2's claim and edit), edits A (claiming it again), runs tests again (a new release) and
   edits A once more: with the switch it goes through although its own release is unread; without it, refused.
5. agent_2 edits B again: refused in both cases, since agent_1's new claim and edit are unread, not only releases.
The system prompt names the exception only with the switch.
"""
import re
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cooperbench_team as ct  # noqa: E402

ct.cb.score_task = lambda task, ws: (ws.patch(), {"correct": False, "features_passed": 0, "features": 2, "patch_lines": 0,
                                                  "eval_error": None, "_test_output": {}})
TASK = {"id": "dottxt_ai_outlines_task-1655-f1-f3", "repo": "dottxt_ai_outlines_task", "task_id": 1655,
        "features": [1, 3]}
F = "outlines/types/dsl.py"
TEST = "timeout 60 python -m pytest --version"
OPTS = dict(level="L6", grain="function-only", shared_imports=True, claim_ttl=60, claim_on_edit=True,
            release_on_test=True, short_log=True)


def scenario(skip):
    sig = {k: threading.Event() for k in ("edited", "read", "tested", "b_done", "a_again")}
    shared, outs = {}, {}

    class Fake:
        def __init__(self, name, tools, system_prompt, **_):
            self.name, self.tools, self.system_prompt = name, tools, system_prompt
            self.stats = {"turns": 0, "tool_calls": 0, "tool_errors": 0, "prompt_tokens": 0, "completion_tokens": 0,
                          "max_prompt_tokens": 0, "context_drops": 0, "model_seconds": 0.0}
            self.limit_hits, self.messages, self.max_turns, self.call_seconds, self.call_tokens = 0, [], 100, [], []
            self.clock = None

        def call(self, tool, **kw):
            out = self.tools[tool][0](**kw)
            print(f"  [{'skip' if skip else 'base'}] {self.name} {tool}({', '.join(f'{k}={str(v)[:40]!r}' for k, v in kw.items())})"
                  f" -> {out[:150]!r}", flush=True)
            return out

        def text(self, region):
            listing = self.call("wal_regions", path=F)
            a, b = map(int, re.search(rf"^{re.escape(region)}\s+\(lines (\d+)-(\d+)\)", listing, re.M).groups())
            return self.call("execute_bash", command=f"sed -n '{a},{b}p' {F}").rstrip("\n")

        def edit(self, region, mark):
            old = self.text(region)
            return self.call("replace_in_file", path=F, old=old, new=f"{old}\n        # {mark}")

        def send(self, text):
            return self.done()

        def done(self):
            return {"final": "done", "stop": "final", "messages": self.messages, **self.stats}

        def run(self, prompt):
            assert ("(other than releases of claims)" in self.system_prompt) is skip, "the rule text names the exception"
            if self.name == "agent_1":
                rows = re.findall(r"^(\S+::\w+\.\w+)\s+\(lines", self.call("wal_regions", path=F), re.M)
                shared.update(A=rows[0], B=rows[1])
                assert self.edit(shared["A"], "agent_1 in A").startswith(F + ": replaced")
                sig["edited"].set()
                assert sig["read"].wait(120)
                assert self.call("execute_bash", command=TEST).startswith("[WAL] Released your claims")
                sig["tested"].set()
                assert sig["b_done"].wait(120)
                self.call("wal_read")
                assert self.edit(shared["A"], "agent_1 second in A").startswith(F + ": replaced")
                assert self.call("execute_bash", command=TEST).startswith("[WAL] Released your claims")
                outs["a_again"] = self.edit(shared["A"], "agent_1 again in A")
                if not skip:   # refused once to show it its own releases; then it goes through
                    assert outs["a_again"].startswith("[WAL] Refused: the WAL has"), outs["a_again"]
                    outs["a_again"] = self.edit(shared["A"], "agent_1 again in A")
                assert outs["a_again"].startswith(F + ": replaced"), outs["a_again"]
                sig["a_again"].set()
            else:
                assert sig["edited"].wait(120)
                outs["read1"] = self.call("wal_read")
                sig["read"].set()
                assert sig["tested"].wait(120)
                outs["b1"] = self.edit(shared["B"], "agent_2 in B")
                if not skip:
                    assert outs["b1"].startswith("[WAL] Refused: the WAL has") and "released" in outs["b1"], outs["b1"]
                    outs["b1"] = self.edit(shared["B"], "agent_2 in B")
                assert outs["b1"].startswith(F + ": replaced"), outs["b1"]
                outs["read2"] = self.call("wal_read")
                sig["b_done"].set()
                assert sig["a_again"].wait(120)
                outs["b2"] = self.edit(shared["B"], "agent_2 again in B")
                assert outs["b2"].startswith("[WAL] Refused: the WAL has") and "agent_1" in outs["b2"], outs["b2"]
                outs["b2"] = self.edit(shared["B"], "agent_2 again in B")
                assert outs["b2"].startswith(F + ": replaced"), outs["b2"]
            return self.done()

    r = ct.run(TASK, lambda **kw: Fake(**kw), Path(tempfile.mkdtemp(prefix="cbskiprel-")), skip_releases=skip, **OPTS)
    ev, c = r["trace"]["events"], r["comm"]
    refused = [(e["agent"], e["rule"]) for e in ev if e["kind"] == "wal_refused"]
    skips = [(e["agent"], e["at"], e["n"]) for e in ev if e["kind"] == "wal_release_skip"]
    print(f"{'skip' if skip else 'base'}: refusals {refused} | release skips {skips}")
    return outs, refused, skips, c


outs, refused, skips, c = scenario(skip=True)
assert refused == [("agent_2", "read_before_write")], refused   # only agent_1's new change refuses
assert ("agent_2", "write", 1) in [(a, w, min(n, 1)) for a, w, n in skips] and any(a == "agent_1" for a, _, _ in skips), skips
assert "released" in outs["read2"], ("the passed-over releases show at the next read", outs["read2"])
assert c["wal_release_skips"] == len(skips) >= 2, c
print("skip releases: releases don't refuse an edit, other entries still do, and the releases show at the next read\n")

outs, refused, skips, c = scenario(skip=False)
assert sorted(refused) == [("agent_1", "read_before_write"), ("agent_2", "read_before_write"),
                           ("agent_2", "read_before_write")], refused
assert not skips and "wal_release_skips" not in c, c
print("without the switch: unread releases refuse edits, the agent's own included (as before)")
print("catch-up skip releases test passed")
