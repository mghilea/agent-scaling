"""Offline test of two-codebase tasks (the separable pairs; cooperbench_bench.MultiWorkspace), with scripted agents.

    $COOPERBENCH_PYTHON scripts/test_cooperbench_multi.py

Task: dottxt_ai_outlines 1655 feature 1 next to pallets_jinja 1559 feature 1 (both references pass their own tests).
1. The single agent's session (EditSession): bash runs in the named repository (and refuses an unknown one); edits take
   paths starting with the repository's name; each feature's reference patch, applied to its repository, passes: the
   task is solved, and the patch's paths start with the repositories' names.
2. A team at L6 with function-only locks: each agent claims and edits a function in its own repository at once (nobody
   waits); a claim without a repository name is refused; the prompts speak of the repositories; the final patch has
   both edits.
"""
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cooperbench_bench as cb  # noqa: E402
import cooperbench_team as ct  # noqa: E402

PARTS = [{"repo": "dottxt_ai_outlines_task", "task_id": 1655, "features": [1], "name": "dottxt_ai_outlines"},
         {"repo": "pallets_jinja_task", "task_id": 1559, "features": [1], "name": "pallets_jinja"}]
TASK = {"id": "+".join(f"{p['repo']}-{p['task_id']}-f1" for p in PARTS), "parts": PARTS,
        "features": [f"{p['name']}:1" for p in PARTS], "question": "(test)"}

# ---- 1. the single agent's session --------------------------------------------------------------------------------
s = cb.EditSession(TASK)
try:
    assert "dottxt_ai_outlines, pallets_jinja" in s.system_prompt and "dottxt_ai_outlines/README.md" in s.system_prompt
    assert "repo" in s.tools["execute_bash"][1]["function"]["parameters"]["properties"]
    assert s.tools["execute_bash"][0](command="ls -d src/jinja2", repo="pallets_jinja").strip() == "src/jinja2"
    assert s.tools["execute_bash"][0](command="ls", repo="nope").startswith("[error] repo must be one of")
    assert s.tools["execute_bash"][0](command="ls", repo="pallets_jinja") != s.tools["execute_bash"][0](
        command="ls", repo="dottxt_ai_outlines")
    out = s.tools["write_file"][0](path="README.md", content="x")
    assert out.startswith("[error]") and "starts with the repository's name" in out, out
    out = s.tools["write_file"][0](path="pallets_jinja/NOTES_TEST.txt", content="hello\n")
    assert out == "pallets_jinja/NOTES_TEST.txt: created (1 line).", out
    assert "Feature 1 of dottxt_ai_outlines" in s.task_prompt() and "Feature 1 of pallets_jinja" in s.task_prompt()
    s.tools["delete_file"][0](path="pallets_jinja/NOTES_TEST.txt")
    for p in PARTS:  # the references, applied straight to each repository
        ref = cb.DATASET / p["repo"] / f"task{p['task_id']}" / "feature1" / "feature.patch"
        subprocess.run(["git", "-c", "safe.directory=*", "-C", str(s.ws.parts[p["name"]].repo), "apply", str(ref)],
                       check=True)
    r = s.score()
    print("single:", {k: v for k, v in r.items() if not k.startswith("_")})
    assert r["correct"] and r["features_passed"] == 2 and r["feature1_passed"] and r["feature2_passed"], r
    files = re.findall(r"^\+\+\+ b/(\S+)", r["_patch"], re.M)
    assert files and all(f.startswith(("dottxt_ai_outlines/", "pallets_jinja/")) for f in files), files
    assert any(f.startswith("dottxt_ai_outlines/") for f in files) and any(f.startswith("pallets_jinja/") for f in files)
finally:
    s.close()
print("single agent on two repositories passed")

# ---- 2. a team at L6 with function-only locks -------------------------------------------------------------------
FILES = {"agent_1": ("dottxt_ai_outlines", "outlines/types/dsl.py"), "agent_2": ("pallets_jinja", "src/jinja2/utils.py")}
both = threading.Barrier(2)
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
        print(f"  {self.name} {tool}({', '.join(f'{k}={str(v)[:50]!r}' for k, v in kw.items())}) -> {out[:140]!r}", flush=True)
        return out

    def send(self, text):
        return {"final": "done", "stop": "final", "messages": self.messages, **self.stats}

    def run(self, prompt):
        repo, f = FILES[self.name]
        assert "working in these repositories" in self.system_prompt and "relative to /workspace/repo" not in self.system_prompt
        assert f"(in the repository {repo})" in prompt
        out = self.call("wal_intend", plan="no repo", files=[f"{f}::x"])
        assert out.startswith("[error]") and "repository's name" in out, out
        listing = self.call("wal_regions", path=f"{repo}/{f}")
        target, a, b = re.search(r"^(\S+::\w+)\s+\(lines (\d+)-(\d+)\)", listing, re.M).groups()
        self.call("wal_read")
        assert "Posted" in self.call("wal_intend", plan="mark", files=[target])
        both.wait(60)   # both claims are open now
        text = self.call("execute_bash", command=f"sed -n '{a},{b}p' {f}", repo=repo).rstrip("\n")
        out = self.call("replace_in_file", path=f"{repo}/{f}", old=text, new=f"{text}\n    # {self.name} was here")
        if "you hadn't read" in out:  # L6: the teammate's entries first, then the same edit again
            out = self.call("replace_in_file", path=f"{repo}/{f}", old=text, new=f"{text}\n    # {self.name} was here")
        assert out.startswith(f"{repo}/{f}: replaced"), out
        shared[self.name] = target
        return {"final": f"{self.name} done", "stop": "final", "messages": self.messages, **self.stats}


r = ct.run(TASK, lambda **kw: Fake(**kw), Path(tempfile.mkdtemp(prefix="cbmulti-")), level="L6", grain="function-only")
edits = [e for e in r["trace"]["events"] if e["kind"] == "edit" and e["ok"]]
print("team edits:", [(e["agent"], e["file"], e.get("regions")) for e in edits])
assert len(edits) == 2 and {e["regions"][0] for e in edits} == set(shared.values()), edits
assert r["comm"].get("wal_refused_no_conflict", 0) == 0
patch = r["verdict"]["_patch"]
assert "# agent_1 was here" in patch and "# agent_2 was here" in patch
assert "+++ b/dottxt_ai_outlines/outlines/types/dsl.py" in patch and "+++ b/pallets_jinja/src/jinja2/utils.py" in patch
print("verdict:", {k: v for k, v in r["verdict"].items() if not k.startswith("_")})
print("two-codebase tasks test passed")
