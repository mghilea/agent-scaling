"""Offline test for the load experiment (user, 2026-12-12; scripts/cb_make_load_suites.py), with scripted agents and the
real containers and scoring:
- a separable task of 6 codebases (cpl6_sep's first group) at L6 with the 2026-12-12 options (function locks, 60 s
  claims, shared imports, claim on edit, release on test, short log) on the simulated clock: each agent edits a
  function of its own feature's file in its own repository without posting an intent, runs a test command and stops.
  Checks: six edits, each claimed by the edit, none refused; each test command released its agent's claims; every
  edit in the patch under its repository's name; six features scored.
- L7 with the same options on a heavy task of 4 features (the first cpl4_heavy group whose file has functions): the
  agents take turns, and each edits the same function, runs a test command and stops. Checks: the edits come in turn
  order, each claimed by the edit, none refused; four features scored.

    $COOPERBENCH_PYTHON scripts/test_cooperbench_load.py
"""
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cooperbench_bench as cb  # noqa: E402
import cooperbench_team as ct  # noqa: E402
import vclock  # noqa: E402

DATA = Path(os.environ.get("COOPERBENCH_SRC", f"/scratch/{os.environ.get('USER', 'mg3117')}/cooperbench-src")) / "dataset"
OPTS = dict(level="L6", grain="function-only", shared_imports=True, claim_ttl=60, claim_on_edit=True,
            release_on_test=True, short_log=True)
TEST = "timeout 20 pytest --version"   # a test command in any repository (is_test); not installed everywhere: no matter
COMMENT = {".py": "#", ".go": "//", ".rs": "//", ".ts": "//", ".tsx": "//", ".js": "//", ".jsx": "//"}


def feature_files(repo, task, f):
    """The source files the feature's reference changes, those the region parser knows first (tests last)."""
    files = [line.split(" b/", 1)[1].strip()
             for line in open(DATA / repo / f"task{task}" / f"feature{f}" / "feature.patch", errors="replace")
             if line.startswith("diff --git")]
    return sorted(files, key=lambda x: (Path(x).suffix not in COMMENT, "test" in x.lower()))


class Secs(vclock.Latency):
    """A model call takes as many virtual seconds as its completion tokens (the fake reports the seconds as tokens)."""

    def __init__(self):
        super().__init__(c0=0.0, prefill=float("inf"), decode=1.0)

    def __call__(self, agent, prompt_tokens, completion_tokens):
        return float(completion_tokens)


class Fake:
    plan = {}   # agent -> (repo name or None, candidate files: it edits a function of the first that has one)

    def __init__(self, name, tools, system_prompt, **_):
        self.name, self.tools, self.system_prompt = name, tools, system_prompt
        self.stats = {"turns": 0, "tool_calls": 0, "tool_errors": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "max_prompt_tokens": 0, "context_drops": 0, "model_seconds": 0.0}
        self.limit_hits, self.messages, self.max_turns, self.call_seconds, self.call_tokens = 0, [], 100, [], []
        self.clock = None

    def model(self, v):
        if self.clock:
            self.clock.model_start(self.name)
            time.sleep(0.01)
            self.clock.model_end(self.name, 0, v)

    def call(self, tool, **kw):
        out = self.tools[tool][0](**kw)
        print(f"  {self.name} {tool}({', '.join(f'{k}={str(v)[:60]!r}' for k, v in kw.items())}) -> {out[:140]!r}",
              flush=True)
        return out

    def send(self, text):
        return {"final": "done", "stop": "final", "messages": self.messages, **self.stats}

    def run(self, prompt):
        repo, files = self.plan[self.name]
        bash = (lambda c: self.call("execute_bash", command=c, repo=repo)) if repo else \
            (lambda c: self.call("execute_bash", command=c))
        k = int(self.name.split("_")[1])
        self.model(3 + k)
        for f in files:
            path = f"{repo}/{f}" if repo else f
            listing = self.call("wal_regions", path=path)
            name, a, b = next((m.groups() for m in re.finditer(r"^(\S+::[^\s<(]+)\s+\(lines (\d+)-(\d+)\)", listing,
                                                               re.M)), (None, None, None))
            if name:
                break
        assert name, (files, listing)
        self.edited = (repo, f)
        self.model(2)
        text = bash(f"sed -n '{a},{b}p' {f}").rstrip("\n")
        new = f"{text}\n{COMMENT.get(Path(f).suffix, '#')} by {self.name}"
        for _ in range(5):   # a teammate's entry, or the read-before-edit rule, can come in between: read, retry
            out = self.call("replace_in_file", path=path, old=text, new=new)
            if out.startswith(path + ": replaced"):
                break
            assert "[WAL] Refused: the WAL has" in out or "you hadn't read" in out, out
            self.call("wal_read")
        assert out.startswith(path + ": replaced"), out
        self.model(1)
        out = bash(TEST)
        assert out.startswith("[WAL] Released your claims"), out
        self.model(1)
        return {"final": "done", "stop": "final", "messages": self.messages, **self.stats}


def check(r, n, sequential):
    ev, c = r["trace"]["events"], r["comm"]
    edits = [e for e in ev if e["kind"] == "edit" and e["ok"]]
    refused = [e for e in ev if e["kind"] == "wal_refused" and e.get("rule") not in ("read_before_write",)]
    auto = [e for e in ev if e["kind"] == "wal_autoclaim"]
    rel = [e for e in ev if e["kind"] == "wal_autorelease"]
    print("edits:", [(e["agent"], e["file"]) for e in edits], "| refused:", [(e["agent"], e.get("rule")) for e in refused],
          "| autoclaims", len(auto), "| autoreleases", len(rel), "| verdict", {k: r["verdict"].get(k) for k in
                                                                             ("features", "features_passed", "eval_error")})
    assert len(edits) == n and len({e["agent"] for e in edits}) == n, edits
    assert not refused, refused
    assert len(auto) == n and len(rel) == n, (auto, rel)
    assert c["sequential"] is sequential
    if sequential:
        assert [e["agent"] for e in edits] == r["comm"]["order"], ([e["agent"] for e in edits], r["comm"]["order"])
    assert r["verdict"]["features"] == n and not r["verdict"].get("eval_error"), r["verdict"]
    return edits


# ---- separable, 6 codebases, L6, simulated clock -------------------------------------------------------------------
sep = cb.load_tasks("cpl6_sep", limit=1)[0]
assert len(sep["parts"]) == 6 and len({p["name"] for p in sep["parts"]}) == 6
Fake.plan = {f"agent_{i + 1}": (p["name"], feature_files(p["repo"], p["task_id"], p["features"][0]))
             for i, p in enumerate(sep["parts"])}
agents = {}
print("separable:", Fake.plan)
r = ct.run(sep, lambda **kw: agents.setdefault(kw["name"], Fake(**kw)), Path(tempfile.mkdtemp(prefix="cbload-sep-")),
           latency=Secs(), **OPTS)
edits = check(r, 6, sequential=False)
patch = r["verdict"]["_patch"]
for me, a in agents.items():
    name, f = a.edited
    assert f"+++ b/{name}/{f}" in patch and f"by {me}" in patch, (me, name, f)
print("separable task of 6 codebases at L6 (claim on edit, release on test) on the simulated clock passed")

# ---- heavy, 4 features, L7 (L6's options, taking turns) ------------------------------------------------------------
def defines(repo, task, f, path):
    """Whether the reference's diff of path shows a function definition (so the file has a function region)."""
    text = open(DATA / repo / f"task{task}" / f"feature{f}" / "feature.patch", errors="replace").read()
    part = text.split(f"diff --git a/{path} b/{path}", 1)[-1].split("diff --git", 1)[0]
    return re.search(r"^[ +-]\s*(def|func|fn|function) \w", part, re.M) is not None


heavy, files = next((t, fs) for t in cb.load_tasks("cpl4_heavy")
                    for fs in [[x for x in feature_files(t["repo"], t["task_id"], t["features"][0])
                                if defines(t["repo"], t["task_id"], t["features"][0], x)]] if fs)
Fake.plan = {f"agent_{i + 1}": (None, files) for i in range(4)}
print("heavy:", heavy["id"], files)
r = ct.run(heavy, lambda **kw: Fake(**kw), Path(tempfile.mkdtemp(prefix="cbload-l7-")), sequential=True, **OPTS)
check(r, 4, sequential=True)
print("L7 with L6's options (claim on edit, release on test) on a heavy task of 4 features passed")
