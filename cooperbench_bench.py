"""CooperBench tasks for our own agent harness (agent.py --benchmark cooperbench), instead of CooperBench's agents.

    $COOPERBENCH_PYTHON agent.py --benchmark cooperbench --subset core [--limit N] --repair-calls

A task is one feature pair of a CooperBench task (dataset/subsets/<subset>.json): two features to add to one repository.
The single agent (CooperBench's "solo" setting) gets both feature descriptions, combined as CooperBench's solo runner
does, and one tool, execute_bash, which runs in its own Apptainer container of the task's image
(cooperbench.infra.apptainer, from cooperbench/apptainer.patch) with the repository at /workspace/repo. Its submission
is what it leaves changed in the working tree (no commit or pull request), taken as a git diff, and graded by
CooperBench's own test_solo: each feature's tests run on that patch in a fresh container; the task counts as solved
only if both features' tests pass.

Runs with CooperBench's venv ($COOPERBENCH_PYTHON, from COOPERBENCH=1 source setup.sh) and source tree
($COOPERBENCH_SRC). CooperBench's dataset license is unknown: task contents stay out of git and off artifact pages.
"""
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

SRC = Path(os.environ.get("COOPERBENCH_SRC", f"/scratch/{getpass.getuser()}/cooperbench-src"))
DATASET = SRC / "dataset"
sys.path.insert(0, str(SRC / "src"))

from cooperbench.eval.backends import get_backend  # noqa: E402
from cooperbench.eval.sandbox import _filter_test_files, _run_tests, _write_patch, test_solo  # noqa: E402
from cooperbench.infra.apptainer import APPTAINER, Container, ensure_image  # noqa: E402
from cooperbench.utils import get_image_name  # noqa: E402

REPO = "/workspace/repo"
COMMAND_TIMEOUT = 600        # seconds per command (tests can be slow)
MAX_TOOL_OUTPUT = 12000      # characters of a command's output the agent sees

SYSTEM_PROMPT = """You are a software engineer working in a git repository at /workspace/repo, inside a Linux container.
You have one tool, execute_bash, which runs a bash command in /workspace/repo and returns its output (stdout and stderr
together) and exit code. Each command runs in a new shell: `cd` and environment variables don't carry over, but files
you change do. Commands time out after 10 minutes; don't start servers or anything interactive.

Implement the features described in the task:
1. Read the relevant code first (ls, grep, sed -n, cat).
2. Make the changes: edit files with sed, python, or by writing them out (cat > file <<'EOF' ... EOF).
3. Check your work: build the code and run the relevant existing tests, or a small script of your own.
Your changes to the working tree are your submission: you don't need to commit or open a pull request. Don't edit or
add test files; hidden tests will check each feature. When both features are done, reply with a short summary of what
you changed, without calling a tool."""


OUR_SUBSETS = Path(__file__).resolve().parent / "cooperbench" / "subsets"  # ours, e.g. core3 (feature ids only)


def repo_name(repo):
    """A codebase's short name, for paths in two-codebase tasks: go_chi_task -> go_chi."""
    return repo.removesuffix("_task")


def load_tasks(subset="core", limit=None, offset=0):
    """One task per feature set of the subset (pairs, or groups in the team3 subsets), in the subset's order. The
    subset is CooperBench's (dataset/subsets) or ours (cooperbench/subsets).

    Ours can also hold two-codebase tasks ("multi": the separable pairs, user 2026-12-07): each feature from a different
    codebase, worked on side by side (MultiWorkspace). Such a task has parts, one per codebase ({repo, task_id, features,
    name}), and features labelled name:f."""
    path = OUR_SUBSETS / f"{subset}.json"
    spec = json.load(open(path if path.exists() else DATASET / "subsets" / f"{subset}.json"))
    tasks = [{"id": f"{t['repo']}-{t['task_id']}-" + "-".join(f"f{f}" for f in fs), "repo": t["repo"],
              "task_id": t["task_id"], "features": list(fs),
              "question": f"(CooperBench {t['repo']} task {t['task_id']}, features {', '.join(map(str, fs))})"}
             for t in spec.get("tasks", []) for fs in (t.get("pairs") or t.get("groups") or [])]
    for m in spec.get("multi", []):
        parts = [{"repo": p["repo"], "task_id": p["task_id"], "features": [p["feature"]], "name": repo_name(p["repo"])}
                 for p in m["parts"]]
        tasks.append({"id": "+".join(f"{p['repo']}-{p['task_id']}-f{p['features'][0]}" for p in parts), "parts": parts,
                      "features": [f"{p['name']}:{p['features'][0]}" for p in parts],
                      "question": "(CooperBench, " + "; ".join(f"{p['repo']} task {p['task_id']} feature {p['features'][0]}"
                                                               for p in parts) + ")"})
    tasks = tasks[offset:]
    return tasks[:limit] if limit else tasks


def feature_text(task, i):
    """The task's i-th feature, as the agent working on it sees it (in a two-codebase task, with its codebase)."""
    if "parts" in task:
        p = task["parts"][i]
        f = p["features"][0]
        md = DATASET / p["repo"] / f"task{p['task_id']}" / f"feature{f}" / "feature.md"
        return f"## Feature {f} of {p['name']} (in the repository {p['name']})\n\n{md.read_text()}"
    f = task["features"][i]
    md = DATASET / task["repo"] / f"task{task['task_id']}" / f"feature{f}" / "feature.md"
    return f"## Feature {f}\n\n{md.read_text()}"


def _schema(name, description, params):
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": params, "required": list(params)}}}


class Session:
    """One feature pair: the task's container, the agent's tool, its patch and its score."""

    def __init__(self, task):
        if "parts" in task:
            raise ValueError("two-codebase tasks run with the edit tools (--edit-tools) or as teams")
        self.task = task
        self.container = Container(get_image_name(task["repo"], task["task_id"]))
        self.reminded = False
        self.tools = {"execute_bash": (self.execute_bash, _schema(
            "execute_bash", "Run a bash command in /workspace/repo and return its output and exit code.",
            {"command": {"type": "string", "description": "The bash command to run"}}))}

    def execute_bash(self, command):
        try:
            r = self.container.run(["bash", "-lc", command], cwd=REPO, timeout=COMMAND_TIMEOUT)
        except Exception as e:  # e.g. the timeout
            return f"[error] {type(e).__name__}: {e}"
        return f"{r.stdout}\n[exit code {r.returncode}]" if r.returncode else (r.stdout or "[no output]")

    def task_prompt(self):
        """Both features, combined as CooperBench's solo runner combines them."""
        return "\n\n---\n\n".join(feature_text(self.task, i) for i in range(len(self.task["features"])))

    def patch(self):
        """Everything the agent changed in the working tree, new files included, as a diff against the base commit."""
        r = self.container.run(["bash", "-c", "git add -A >/dev/null 2>&1; git diff --cached --binary HEAD"],
                               cwd=REPO, timeout=COMMAND_TIMEOUT)
        return r.stdout if r.returncode == 0 else ""

    def score(self):
        patch = self.patch()
        a, b = self.task["features"]
        r = test_solo(self.task["repo"], self.task["task_id"], a, b, patch=patch, backend="apptainer",
                      dataset_dir=DATASET)
        f1, f2 = r.get("feature1") or {}, r.get("feature2") or {}
        return {"correct": bool(r.get("both_passed")), "feature1_passed": bool(f1.get("passed")),
                "feature2_passed": bool(f2.get("passed")), "patch_lines": r.get("patch_lines", 0),
                "eval_error": r.get("error"), "reminded": self.reminded,
                "_patch": patch, "_test_output": {"feature1": f1.get("test_output", ""), "feature2": f2.get("test_output", "")}}

    def close(self):
        self.container.remove()


# ---- edit tools: bash can't change the repository; edits go through tools (and, in teams, the write-ahead log) ----

EDIT_PROMPT = """You are a software engineer working in a git repository at /workspace/repo, inside a Linux container.
Tools:
- execute_bash runs a bash command in /workspace/repo and returns its output and exit code. Use it to read code, build
  and run tests. It can't change the repository: anything a command writes there is discarded when it ends (files it
  writes elsewhere, like caches in your home directory, are kept). Each command runs in a new shell and times out after
  10 minutes; don't start servers or anything interactive.
- write_file(path, content) creates a file or replaces its whole content.
- replace_in_file(path, old, new) replaces one exact occurrence of `old` in a file with `new` (copy `old` exactly from
  the file, with enough lines around it to be unique).
- delete_file(path) deletes a file.
Paths are relative to /workspace/repo.

Implement the feature(s) described in the task: read the relevant code first, make the changes with the edit tools,
then check them (build, run the relevant existing tests or a small script). Your changes to the repository are your
submission: you don't need to commit. Don't edit or add test files; hidden tests will check each feature. When you are
done, reply with a short summary of what you changed, without calling a tool."""

# Two-codebase tasks (the separable pairs): the same tools, with a repository to name
EDIT_PROMPT_MULTI = """You are a software engineer working on {n} git repositories, each in its own Linux container: {names}.
Tools:
- execute_bash(command, repo) runs a bash command in the repository `repo` (one of {names}: in its container, at
  /workspace/repo) and returns its output and exit code. Use it to read code, build and run tests. It can't change the
  repository: anything a command writes there is discarded when it ends (files it writes elsewhere, like caches in your
  home directory, are kept). Each command runs in a new shell and times out after 10 minutes; don't start servers or
  anything interactive.
- write_file(path, content) creates a file or replaces its whole content.
- replace_in_file(path, old, new) replaces one exact occurrence of `old` in a file with `new` (copy `old` exactly from
  the file, with enough lines around it to be unique).
- delete_file(path) deletes a file.
Paths for the edit tools start with the repository's name, then the path inside the repository: e.g. "{first}/README.md"
is README.md at the top of {first}.

Implement the feature(s) described in the task: each names its repository. Read the relevant code first, make the
changes with the edit tools, then check them (build, run the relevant existing tests or a small script). Your changes to
the repositories are your submission: you don't need to commit. Don't edit or add test files; hidden tests will check
each feature. When you are done, reply with a short summary of what you changed, without calling a tool."""


def edit_prompt(task):
    if "parts" not in task:
        return EDIT_PROMPT
    names = [p["name"] for p in task["parts"]]
    return EDIT_PROMPT_MULTI.format(n=len(names), names=", ".join(names), first=names[0])


def bash_schema(task):
    """execute_bash's schema: with a repo argument in two-codebase tasks."""
    params = {"command": {"type": "string", "description": "The bash command to run"}}
    where = "/workspace/repo"
    if "parts" in task:
        names = [p["name"] for p in task["parts"]]
        params["repo"] = {"type": "string", "enum": names, "description": "The repository to run it in"}
        where = "the repository (one of " + ", ".join(names) + ")"
    return _schema("execute_bash", f"Run a bash command in {where} (read-only: changes to the repository are discarded) "
                   "and return its output and exit code.", params)


# Directories bash may write in the repository without it counting as a change it tried to make (build outputs, caches)
_SCRATCH = ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".egg-info", "node_modules", "/target/",
            "/build/", "/dist/", ".git/")


_CHECKED = set()


def _intact(root):
    """Whether an unpacked image still has its whole repository. /scratch's purge deletes old files, and an image's files
    keep their (old) dates, so an image unpacked weeks ago can lose files while its directories stay; git then fails or
    lists tracked files that are gone. (On 2026-12-07 every image that had lost files had lost its .complete marker too,
    so ensure_image rebuilt it; this guards the case where the marker survives.)"""
    try:
        r = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(Path(root) / REPO.lstrip("/")), "ls-files",
                            "--deleted"], capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0 and not r.stdout.strip()


def _ensure_image(image, tries=6):
    """Unpack the task's image on this node, retrying with growing pauses: many jobs pulling at once can hit Docker
    Hub's limit for anonymous pulls (on 2026-11-18, 51 task runs failed this way). The last failure keeps the build's
    own error output. An image that has lost files (_intact) is unpacked again, once per process."""
    for i in range(tries):
        try:
            root = ensure_image(image)
            if image not in _CHECKED:
                _CHECKED.add(image)
                if not _intact(root):
                    (Path(root) / ".complete").unlink(missing_ok=True)
                    root = ensure_image(image)
            return root
        except subprocess.CalledProcessError as e:
            if i == tries - 1:
                raise RuntimeError(f"building {image} failed {tries} times; last error: "
                                   f"{(e.stderr or e.stdout or '').strip()[-500:]}") from e
            time.sleep(60 * (i + 1))


def _lines(n):
    return f"{n} line{'' if n == 1 else 's'}"


def _rmtree(path):
    subprocess.run(["chmod", "-R", "u+rwX", str(path)], capture_output=True)
    shutil.rmtree(path, ignore_errors=True)


class Workspace:
    """The task's repository in one container, shared by the agents working on it. Bash commands see it read-only
    (each runs on a throwaway overlay); the edit methods change it directly. Thread-safe: edits take self.lock."""

    def __init__(self, task):
        self.task = task
        image = get_image_name(task["repo"], task["task_id"])
        _ensure_image(image)
        self.container = Container(image)
        self.repo = self.container.root / REPO.lstrip("/")
        self.lock = threading.RLock()
        self.homes = {}

    def _home(self, agent):
        """The agent's own HOME (a copy of the image's /root, where images install tools such as rustup's toolchain)
        and /tmp, kept from one command to the next."""
        if agent not in self.homes:
            home, tmp = self.container.dir / f"home-{agent}", self.container.dir / f"tmp-{agent}"
            image_root = self.container.root / "root"
            if not home.exists() and image_root.is_dir():
                subprocess.run(["cp", "-a", "--reflink=auto", str(image_root), str(home)], check=True)
            home.mkdir(exist_ok=True)
            tmp.mkdir(exist_ok=True)
            self.homes[agent] = (home, tmp)
        return self.homes[agent]

    def bash(self, command, agent="agent", timeout=COMMAND_TIMEOUT):
        """Run a command on a throwaway overlay of the container; returns its output and, if it tried to change files
        in the repository, a note that those changes were discarded."""
        home, tmp = self._home(agent)
        upper = self.container.dir / f"overlay-{uuid.uuid4().hex[:8]}"
        upper.mkdir()
        cmd = [APPTAINER, "-s", "exec", "--containall", "--overlay", str(upper), "--bind", f"{tmp}:/tmp",
               "--home", f"{home}:/root", "--pwd", REPO, str(self.container.root), "bash", "-c", command]
        try:
            r = subprocess.run(cmd, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            out = f"{r.stdout}\n[exit code {r.returncode}]" if r.returncode else (r.stdout or "[no output]")
        except subprocess.TimeoutExpired:
            out = f"[error] the command timed out after {timeout} s"
        changed = []
        written = upper / "upper" / REPO.lstrip("/")
        if written.exists():
            for f in written.rglob("*"):
                rel = "/" + str(f.relative_to(written))
                if (f.is_file() or f.is_symlink()) and not any(x in rel for x in _SCRATCH):
                    changed.append(rel.lstrip("/"))
        _rmtree(upper)
        if changed:
            shown = ", ".join(sorted(changed)[:6]) + (f" and {len(changed) - 6} more" if len(changed) > 6 else "")
            out += (f"\n[note] bash can't change the repository: what this command wrote there ({shown}) was discarded. "
                    "Use write_file, replace_in_file or delete_file to change files.")
        return out

    def _resolve(self, path):
        rel = os.path.normpath(str(path).strip().lstrip("/").removeprefix("workspace/repo/"))
        if rel.startswith("..") or rel in (".", ""):
            return None, f"[error] {path!r} is not a file in the repository"
        return self.repo / rel, rel

    # Each edit returns "<file>: <what changed>" (or an error starting with [error]); in teams with the log, that text
    # is also the change's entry.
    def write_file(self, path, content):
        target, rel = self._resolve(path)
        if target is None:
            return rel
        with self.lock:
            if target.is_dir():
                return f"[error] {rel} is a directory"
            before = target.read_text(errors="replace") if target.is_file() else None
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content)
            except OSError as e:
                return f"[error] couldn't write {rel}: {e.strerror or e}"
        n = len(content.splitlines())
        return (f"{rel}: created ({_lines(n)})." if before is None
                else f"{rel}: replaced the whole file ({_lines(len(before.splitlines()))}) with {_lines(n)}.")

    def replace_in_file(self, path, old, new):
        target, rel = self._resolve(path)
        if target is None:
            return rel
        with self.lock:
            if not target.is_file():
                return f"[error] no such file: {rel}"
            text = target.read_text(errors="replace")
            n = text.count(old) if old else 0
            if n != 1:
                return (f"[error] `old` occurs {n} times in {rel}; it must occur exactly once (copy it exactly from the "
                        "file, with enough surrounding lines to be unique). Nothing was changed.")
            target.write_text(text.replace(old, new, 1))
        a = text.count("\n", 0, text.index(old)) + 1
        b = a + old.count("\n") - old.endswith("\n")
        lines = f"line {a}" if a == b else f"lines {a}-{b}"
        return f"{rel}: replaced {lines} ({_lines(b - a + 1)}) with {_lines(len(new.splitlines()))}."

    def delete_file(self, path):
        target, rel = self._resolve(path)
        if target is None:
            return rel
        with self.lock:
            if not target.is_file():
                return f"[error] no such file: {rel}"
            n = len(target.read_text(errors="replace").splitlines())
            target.unlink()
        return f"{rel}: deleted ({_lines(n)})."

    def patch(self):
        """Everything changed in the repository, new files included, as a diff against the base commit."""
        out = self.bash("git add -A >/dev/null 2>&1; git diff --cached --binary HEAD", agent="_scorer")
        return out if not out.startswith(("[error]", "[no output]")) and "[exit code" not in out else ""

    def remove(self):
        self.container.remove()


class MultiWorkspace:
    """Two-codebase tasks: each part's repository in a container of its own (a Workspace each), side by side. Paths
    start with the repository's name ("go_chi/mux.go"); bash commands name their repository. Workspace's interface
    otherwise, with one lock for every edit."""

    def __init__(self, task):
        self.task, self.parts = task, {}
        self.lock = threading.RLock()
        try:
            for p in task["parts"]:
                w = Workspace(p)
                w.lock = self.lock
                self.parts[p["name"]] = w
        except BaseException:
            self.remove()
            raise

    def bash(self, command, agent="agent", timeout=COMMAND_TIMEOUT, repo=None):
        if repo not in self.parts:
            return f"[error] repo must be one of {', '.join(self.parts)}"
        return self.parts[repo].bash(command, agent, timeout)

    def _split(self, path):
        p = os.path.normpath(str(path).strip().lstrip("/").removeprefix("workspace/"))
        name, _, rest = p.partition("/")
        if name not in self.parts:
            return None, None, (f"[error] {path!r}: a path starts with the repository's name ({' or '.join(self.parts)}), "
                                f"e.g. {next(iter(self.parts))}/README.md")
        return name, rest, None

    def _resolve(self, path):
        name, rest, error = self._split(path)
        if error:
            return None, error
        target, rel = self.parts[name]._resolve(rest)
        return (None, rel) if target is None else (target, f"{name}/{rel}")

    def _edit(self, method, path, *args):
        name, rest, error = self._split(path)
        if error:
            return error
        out = getattr(self.parts[name], method)(rest, *args)
        return out if out.startswith("[error]") else f"{name}/{out}"

    def write_file(self, path, content):
        return self._edit("write_file", path, content)

    def replace_in_file(self, path, old, new):
        return self._edit("replace_in_file", path, old, new)

    def delete_file(self, path):
        return self._edit("delete_file", path)

    def part_patches(self):
        return {name: w.patch() for name, w in self.parts.items()}

    def patch(self):
        """Every repository's changes as one diff, its paths starting with the repository's name (as the edits' are)."""
        out = []
        for name, patch in self.part_patches().items():
            out.append(re.sub(r"^(diff --git a/)(\S+) b/", rf"\g<1>{name}/\2 b/{name}/", re.sub(
                r"^(--- a/|\+\+\+ b/)", rf"\g<1>{name}/", patch, flags=re.M), flags=re.M))
        return "".join(out)

    def remove(self):
        for w in self.parts.values():
            w.remove()


def workspace(task):
    return MultiWorkspace(task) if "parts" in task else Workspace(task)


def score_task(task, ws):
    """(the task's patch, its score): score_features, or in a two-codebase task each part's on its own repository's
    patch, every feature's results in the task's order."""
    if "parts" not in task:
        patch = ws.patch()
        return patch, score_features(task, patch)
    patches, out = ws.part_patches(), {"correct": True, "features_passed": 0, "features": 0, "patch_lines": 0,
                                       "eval_error": None, "_test_output": {}}
    for i, p in enumerate(task["parts"]):
        r = score_features(p, patches[p["name"]])
        out["correct"] &= r["correct"]
        out["features_passed"] += r["features_passed"]
        out["features"] += r["features"]
        out["patch_lines"] += r["patch_lines"]
        out[f"feature{i + 1}_passed"] = r["feature1_passed"]
        out["_test_output"].update({f"{p['name']}:{k}": v for k, v in r["_test_output"].items()})
    return ws.patch(), out


def _put_patch(sb, filename, content):
    """A patch into the sandbox's /patches. CooperBench's _write_patch passes it base64-encoded as one command-line
    argument, which fails for patches over ~96 KB (Linux limits one argument to 128 KB: "Argument list too long"); on
    Apptainer the container's files are a directory here, so the patch is written straight into it."""
    root = getattr(getattr(sb, "_container", None), "root", None)
    if root is None:
        return _write_patch(sb, filename, content)
    (Path(root) / "patches").mkdir(exist_ok=True)
    (Path(root) / "patches" / filename).write_text(content)


def score_features(task, patch, timeout=COMMAND_TIMEOUT):
    """Each feature's hidden tests on the patch, in a fresh container (CooperBench's test_solo, for any number of
    features). The task counts as solved only if every feature's tests pass."""
    task_dir = DATASET / task["repo"] / f"task{task['task_id']}"
    patch = _filter_test_files(patch or "")
    _ensure_image(get_image_name(task["repo"], task["task_id"]))
    sb = get_backend("apptainer").create_sandbox(get_image_name(task["repo"], task["task_id"]), timeout)
    results = {}
    try:
        base = sb.exec("bash", "-c", "cd /workspace/repo && git rev-parse HEAD").stdout_read().strip()
        _put_patch(sb, "agent.patch", patch)
        for f in task["features"]:
            _put_patch(sb, f"tests{f}.patch", (task_dir / f"feature{f}" / "tests.patch").read_text())
            results[f] = _run_tests(sb, f"tests{f}.patch", "agent.patch", base)
    finally:
        sb.terminate()
    return {"correct": all(r["passed"] for r in results.values()),
            "features_passed": sum(r["passed"] for r in results.values()), "features": len(results),
            **{f"feature{i + 1}_passed": bool(results[f]["passed"]) for i, f in enumerate(task["features"])},
            "patch_lines": len(patch.splitlines()), "eval_error": None,
            "_test_output": {f"feature{f}": r["output"] for f, r in results.items()}}


def edit_tools(workspace, agent="agent", gate=None, task=None):
    """The edit tools, each passing through gate(agent, tool, path, apply) when given (the write-ahead log)."""
    where = ("Path starting with the repository's name (" + ", ".join(p["name"] for p in task["parts"]) + ")"
             if task and "parts" in task else "Path relative to /workspace/repo")
    def wrap(name, fn):
        def call(path, **kw):
            if gate is None:
                return fn(path, **kw)
            return gate(agent, name, path, lambda: fn(path, **kw), **kw)
        return call
    s = lambda n, d, p: _schema(n, d, p)  # noqa: E731
    return {
        "write_file": (wrap("write_file", lambda path, content: workspace.write_file(path, content)), s(
            "write_file", "Create a file, or replace its whole content.",
            {"path": {"type": "string", "description": where},
             "content": {"type": "string", "description": "The file's full new content"}})),
        "replace_in_file": (wrap("replace_in_file", lambda path, old, new: workspace.replace_in_file(path, old, new)), s(
            "replace_in_file", "Replace one exact occurrence of `old` in a file with `new`.",
            {"path": {"type": "string", "description": where},
             "old": {"type": "string", "description": "Exact text to replace; must occur exactly once"},
             "new": {"type": "string", "description": "The replacement text"}})),
        "delete_file": (wrap("delete_file", lambda path: workspace.delete_file(path)), s(
            "delete_file", "Delete a file.", {"path": {"type": "string", "description": where}})),
    }


class EditSession:
    """The single agent with read-only bash and the edit tools (agent.py --edit-tools): Session's interface. In a
    two-codebase task, both repositories side by side (MultiWorkspace)."""

    def __init__(self, task):
        self.task, self.reminded = task, False
        self.ws = workspace(task)
        self.system_prompt = edit_prompt(task)
        multi = "parts" in task
        self.tools = {"execute_bash": ((lambda command, repo=None: self.ws.bash(command, repo=repo)) if multi
                                       else (lambda command: self.ws.bash(command)), bash_schema(task)),
                      **edit_tools(self.ws, task=task)}

    task_prompt = Session.task_prompt

    def score(self):
        patch, r = score_task(self.task, self.ws)
        return {**r, "reminded": self.reminded, "_patch": patch}

    def close(self):
        self.ws.remove()


# ---- the single agent given the features one at a time (agent.py --sequential-features; user, 2026-12-11) ----------

SEQ_FIRST = ("You will implement {n} features in {where}, one at a time; this is feature 1 of {n}. When it is "
             "done, reply with a short summary of what you changed, without calling a tool, and you will get the next "
             "one.\n\n{text}")
SEQ_NEXT = ("Here is feature {k} of {n}. Your changes for the earlier features stay in {the}: keep them working. "
            "When this one is done, reply with a short summary of what you changed, without calling a tool{more}.\n\n{text}")


def run_sequential(agent, task, max_turns):
    """The single agent given the task's features one at a time, in one conversation, instead of all at once: the next
    feature arrives when the agent replies without a tool call, or once it has used its share of the calls (max_turns
    split evenly among the features; unused calls don't carry over). Its total budget is the single agent's. Returns
    the last part's result, whose counts (calls, tokens, call times) cover the whole conversation, with each feature's
    calls and how its part ended (feature_calls, feature_stops) and out_of_calls = the features that ran out."""
    n = len(task["features"])
    share = max(1, max_turns // n)
    multi = "parts" in task   # a task of several codebases (the separable sets): its repositories
    where, the = ("these repositories", "the repositories") if multi else ("this repository", "the repository")
    calls, stops, r = [], [], None
    for i in range(n):
        before = agent.stats["turns"]
        agent.max_turns = share
        text = feature_text(task, i)
        r = (agent.run(SEQ_FIRST.format(n=n, text=text, where=where)) if i == 0 else
             agent.send(SEQ_NEXT.format(k=i + 1, n=n, text=text, the=the, more=", and you will get the next one" if i < n - 1 else "")))
        calls.append(agent.stats["turns"] - before)
        stops.append(r["stop"])
    agent.max_turns = max_turns
    return {**r, "feature_calls": calls, "feature_stops": stops, "out_of_calls": stops.count("max_turns")}
