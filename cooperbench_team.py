"""CooperBench teams: one agent per feature in one shared repository, optionally with the write-ahead log (wal2.py).

    $COOPERBENCH_PYTHON agent.py --benchmark cooperbench --topology agent-driven --comm none [--wal-level L1|L2|L3|L4] \
        --repair-calls

A task is a feature set of a CooperBench task: a pair in the core, flash, lite and all subsets, a group of three in the
team3 subsets. The team has one agent per feature, and each agent is told only its own feature. The agents share one
copy of the repository, in one Apptainer container (cooperbench_bench.Workspace), so an edit any of them makes is at
once in the files all of them read, build and test.
- Each agent has its own read-only bash: commands run on a throwaway overlay with the agent's own home and /tmp, and
  anything a command writes in the repository is discarded.
- The only way to change the repository is the three edit tools: write_file, replace_in_file and delete_file.
- Edits run one at a time (the workspace's lock); bash commands run at the same time.
The agents have no way to contact each other, apart from the log.

With the log, every edit passes its gate (wal2.Log.commit) first. Claims are file-level: each claim names one file,
posted through wal_intend(plan, files). A claim covers every edit of its file, and it stays open while its agent works:
each edit restarts its expiry clock. It is released when its agent posts an intent without that file, when the agent
stops, or when the file goes claim_ttl seconds without an edit. The levels are wal2's:
- L1: nothing is checked;
- L2: an edit needs a claim;
- L3: L2, plus the agent must have read the entries about the same files (teammates' intents and edits) before posting
  or editing; other entries only when it calls wal_read;
- L4: L2, plus the agent must have read every entry before posting or editing;
- L5: L3, plus no edit or claim on a file a teammate holds an open claim on;
- L6: L4, plus the same conflict rule.

Options (user, 2026-12-09), each its own switch, to shorten how long claims block teammates:
- claim_ttl (agent.py --claim-ttl): seconds a claim stays open without an edit under it (default 600);
- release_tests (--release-before-tests): a wal_release tool, and test commands (is_test: pytest, python -m unittest,
  go test, npm test, ...) refused while the agent holds claims, so it releases what it edited before testing and
  claims it again with wal_intend to change it after;
- shared_imports (--shared-imports, function-level claims): a file's import statements are a target of their own,
  path::<imports> (regions.py), which teammates may hold at the same time: claimed in the intent like any function,
  never a conflict.
Options (user, 2026-12-11), each its own switch, to cut the log's token cost:
- claim_on_edit (--claim-on-edit): an edit to targets the agent's intent doesn't claim claims them (an intent keeping its
  plan and claims and adding them: wal2.Log._auto_intent) instead of being refused, unless a teammate holds one of
  them; wal_intend is optional;
- release_on_test (--release-on-test): running tests releases every claim the agent holds first (reason "tests"),
  instead of refusing the command (--release-before-tests) until it calls wal_release; no wal_release tool;
- short_log (--short-log): compact log entries (wal2.Log.lines): targets without "repo.edit", plans cut at 120
  characters, edits without the tool name and "-> done", an agent's releases in a row on one line.
- skip_releases (--catchup-skip-releases; user, 2026-12-14): at levels with catch-up on every entry (L4, L6, L7),
  unread releases don't refuse an intent or an edit (wal2.Log.skip_releases): a release changes nothing, and the
  conflict check reads the open claims themselves. The agent still sees them at its next wal_read or catch-up. (With
  --release-on-test, every test run's releases, the agent's own included, used to refuse its next edit.)

The work ends when every agent has stopped (replied without a tool call, or run out of turns), or at the time limit.
It is scored on the final repository: every feature's hidden tests (cooperbench_bench.score_features). The task counts
as solved only if all of them pass.

CooperBench's dataset license is unknown: task contents stay in the run's own files (traces, patches, the log), out of
git and off artifact pages.
"""
import getpass
import json
import os
import re
import shlex
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import cooperbench_bench as cb
import regions
import vclock
import wal2

TIME_LIMIT = 7200   # seconds for the whole team (a guard against hangs: agents normally stop well before)
CLAIM_TTL = 600     # seconds a file claim stays open without an edit to the file

TEAM_TEXT = """You are {me}, one of {n} agents working in this repository at the same time; your teammates are {others}. Each of you implements a different feature: yours is the one in the task. You all work on the same files: an edit any of you makes is at once in the repository that all of you read, build and test. When you are all done, every feature's tests run on the final repository, so a change that breaks a teammate's feature fails the task as much as one that breaks yours. Nobody has assigned files or a plan: decide for yourself how to get your feature done.

{channels}

When your feature is done, reply with a short summary of what you changed, without calling a tool. The work ends when all of you have stopped."""
# --wal-level L7: the same team, taking turns (one agent at a time, in a fixed order), so nothing runs concurrently
TEAM_TEXT_SEQ = """You are {me}, one of {n} agents working in this repository one after another, in this order: {order}. Each of you implements a different feature: yours is the one in the task. You all work on the same files: you start from the repository as the agents before you left it, and the agents after you start from yours. When you are all done, every feature's tests run on the final repository, so a change that breaks a teammate's feature fails the task as much as one that breaks yours. Nobody has assigned files or a plan: decide for yourself how to get your feature done.

{channels}

When your feature is done, reply with a short summary of what you changed, without calling a tool: the next agent starts then. The work ends when all of you have stopped."""
NO_CHANNELS = "You have no way to contact your teammates; you can only see their changes in the files."
NO_CHANNELS_WAL = ("Apart from the write-ahead log below, you have no way to contact your teammates; you can only see "
                   "their changes in the files.")
TIME_UP = "The team's time for this task is up. Stop: reply with a short summary, without calling a tool."

WAL_TEXT = """The team keeps a write-ahead log (WAL): an append-only record, shared by all of you, of what each agent intends to change and of every edit made with the edit tools. wal_read shows the entries you haven't seen (all=true shows every entry). wal_intend posts your intent: your plan, and the files you will edit (paths relative to /workspace/repo, new files included), e.g. {{"plan": "add a retry option to the HTTP client", "files": ["src/client.py", "src/config.py"]}}. Your intent claims those files (shown in the WAL as repo.edit <file>); a new intent replaces your previous one. A claim is released when you post an intent without that file, when you stop, or after {ttl} seconds without an edit to the file. Every edit any of you makes is added to the WAL automatically, with its result; reading files and running commands don't need the WAL.
Before editing: 1. read the WAL; 2. post your intent; 3. make the edits.
{rules}"""
CLAIM = "An edit is refused unless your current intent claims its file."
CATCH_UP = ("Posting an intent, and making an edit, are refused while the WAL has entries you haven't read; you are "
            "then shown them.")
CATCH_UP_REL = ("Posting an intent, and making an edit, are refused while the WAL has entries you haven't read about the "
                "same files (teammates' intents and edits); you are then shown them. Other new entries are shown only "
                "when you call wal_read.")
CATCH_UP_SKIP = ("Posting an intent, and making an edit, are refused while the WAL has entries you haven't read (other "
                 "than releases of claims); you are then shown them.")
CONFLICT = ("An intent or an edit is also refused if a teammate holds an open claim on the same file. wal_wait(files) "
            "waits until none of those files is claimed by a teammate (up to 10 minutes), so you can claim them then.")
SUBSCRIBED = ("The WAL shows you what concerns you. Posting an intent, and making an edit, are refused while the WAL has "
              "entries you haven't read about what you follow or about what you are claiming or changing; you are then "
              "shown them. You follow what you have claimed, edited or read (with cat, sed, head, tail or grep), and what "
              "you add with wal_subscribe(targets); wal_unsubscribe(targets) stops following. Other new entries are shown "
              "only when you call wal_read.")
RULES = {  # the ladder of wal2.LEVELS
    "L1": "Nothing checks that you do this: it is up to you.",
    "L2": CLAIM,
    "L3": CLAIM + " " + CATCH_UP_REL,
    "L4": CLAIM + " " + CATCH_UP,
    "L5": CLAIM + " " + CATCH_UP_REL + " " + CONFLICT,
    "L6": CLAIM + " " + CATCH_UP + " " + CONFLICT,
    "L6s": CLAIM + " " + SUBSCRIBED + " " + CONFLICT,   # publish-subscribe catch-up (pull at the gates)
}
# --lock-grain function: claims on single functions (regions.py) instead of whole files
WAL_TEXT_FN = """The team keeps a write-ahead log (WAL): an append-only record, shared by all of you, of what each agent intends to change and of every edit made with the edit tools. wal_read shows the entries you haven't seen (all=true shows every entry). wal_intend posts your intent: your plan, and what you will edit, as claims on single functions or on whole files (paths relative to /workspace/repo): "src/client.py::parse" is the function parse, "src/client.py::Client.send" the method send of the class Client, "src/client.py::Client" the class's own lines outside its methods, "src/client.py::<module>" the code outside any function or class (imports, constants, top-level statements), and "src/client.py" the whole file (needed to create, delete or rewrite a file). Name a function you are about to add as you will name it. E.g. {{"plan": "add a retry option to the HTTP client", "files": ["src/client.py::Client.send", "src/client.py::<module>", "src/config.py::load"]}}. wal_regions(path) lists a file's functions and classes with their lines, and the teammates' claims on them. Your intent claims those targets (shown in the WAL as repo.edit <target>); a new intent replaces your previous one. A claim is released when you post an intent without it, when you stop, or after {ttl} seconds without an edit under it. Every edit any of you makes is added to the WAL automatically, with its result; reading files and running commands don't need the WAL.
Before editing: 1. read the WAL; 2. post your intent; 3. make the edits.
{rules}"""
CLAIM_FN = ("An edit is refused unless your current intent claims every function it changes (or the whole file); the "
            "refusal names them. An edit's functions are the ones its `old` text spans; creating, rewriting (write_file) "
            "or deleting a file needs the whole file.")
CONFLICT_FN = ("An intent or an edit is also refused if a teammate holds an open claim on the same function or on its "
               "whole file. wal_wait(files) waits until none of those targets is claimed by a teammate (up to 10 "
               "minutes), so you can claim them then.")
HINT_FN = ("Wait for it with wal_wait (it returns as soon as it is free: when the teammate posts an intent without it or "
           "stops), or work on other functions first.")
HINT = ("Wait for it with wal_wait (it returns as soon as the file is free: when the teammate posts an intent without "
        "it or stops), or work on other files first.")
WAIT_MAX = 600      # seconds one wal_wait call may block
# --lock-grain function-only (user, 2026-12-07): function locks enforced, no whole-file claims
WAL_TEXT_FNX = """The team keeps a write-ahead log (WAL): an append-only record, shared by all of you, of what each agent intends to change and of every edit made with the edit tools. wal_read shows the entries you haven't seen (all=true shows every entry). wal_intend posts your intent: your plan, and what you will edit, as claims on single functions (paths relative to /workspace/repo): "src/client.py::parse" is the function parse, "src/client.py::Client.send" the method send of the class Client, "src/client.py::Client" the class's own lines outside its methods, and "src/client.py::<module>" the code outside any function or class (imports, constants, top-level statements). Claims are on functions only: a claim on a whole file is refused. Name a function you are about to add as you will name it, and a new file's functions the same way (with path::<module> for its code outside them). E.g. {{"plan": "add a retry option to the HTTP client", "files": ["src/client.py::Client.send", "src/client.py::<module>", "src/config.py::load"]}}. wal_regions(path) lists a file's functions and classes with their lines, and the teammates' claims on them. Your intent claims those targets (shown in the WAL as repo.edit <target>); a new intent replaces your previous one. A claim is released when you post an intent without it, when you stop, or after {ttl} seconds without an edit under it. Every edit any of you makes is added to the WAL automatically, with its result; reading files and running commands don't need the WAL.
Before editing: 1. read the WAL; 2. post your intent; 3. make the edits.
{rules}"""
CLAIM_FNX = ("An edit is refused unless your current intent claims every function it changes; the refusal names them. "
             "An edit changes the functions whose lines it removes, rewrites or adds (blank lines don't count): lines of "
             "`old` that you keep unchanged in `new`, e.g. the end of the function before a new one you insert, don't "
             "count. write_file changes the functions whose lines differ from the file's current content (all of a new "
             "file's), delete_file all of the file's.")
CONFLICT_FNX = ("An intent or an edit is also refused if a teammate holds an open claim on the same function. "
                "wal_wait(files) waits until none of those targets is claimed by a teammate (up to 10 minutes), so you "
                "can claim them then.")


# --release-before-tests (user, 2026-12-09)
RELEASE_TEXT = ("When you have made the edits a claim was for, release it with wal_release before you run tests: running "
                "tests (pytest, python -m unittest, go test, npm test, ...) is refused while you hold claims, so that "
                "teammates waiting for that code can go ahead. To change it again after testing, claim it again with "
                "wal_intend.")
# --claim-on-edit, --release-on-test (user, 2026-12-11)
BEFORE = "Before editing: 1. read the WAL; 2. post your intent; 3. make the edits."
BEFORE_AUTO = ("Before editing, read the WAL. You don't need to post an intent first: an edit claims what it changes for "
               "you (see below); wal_intend is there to announce a plan or claim ahead.")
AUTO_CLAIM = {  # the claim rule's first sentence, by lock grain -> with --claim-on-edit
    CLAIM: "An edit to a file your intent doesn't claim claims it for you first (posted to the WAL as an intent).",
    "An edit is refused unless your current intent claims every function it changes (or the whole file); the refusal names them.":
        "An edit claims for you every function it changes (or the whole file) that your intent doesn't claim yet "
        "(posted to the WAL as an intent).",
    "An edit is refused unless your current intent claims every function it changes; the refusal names them.":
        "An edit claims for you every function it changes that your intent doesn't claim yet (posted to the WAL as an "
        "intent).",
}
RELEASE_ON_TEST_TEXT = ("Running tests (pytest, python -m unittest, go test, npm test, ...) first releases every claim you "
                        "hold, so teammates waiting for that code can go ahead; {again}")
# --shared-imports (user, 2026-12-09)
IMPORTS_TEXT = ("Import statements are a target of their own, path::<imports> (path::<module> is then the rest of the code "
                "outside functions and classes). Claim it like a function to add or change imports; it is shared: "
                "teammates can hold it at the same time, so a claim on it never blocks anyone.")
_SEP = re.compile(r"&&|\|\||[;|&()\n`]|\$\(")
_WRAPPERS = {"timeout", "time", "env", "nice", "nohup", "stdbuf", "xvfb-run", "sudo"}
_RUNNERS = {"pytest", "py.test", "tox", "nox", "jest", "vitest", "mocha"}


def is_test(command):
    """Whether a bash command runs tests: a test runner (pytest, tox, jest, ...), python -m pytest/unittest, a test file
    run with python (test_x.py, x_test.py, tests/...), go test, cargo test, npm/yarn/pnpm test, make test/check; also
    behind env settings, timeout and the like, uv/poetry run, npx, and in any part of a command line (&&, ;, |)."""
    for part in _SEP.split(str(command)):
        try:
            w = shlex.split(part)
        except ValueError:
            w = part.split()
        while w and (re.match(r"^\w+=", w[0]) or w[0] in _WRAPPERS or w[0].startswith("-") or re.match(r"^\d+[smh]?$", w[0])):
            w = w[1:]
        if len(w) >= 2 and w[0] in ("uv", "poetry", "pdm", "hatch", "pipenv") and w[1] == "run":
            w = w[2:]
        if w and w[0] in ("npx", "bunx"):
            w = w[1:]
        if not w:
            continue
        prog, args = os.path.basename(w[0]), w[1:]
        if prog in _RUNNERS:
            return True
        if re.match(r"^python[\d.]*$", prog):
            if "-m" in args and args.index("-m") + 1 < len(args) and args[args.index("-m") + 1] in ("pytest", "unittest", "nose2"):
                return True
            first = next((a for a in args if not a.startswith("-")), "")
            if "-c" not in args and re.search(r"(^|/)(test_[^/]*|[^/]*_test|tests?/.*)\.py$", first):
                return True
        if prog in ("go", "cargo") and args[:1] == ["test"]:
            return True
        if prog in ("npm", "yarn", "pnpm", "bun") and "test" in args[:2]:
            return True
        if prog == "make" and any(a in ("test", "tests", "check") for a in args):
            return True
    return False


def multi_text(text, task):
    """A text for one repository, made to fit a two-codebase task (cooperbench_bench.MultiWorkspace): repositories in
    the plural, and paths starting with a repository's name."""
    if "parts" not in task:
        return text
    first = task["parts"][0]["name"]
    for a, b in (("working in this repository", "working in these repositories"),
                 ("in the repository that all of you", "in the repositories that all of you"),
                 ("on the final repository", "on the final repositories"),
                 ("you start from the repository as", "you start from the repositories as"),
                 ("(paths relative to /workspace/repo, new files included)",
                  "(paths starting with the repository's name, new files included)"),
                 ("(paths relative to /workspace/repo)", "(paths starting with the repository's name)"),
                 ("relative to /workspace/repo", "starting with the repository's name"),
                 ('"src/', f'"{first}/src/')):
        text = text.replace(a, b)
    return text


def _multi_schema(schema, task):
    return json.loads(multi_text(json.dumps(schema), task)) if "parts" in task else schema


def wal_text(level, claim_ttl=CLAIM_TTL, grain="file", release=False, imports=False, auto_claim=False,
             release_on_test=False, skip_releases=False):
    if level not in RULES:
        raise ValueError(f"CooperBench teams have WAL levels {', '.join(RULES)}, not {level}")
    rules = RULES[level]
    if grain == "function":
        rules = rules.replace(CLAIM, CLAIM_FN).replace(CONFLICT, CONFLICT_FN)
    if grain == "function-only":
        rules = rules.replace(CLAIM, CLAIM_FNX).replace(CONFLICT, CONFLICT_FNX)
    if skip_releases:
        rules = rules.replace(CATCH_UP, CATCH_UP_SKIP)
    if level != "L1":
        rules += " A refused edit returns a message that says why; nothing is changed."
    text = {"function": WAL_TEXT_FN, "function-only": WAL_TEXT_FNX}.get(grain, WAL_TEXT)
    if auto_claim:
        for a, b in AUTO_CLAIM.items():
            rules = rules.replace(a, b)
        text = text.replace(BEFORE, BEFORE_AUTO)
    again = ("an edit after that claims what it changes again." if auto_claim else
             "to change that code again after testing, claim it again with wal_intend.")
    return text.format(ttl=claim_ttl, rules=rules) + (f"\n{IMPORTS_TEXT}" if imports else "") + \
        (f"\n{RELEASE_TEXT}" if release else "") + \
        (f"\n{RELEASE_ON_TEST_TEXT.format(again=again)}" if release_on_test else "")


class FileAdapter:
    """The repository for the log: one write API, repo.edit, whose claims and changes name one file each."""
    keep_claims = True      # a file is edited many times under one claim
    conflict_hint = HINT

    def is_write(self, app, api):
        return (app, api) == ("repo", "edit")

    def has_ids(self, app, api):
        return True

    def path(self, app, api):
        return "file"       # every edit tool acts on the same kind of record, a file: any edit of it matches its claim

    def ids_in(self, app, api, target):
        return {target.strip()} if target.strip() else set()

    def unclaimed(self, action):
        return f"the file {action.ids[0]}"


class RegionAdapter(FileAdapter):
    """Function-level claims (--lock-grain function): a claim's target is a whole file (path) or one region of it
    (path::name, see regions.py). A region claim's id is the target; a whole file's ids are all its regions (as they
    are now, and any a teammate has claimed), so it conflicts with a claim on any of them. Coverage of an edit's
    regions, and a region claimed against a teammate's whole-file claim, are checked by the team (Team.gate, intend)."""
    conflict_hint = HINT_FN

    def __init__(self, team):
        self.team = team

    def ids_in(self, app, api, target):
        t = target.strip()
        return set() if not t else {t} if "::" in t else self.team.file_ids(t)

    def unclaimed(self, action):
        return ", ".join(sorted(action.ids))

    def shared(self, i):
        """--shared-imports: a file's imports may be claimed by several agents at once."""
        return self.team.imports and i.endswith("::" + regions.IMPORTS)


class EditFailed(Exception):
    """An edit the workspace rejected (e.g. `old` not found); its message is what the agent is told."""


def _schema(name, description, params, required):
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": params, "required": required}}}


class Team:
    def __init__(self, task, make_agent, run_dir, level=None, claim_ttl=CLAIM_TTL, max_turns=100, sequential=False,
                 reverse=False, latency=None, grain="file", release_tests=False, shared_imports=False,
                 claim_on_edit=False, release_on_test=False, short_log=False, skip_releases=False):
        self.t0 = wal2.now()
        self.skip_releases = skip_releases
        self.release_tests, self.imports = release_tests, shared_imports
        self.claim_on_edit, self.release_on_test, self.short_log = claim_on_edit, release_on_test, short_log
        # simulated clock: a wal_wait blocked on a teammate's claim wakes when the claim expires, not only at a
        # teammate's next action; only with a claim lifetime other than the default (2026-12-09), so runs with the
        # default keep their earlier behaviour (agents act every few seconds, so it seldom differed with 600 s)
        self.exact_expiry = claim_ttl != CLAIM_TTL
        self.grain = grain   # "file"; "function": claims on single functions (regions.py) or whole files;
        # "function-only": claims on single functions only, an edit's functions from the lines it changes
        if grain not in ("file", "function", "function-only"):
            raise ValueError(f"lock grain {grain!r}: file, function or function-only")
        self.fn, self.strict = grain in ("function", "function-only"), grain == "function-only"
        self.task, self.features = task, list(task["features"])
        self.ids = [f"agent_{i}" for i in range(1, len(self.features) + 1)]
        # sequential (L7): the agents take turns in this order, each starting once the one before has stopped
        self.sequential = sequential
        self.order = list(reversed(self.ids)) if reverse else list(self.ids)
        self.any_expired = False
        # latency (vclock.Latency): the simulated clock (agent.py --sim-clock): every agent as if on a model server of
        # its own; events, log entries, claim expiry and waits in virtual time
        self.clock = vclock.VirtualClock(self.ids, latency) if latency else None
        if self.clock and sequential:
            raise ValueError("the simulated clock is for concurrent teams (L7's agents take turns anyway)")
        self.feature_of = dict(zip(self.ids, self.features))
        self.events, self._ev_lock = [], threading.Lock()
        self.expired = False
        self.ws = cb.workspace(task)       # a MultiWorkspace for a two-codebase task (the separable pairs)
        self.multi = "parts" in task
        self.lock = self.ws.lock            # edits, and the log's checks, run under the workspace's lock
        try:
            self._setup(make_agent, run_dir, level, claim_ttl, max_turns)
        except BaseException:
            self.ws.remove()
            raise

    def _setup(self, make_agent, run_dir, level, claim_ttl, max_turns):
        task = self.task
        self.max_turns = max_turns
        work = Path(os.environ.get("WORK", f"/scratch/{getpass.getuser()}"))
        self.wal_path = work / "wal" / run_dir.name / f"{task['id']}.jsonl"
        self.wal_copy = run_dir / "wal" / f"{task['id']}.jsonl"
        if self.wal_path.exists():
            self.wal_path.unlink()
        if self.fn and (not level or level == "L1"):
            raise ValueError("function-level claims need a WAL level that checks claims (L2-L6)")
        if self.release_tests and (not level or level == "L1"):
            raise ValueError("releasing before tests needs a WAL level that checks claims (L2-L6)")
        if self.imports and not self.fn:
            raise ValueError("shared imports go with function-level claims")
        if (self.claim_on_edit or self.release_on_test) and (not level or level == "L1"):
            raise ValueError("claiming on edit and releasing on tests need a WAL level that checks claims (L2-L6)")
        if self.release_on_test and self.release_tests:
            raise ValueError("--release-on-test releases claims itself: it replaces --release-before-tests")
        if self.short_log and not level:
            raise ValueError("--short-log needs a WAL level")
        if self.skip_releases and level not in ("L4", "L6"):  # L7 runs as L6
            raise ValueError("--catchup-skip-releases is for the levels with catch-up on every entry (L4, L6, L7)")
        adapter = RegionAdapter(self) if self.fn else FileAdapter()
        self.log = (wal2.Log(level, adapter, self.wal_path, self.lock, self.event, t0=self.t0, claim_ttl=claim_ttl)
                    if level else None)
        # L6s: what each agent follows, target (path, or path::name with function-level claims) -> how it came to
        self.subs = {me: {} for me in self.ids}
        if self.log and "subscribed_catchup" in self.log.rules:
            self.log.subscriptions = self._followed
        if self.log and self.release_tests:  # a claim is also freed when its holder releases it
            adapter.conflict_hint = adapter.conflict_hint.replace("posts an intent without it or stops",
                                                                  "posts an intent without it, releases it or stops")
        if self.log and self.release_on_test:  # or runs tests
            adapter.conflict_hint = adapter.conflict_hint.replace("posts an intent without it or stops",
                                                                  "posts an intent without it, runs tests or stops")
        if self.log:
            self.log.short, self.log.auto_claim = self.short_log, self.claim_on_edit
            self.log.skip_releases = self.skip_releases
        channels = NO_CHANNELS if not level else NO_CHANNELS_WAL + "\n\n" + wal_text(
            level, claim_ttl, self.grain, release=self.release_tests, imports=self.imports,
            auto_claim=self.claim_on_edit, release_on_test=self.release_on_test, skip_releases=self.skip_releases)
        self.agents = {}
        for me in self.ids:
            tools = {"execute_bash": (lambda command, repo=None, me=me: self.bash(me, command, repo),
                                      cb.bash_schema(task)),
                     **cb.edit_tools(self.ws, me, gate=self.gate, task=task)}
            if self.log:
                tools.update({k: (fn, _multi_schema(sc, task)) for k, (fn, sc) in self._wal_tools(me).items()})
            team_text = (TEAM_TEXT_SEQ.format(me=me, n=len(self.ids), order=", then ".join(self.order), channels=channels)
                         if self.sequential else
                         TEAM_TEXT.format(me=me, n=len(self.ids), others=", ".join(a for a in self.ids if a != me),
                                          channels=channels))
            prompt = cb.edit_prompt(task) + "\n\n" + multi_text(team_text, task)
            # server: with one model server per agent (agent.py --base-urls), agent_i uses the i-th
            if self.clock:  # every tool call is an action, taken in virtual-time order
                tools = {k: (self._in_turn(me, fn), schema) for k, (fn, schema) in tools.items()}
            self.agents[me] = make_agent(name=me, tools=tools, system_prompt=prompt, team_size=len(self.ids),
                                         server=self.ids.index(me))
            self.agents[me].max_turns = max_turns
            self.agents[me].clock = self.clock

    def _in_turn(self, me, fn):
        def action(*args, **kwargs):
            if self.clock.acquire(me) > TIME_LIMIT:
                self.expired = True
            try:
                return fn(*args, **kwargs)
            finally:
                self.clock.release(me)
        return action

    def event(self, agent, kind, **data):
        with self._ev_lock:
            self.events.append({"seq": len(self.events), "t": round(wal2.now() - self.t0, 2), "agent": agent,
                                "kind": kind, **data})

    # ---- the tools ------------------------------------------------------------------------------------------------
    def bash(self, me, command, repo=None):
        if self.expired:
            return TIME_UP
        note = ""
        if self.release_on_test and self.log and is_test(command):
            with self.lock:
                self.log._expire()
                held = list(self.log.claims.get(me, []))
                if held:
                    self.log.release(me, held, reason="tests")
            if held:
                self.event(me, "wal_autorelease", call=str(command)[:200], n=len(held))
                note = (f"[WAL] Released your claims ({', '.join(c.target for c in held)}) before running tests"
                        + ("; an edit claims what it changes again.\n" if self.claim_on_edit else
                           "; claim them again with wal_intend to change that code.\n"))
        if self.release_tests and self.log and is_test(command):
            with self.lock:
                self.log._expire()
                held = [c.target for c in self.log.claims.get(me, [])]
            if held:
                self.event(me, "wal_refused", rule="release_before_test", call=str(command)[:200], held=len(held))
                return (f"[WAL] Refused: you hold claims ({', '.join(held)}). Release them with wal_release before "
                        "running tests, so teammates waiting for that code can go ahead; claim again with wal_intend if "
                        "you need to change it after. Nothing was run.")
        out = note + self.ws.bash(command, agent=me, **({"repo": repo} if self.multi else {}))
        self.event(me, "bash", command=str(command)[:300], discarded="[note] bash can't change" in out,
                   **({"repo": repo} if self.multi else {}))
        if self.log and "subscribed_catchup" in self.log.rules:
            with self.lock:
                self._follow(me, self._reads(command, repo), "read")
        return out

    # ---- function-level claims -------------------------------------------------------------------------------------
    def _read(self, target):
        try:
            return target.read_text(errors="replace") if target.is_file() else None
        except OSError:
            return None

    def file_ids(self, rel):
        """A whole-file claim's ids: every region of the file now, and every region of it a teammate has claimed."""
        target, rel = self.ws._resolve(rel)
        text = self._read(target) if target is not None else None
        names = set(regions.names(rel, text, self.imports)) if text is not None else {regions.MODULE}
        for claims in (self.log.claims.values() if self.log else []):
            names.update(c.target.split("::", 1)[1] for c in claims if c.target.startswith(rel + "::"))
        return {f"{rel}::{n}" for n in names}

    # ---- publish-subscribe catch-up (L6s) ---------------------------------------------------------------------------
    def _follow(self, me, targets, how):
        if self.log and "subscribed_catchup" in self.log.rules:
            for t in targets:
                self.subs[me].setdefault(t, how)

    def _followed(self, me):
        """The log's hook: what the agent follows, as targets [(app, api, path, ids)]."""
        out = []
        for t in list(self.subs[me]):
            ids = (t,) if not self.fn or "::" in t else tuple(self.file_ids(t))
            out.append(("repo", "edit", "file", ids))
        return out

    _RANGE = re.compile(r"\bsed\s+-n\s+['\"]?(\d+)\s*,\s*(\d+)\s*p")
    _HEAD = re.compile(r"\bhead\s+(?:-n\s*)?-?(\d+)\b")

    def _reads(self, command, repo=None):
        """Files a bash command reads (heuristic: arguments that are files of the repository), as follow targets: the
        whole file, or with function-level claims the functions a sed -n 'a,bp' or head -n N range covers."""
        try:
            words = shlex.split(str(command), comments=False)
        except ValueError:
            words = str(command).split()
        out = []
        for w in words:
            w = w.strip(";|&()<>'\"")
            if not w or w.startswith("-"):
                continue
            target, rel = self.ws._resolve(f"{repo}/{w}" if self.multi and repo else w)
            if target is None or not target.is_file():
                continue
            if self.fn:
                text = self._read(target)
                m, h = self._RANGE.search(command), self._HEAD.search(command)
                span = (int(m.group(1)), int(m.group(2))) if m else (1, int(h.group(1))) if h else None
                if text is not None and span:
                    out += [f"{rel}::{n}" for n in regions.touched(rel, text, *span, imports=self.imports)]
                    continue
            out.append(rel)
        return out

    def _follow_tools(self, me):
        def listing():
            return ("You follow: " + ", ".join(sorted(self.subs[me]))) if self.subs[me] else "You follow nothing yet."

        def change(targets, add):
            targets = [targets] if isinstance(targets, str) else targets or []
            for item in targets:
                t, error = self._claim_target(item)
                if error:
                    return error
                if add:
                    self.subs[me][t] = "subscribed"
                else:
                    self.subs[me].pop(t, None)
            return listing()
        spec = {"targets": {"type": "array", "items": {"type": "string"},
                            "description": "Files, or with function-level claims path::name targets, relative to /workspace/repo"}}
        return {
            "wal_subscribe": (lambda targets=None: change(targets, True), _schema(
                "wal_subscribe", "Follow these files (or functions): the WAL then makes you read its entries about them "
                "before you post or edit. Returns what you follow.", spec, ["targets"])),
            "wal_unsubscribe": (lambda targets=None: change(targets, False), _schema(
                "wal_unsubscribe", "Stop following these files (or functions). Returns what you follow.", spec, ["targets"])),
        }

    def _refresh_whole(self, targets):
        """Function-level claims: a whole-file claim holds every region of its file, including regions named after it
        was made (a function a teammate is about to add): add them to its ids, so the log's conflict check sees them."""
        if not self.fn or not self.log:
            return
        with self.lock:
            for t in targets:
                if "::" not in t:
                    continue
                rel = t.split("::", 1)[0]
                for claims in self.log.claims.values():
                    for c in claims:
                        if c.target == rel:
                            c.ids.add(t)

    def regions_text(self, me, path):
        """wal_regions: a file's regions as claim targets, with their lines and any teammate's claim on them."""
        t, error = self._claim_target(path)
        if error:
            return error
        rel = t.split("::", 1)[0]
        target, _ = self.ws._resolve(rel)
        text = self._read(target)
        if text is None:
            return (f"{rel} doesn't exist yet: claim the functions it will define ({rel}::name) and {rel}::{regions.MODULE} "
                    "to create it." if self.strict else f"{rel} doesn't exist yet: claim the whole file {rel} to create it.")
        held = {}
        for agent, claims in self.log.claims.items():
            if agent != me:
                for c in claims:
                    for i in (c.ids if c.target == rel else {c.target}):
                        held.setdefault(i, f"claimed by {agent}" + (" (whole file)" if c.target == rel else ""))
        if self.imports:
            spans = regions.import_spans(rel, text)
            where = ", ".join(f"{x}-{y}" if y > x else f"{x}" for x, y in spans[:8]) + (", ..." if len(spans) > 8 else "")
            rows = [(f"{rel}::{regions.IMPORTS}", "import statements" + (f", lines {where}" if spans else "")
                     + "; shared: teammates can claim it too"),
                    (f"{rel}::{regions.MODULE}", "code outside functions and classes, other than imports")]
            held.pop(f"{rel}::{regions.IMPORTS}", None)
        else:
            rows = [(f"{rel}::{regions.MODULE}", "imports and code outside functions and classes")]
        rows += [(f"{rel}::{n}", f"lines {a}-{b}") for n, a, b in sorted(regions.regions(rel, text), key=lambda r: r[1])]
        return "\n".join(f"{name}  ({where})" + (f"  [{held[name]}]" if name in held else "") for name, where in rows)

    def _claim_target(self, item, claim=False):
        """A claim target from what the agent wrote: path or path::name. (None, error) if the path is bad, or, for a
        claim with function-only locks, a whole file."""
        item = str(item).strip()
        path, _, name = item.partition("::") if self.fn else (item, "", "")
        target, rel = self.ws._resolve(path)
        if target is None:
            return None, rel
        if claim and self.strict and not name.strip():
            return None, (f"[error] {rel}: claims are on single functions, not whole files: name each function you "
                          f"will change as {rel}::name ({rel}::{regions.MODULE} for the code outside functions and "
                          f"classes). wal_regions(\"{rel}\") lists the file's functions. Nothing was posted.")
        return (f"{rel}::{name.strip()}" if name.strip() else rel), None

    def _edit_regions(self, me, tool, rel, target, args):
        """(the regions an edit changes, as claim ids; those of them the agent's intent doesn't claim)."""
        mine = [c.target for c in self.log.claims.get(me, [])]
        whole = rel in mine
        text = self._read(target)
        if tool == "replace_in_file" and text is not None:
            span = regions.lines_of(text, str(args.get("old", "")))
            if span is None:   # it will fail (old isn't there exactly once): let it, under the agent's own claims
                names = {t.split("::", 1)[1] for t in mine if t.startswith(rel + "::")} or set(
                    regions.names(rel, text, self.imports))
            else:
                names = regions.touched(rel, text, *span, imports=self.imports)
            ids = {f"{rel}::{n}" for n in names}
            return ids, [] if whole else sorted(i for i in ids if i not in mine)
        ids = self.file_ids(rel)  # write_file, delete_file, a new file: the whole file
        return ids, [] if whole else [rel]

    def _edit_regions_strict(self, me, tool, rel, target, args):
        """function-only: (the regions an edit changes, from the lines it changes (regions.changed); those of them the
        agent's intent doesn't claim). An edit that will fail anyway (its `old` text isn't there exactly once, or the
        file doesn't exist) counts as changing what the agent claims in the file, so it fails as an edit, not a refusal."""
        mine = {c.target for c in self.log.claims.get(me, [])}
        own = {t for t in mine if t.startswith(rel + "::")}
        before = self._read(target)
        if tool == "replace_in_file":
            old, new = str(args.get("old", "")), str(args.get("new", ""))
            if before is None or regions.lines_of(before, old) is None:
                ids = own or {f"{rel}::{n}" for n in regions.names(rel, before or "", self.imports)}
                return ids, sorted(ids - mine)
            after = before.replace(old, new, 1)
        elif tool == "write_file":
            after = str(args.get("content", ""))
        else:  # delete_file
            if before is None:
                ids = own or {f"{rel}::{regions.MODULE}"}
                return ids, sorted(ids - mine)
            after = None
        ids = {f"{rel}::{n}" for n in regions.changed(rel, before, after, self.imports)} or {f"{rel}::{regions.MODULE}"}
        return ids, sorted(ids - mine)

    def gate(self, me, tool, path, apply, **args):
        """An edit: through the log's gate when there is one. Returns what the agent is told."""
        if self.expired:
            return TIME_UP
        target, rel = self.ws._resolve(path)
        if target is None:
            return rel
        ids, changed, auto = (rel,), None, None
        if self.log and not self.fn and self.claim_on_edit and "intent" in self.log.rules:
            with self.lock:
                self.log._expire()
                if rel not in {c.target for c in self.log.claims.get(me, [])}:
                    auto = [rel]
        if self.fn and self.log:
            with self.lock:
                ids, uncovered = (self._edit_regions_strict if self.strict else self._edit_regions)(me, tool, rel, target,
                                                                                                    args)
                changed = sorted(ids)
                if uncovered and "intent" in self.log.rules and self.claim_on_edit:
                    auto = list(uncovered)
                    self._refresh_whole(auto)
                elif uncovered and "intent" in self.log.rules:
                    what = ", ".join(uncovered)
                    self.event(me, "wal_refused", rule="intent", at="write", call=f"{tool} {rel}", reason=what)
                    return (f"[WAL] Refused: {tool} {rel} changes {what}, which your current intent doesn't claim. "
                            f"Post an intent claiming {'them' if len(uncovered) > 1 else 'it'}"
                            f"{'' if self.strict else f' (or the whole file {rel})'}; "
                            f"wal_regions(\"{rel}\") lists the file's functions. Nothing was changed.")
                self._refresh_whole(changed)
            ids = tuple(changed)
        action = wal2.Action("repo", tool, "file", ids, (), f"{tool} {rel}")

        def execute():
            out = apply()
            ok = not out.startswith("[error]")
            self.event(me, "edit", tool=tool, file=rel, ok=ok, out=out[:300], **({"regions": changed} if changed else {}))
            if not ok:
                raise EditFailed(out)
            self._follow(me, changed or [rel], "edited")
            action.call = f"{tool} {out}"  # the change's entry: e.g. "replace_in_file src/x.py: replaced lines 3-5 ..."
            return out
        with self.lock:
            try:
                out = self.log.commit(me, action, execute, auto=auto) if self.log else execute()
                if auto:
                    self._follow(me, auto, "claimed")
                return out
            except (wal2.Refused, EditFailed) as ex:
                return str(ex)

    def _wal_tools(self, me):
        def intend(plan="", files=None):
            if isinstance(files, str):
                try:
                    files = json.loads(files)
                except json.JSONDecodeError:
                    files = [f for f in re.split(r"[,\s]+", files) if f]
            files = [files] if isinstance(files, str) else files if files is not None else []
            if not isinstance(files, list):
                return "[error] files must be a list of paths relative to /workspace/repo"
            claims, seen = [], set()
            for f in files:
                t, error = self._claim_target(f, claim=True)
                if error:
                    return error
                if t not in seen:
                    seen.add(t)
                    claims.append({"app": "repo", "api": "edit", "target": t})
            self._refresh_whole(c["target"] for c in claims)
            out = self.log.intend(me, plan, claims)
            if out.startswith("Posted"):
                self._follow(me, [c["target"] for c in claims], "claimed")
            return out

        def wait(files=None, timeout=300):
            if self.expired:
                return TIME_UP
            if isinstance(files, str):
                try:
                    files = json.loads(files)
                except json.JSONDecodeError:
                    files = [f for f in re.split(r"[,\s]+", files) if f]
            files = [files] if isinstance(files, str) else files or []
            claims = []
            for f in files:
                t, error = self._claim_target(f)
                if error:
                    return error
                claims.append({"app": "repo", "api": "edit", "target": t})
            self._refresh_whole(c["target"] for c in claims)
            if not claims:
                return "[error] files must name at least one file, relative to /workspace/repo"
            try:
                timeout = max(1.0, min(float(timeout), WAIT_MAX))
            except (TypeError, ValueError):
                timeout = 300.0
            if self.clock:
                return self._sim_wait(me, claims, timeout)
            return self.log.wait(me, claims, timeout, stop=lambda: self.expired)
        tools = {
            "wal_read": (lambda all=False: self.log.read(me, all), _schema(
                "wal_read", "Read the team's write-ahead log: the entries you haven't seen yet (all=true: every entry).",
                {"all": {"type": "boolean", "description": "Show every entry, not only the ones you haven't seen"}}, [])),
            "wal_intend": (intend, _schema(
                "wal_intend", "Post your intent to the write-ahead log: your plan, and the files you will edit (it "
                "claims them). It replaces your previous intent.",
                {"plan": {"type": "string", "description": "What you will do and why"},
                 "files": {"type": "array", "items": {"type": "string"},
                           "description": ("Every function you will change or add, as path::name (path::<module> for "
                                           "code outside functions), paths relative to /workspace/repo") if self.strict
                           else "Every file you will edit or create, relative to /workspace/repo"}},
                ["plan", "files"])),
        }
        if "subscribed_catchup" in self.log.rules:
            tools.update(self._follow_tools(me))
        if self.fn:
            tools["wal_regions"] = (lambda path: self.regions_text(me, path), _schema(
                "wal_regions", "List a file's functions, methods and classes as claim targets (path::name), with their "
                "lines and any teammate's claim on them.",
                {"path": {"type": "string", "description": "The file, relative to /workspace/repo"}}, ["path"]))
        if "no_conflict" in self.log.rules:  # only where a teammate's claim can block you (L5, L6)
            tools["wal_wait"] = (wait, _schema(
                "wal_wait", "Wait until none of these files is claimed by a teammate (returns as soon as they are free, "
                "or after timeout seconds), so you can claim them with wal_intend.",
                {"files": {"type": "array", "items": {"type": "string"},
                           "description": "The files you are waiting for, relative to /workspace/repo"},
                 "timeout": {"type": "number", "description": f"Seconds to wait at most (default 300, max {WAIT_MAX})"}},
                ["files"]))
        if self.release_tests:
            def release(files=None):
                if isinstance(files, str):
                    try:
                        files = json.loads(files)
                    except json.JSONDecodeError:
                        files = [f for f in re.split(r"[,\s]+", files) if f]
                files = [files] if isinstance(files, str) else files or []
                wanted = []
                for f in files:
                    t, error = self._claim_target(f)
                    if error:
                        return error
                    wanted.append(t)
                with self.lock:
                    self.log._expire()
                    mine = list(self.log.claims.get(me, []))
                    # a file names its own claim, or (function-level claims) every claim on a function in it
                    pick = [c for c in mine if not wanted or c.target in wanted or c.target.split("::", 1)[0] in wanted]
                    self.log.release(me, pick)
                    left = [c.target for c in self.log.claims.get(me, [])]
                self.event(me, "wal_release", n=len(pick), left=len(left))
                return ((f"Released {', '.join(c.target for c in pick)}." if pick else "You held no such claim.")
                        + (f" You still hold {', '.join(left)}." if left else " You hold no claims now."))
            tools["wal_release"] = (release, _schema(
                "wal_release", "Release your claims on these files or functions (every claim you hold if none are "
                "given), so teammates can claim them. Running tests is refused while you hold claims.",
                {"files": {"type": "array", "items": {"type": "string"},
                           "description": ("Files or functions (path::name) to release, paths relative to "
                                           "/workspace/repo; a file releases every claim you hold in it")}}, []))
        return tools

    def _sim_wait(self, me, claims, timeout):
        """wal_wait with the simulated clock: blocks in virtual time until a teammate's action frees the files, or
        timeout virtual seconds pass (the replies as Log.wait's)."""
        parsed, error = self.log._parse_claims(claims)
        if error:
            return error

        def held():
            with self.lock:
                self.log._expire()
                return [(c, hit[1]) for c in parsed if (hit := self.log._claim_conflict(me, c))]
        waited = 0.0
        if held() and not self.exact_expiry:
            waited, _ = self.clock.block(me, timeout, pred=lambda: not held())
        while held() and self.exact_expiry and waited < timeout:  # also wake when a teammate's claim expires
            soon = self._next_expiry(me)
            chunk = timeout - waited if soon is None else min(timeout - waited, soon + 0.01)
            w, _ = self.clock.block(me, max(chunk, 0.01), pred=lambda: not held())
            waited += w
        still = held()
        self.event(me, "wal_wait", waited=round(waited, 1), free=not still)
        if not still:
            return (f"Free now (after {waited:.0f}s): no teammate holds a claim on "
                    f"{', '.join(c['target'] for c in parsed)}. Post your intent with wal_intend to claim it.")
        return (f"Still held after {waited:.0f}s: " + "; ".join(f"{c['target']} by {why}" for c, why in still)
                + ". You can wait again, or work on something else meanwhile.")

    def _next_expiry(self, me):
        """Virtual seconds until the first of the teammates' claims expires (None if they hold none)."""
        with self.lock:
            t = wal2.now()
            left = [c.t + self.log.claim_ttl - t for a, cs in self.log.claims.items() if a != me for c in cs]
        return min(left) if left else None

    # ---- the team -------------------------------------------------------------------------------------------------
    def prompt(self, me):
        return cb.feature_text(self.task, self.ids.index(me))

    def _agent(self, me, results):
        agent = self.agents[me]
        if self.clock:
            self.clock.bind(me)
        self.event(me, "active", feature=self.feature_of[me])
        try:
            results[me] = r = agent.run(self.prompt(me))
            if self.clock:  # stopping is an action too: it frees the agent's claims, at its virtual time
                self.clock.acquire(me)
            # once: an agent stopping with edits the log refused and it never made is reminded of them
            pending = self.log.unmade(me) if self.log else []
            left = self.max_turns - agent.stats["turns"]
            if pending and r.get("stop") == "final" and not self.expired and left > 0:
                self.event(me, "unmade_reminder", n=len(pending), at="stop", calls=[u["call"] for u in pending])
                agent.max_turns = left
                if self.clock:
                    self.clock.release(me)
                results[me] = agent.send(wal2.unmade_reminder(pending))
                if self.clock:
                    self.clock.acquire(me)
        except Exception as ex:
            results[me] = {"final": "", "stop": f"error: {type(ex).__name__}: {ex}"}
            if self.clock and self.clock.st[me]["status"] != "tool":
                self.clock.acquire(me)
        finally:
            r = results.get(me, {})
            self.event(me, "idle", reply=str(r.get("final", ""))[:800], stop=r.get("stop"))
            if self.log:
                self.log.release_agent(me, "stopped")
            if self.clock:
                self.clock.release(me)  # teammates waiting for this agent's files wake now
                self.clock.done(me)

    def run(self):
        results = {}
        if self.sequential:
            return self._run_in_turn(results)
        threads = [threading.Thread(target=self._agent, args=(me, results), daemon=True) for me in self.ids]
        real_start, saved = time.time(), wal2._CLOCK
        if self.clock:  # the log's times (entries, claim expiry) are virtual too
            wal2._CLOCK = (lambda: self.t0 + self.clock.vnow(),)
        try:
            for th in threads:
                th.start()
            while any(th.is_alive() for th in threads):
                for th in threads:
                    th.join(timeout=5)
                if wal2.now() - self.t0 > TIME_LIMIT:  # virtual time with the simulated clock
                    self.expired = True
                if wal2.now() - self.t0 > TIME_LIMIT + 900:  # an agent stuck in a model call: score without it
                    break
                if self.clock and time.time() - real_start > 3 * TIME_LIMIT:  # the same guard in real time
                    break
            self.real_seconds = round(time.time() - real_start, 1)
            return self.result(results)
        finally:
            wal2._CLOCK = saved
            self.ws.remove()

    def _run_in_turn(self, results):
        """L7: one agent at a time, in self.order; each gets the team's time limit for its own turn. An agent stuck in
        a model call past the limit ends the task (the next one would no longer be alone)."""
        try:
            for me in self.order:
                start = wal2.now()
                self.expired = False
                th = threading.Thread(target=self._agent, args=(me, results), daemon=True)
                th.start()
                while th.is_alive():
                    th.join(timeout=5)
                    if wal2.now() - start > TIME_LIMIT:
                        self.expired = self.any_expired = True
                    if wal2.now() - start > TIME_LIMIT + 900:
                        break
                if th.is_alive():
                    break
            self.expired = self.any_expired
            return self.result(results)
        finally:
            self.ws.remove()

    def _edit_metrics(self):
        """Edits by agent and file, in time order. crossed: an edit to a file whose last edit was a teammate's (the
        team's edits of that file interleave); overwrites: a write_file (the whole file) over a teammate's edit."""
        edits = [e for e in self.events if e["kind"] == "edit"]
        ok = [e for e in edits if e["ok"]]
        last, crossed, overwrites = {}, 0, 0
        by_file = defaultdict(set)
        for e in ok:
            prev = last.get(e["file"])
            if prev is not None and prev != e["agent"]:
                crossed += 1
                overwrites += e["tool"] == "write_file"
            last[e["file"]] = e["agent"]
            by_file[e["file"]].add(e["agent"])
        return {"edits": len(ok), "failed_edits": len(edits) - len(ok), "writers": len({e["agent"] for e in ok}),
                "files_edited": len(by_file), "shared_files": sum(len(a) > 1 for a in by_file.values()),
                "crossed_edits": crossed, "overwrites": overwrites, "conflicts": crossed,
                "bash_commands": sum(e["kind"] == "bash" for e in self.events),
                "bash_writes_discarded": sum(e["kind"] == "bash" and e["discarded"] for e in self.events),
                **({"wal_release_calls": sum(e["kind"] == "wal_release" for e in self.events),
                    "wal_refused_release_before_test": sum(e["kind"] == "wal_refused" and e["rule"] == "release_before_test"
                                                           for e in self.events)} if self.release_tests else {}),
                **({"wal_autoreleases": sum(e["kind"] == "wal_autorelease" for e in self.events),
                    "wal_autoreleased_claims": sum(e["n"] for e in self.events if e["kind"] == "wal_autorelease")}
                   if self.release_on_test else {})}

    def result(self, results):
        patch = ""
        try:
            patch, verdict = cb.score_task(self.task, self.ws)
        except Exception as ex:
            try:
                patch = patch or self.ws.patch()
            except Exception:
                pass
            verdict = {"correct": False, "features_passed": 0, "features": len(self.features),
                       "patch_lines": len(patch.splitlines()), "eval_error": f"{type(ex).__name__}: {ex}",
                       "_test_output": {}}
        verdict["_patch"] = patch
        stats = Counter()
        for a in self.agents.values():
            stats.update({k: a.stats[k] for k in ("turns", "tool_calls", "tool_errors", "prompt_tokens",
                                                   "completion_tokens")})
            stats.update({k: a.stats.get(k, 0) for k in ("dollars", "cache_read_tokens", "cache_write_tokens",
                                                          "fallbacks", "refusals") if k in a.stats})
        comm = self._edit_metrics()
        comm.update(wal2.team_concurrency(self.events, bool(self.log), lambda e: e["kind"] == "edit" and e["ok"]))
        comm["agent_stops"] = {a: (results.get(a) or {}).get("stop") for a in self.ids}
        comm["unmade_reminded"] = sum(e["kind"] == "unmade_reminder" for e in self.events)
        comm["sequential"], comm["order"] = self.sequential, self.order
        if self.log and "subscribed_catchup" in self.log.rules:  # what each agent followed by the end, and how
            comm["followed"] = {a: dict(Counter(self.subs[a].values())) for a in self.ids}
        if self.clock:  # times in comm and the trace are virtual; this is the real time the team took
            comm["sim_clock"], comm["real_team_seconds"] = repr(self.clock.latency), getattr(self, "real_seconds", None)
        comm["model_seconds"] = {a: round(ag.stats.get("model_seconds", 0), 1) for a, ag in self.agents.items()}
        limits = {getattr(a, "context_limit", None) for a in self.agents.values()} - {None}
        if limits:  # --context-total: each agent's share, how often old tool outputs were dropped, the largest prompt
            comm.update({"context_limit": min(limits), "context_drops": sum(a.stats.get("context_drops", 0) for a in self.agents.values()),
                         "agents_trimmed": sum(a.stats.get("context_drops", 0) > 0 for a in self.agents.values()),
                         "max_prompt_tokens": max(a.stats.get("max_prompt_tokens", 0) for a in self.agents.values())})
        comm["unmade_at_end"] = sum(len(self.log.unmade(a)) for a in self.ids) if self.log else 0
        if self.log:
            comm.update(self.log.counts(self.events))
            self.log.close(copy_to=self.wal_copy)
        trace = {"topology": "agent-driven", "benchmark": "cooperbench", "task": self.task["id"],
                 "features": self.feature_of, "comm": "none", "wal_level": self.log.level if self.log else None,
                 "sequential": self.sequential, "order": self.order,
                 "call_seconds": {a: getattr(ag, "call_seconds", []) for a, ag in self.agents.items()},
                 "call_tokens": {a: getattr(ag, "call_tokens", []) for a, ag in self.agents.items()},
                 "events": self.events, **({"wal_log": self.log.entries} if self.log else {}),
                 "conversations": {a: ag.transcript() if hasattr(ag, "transcript") else ag.messages
                                   for a, ag in self.agents.items()}}
        stops = [(results.get(a) or {}).get("stop") for a in self.ids]
        return {"verdict": verdict, "final": "", "stop": "time_limit" if self.expired else
                next((s for s in stops if s and s != "final"), "final"),
                **{k: stats[k] for k in ("turns", "tool_calls", "tool_errors", "prompt_tokens", "completion_tokens")},
                **({k: round(stats[k], 6) if k == "dollars" else stats[k]
                    for k in ("dollars", "cache_read_tokens", "cache_write_tokens", "fallbacks", "refusals")
                    if any(k in a.stats for a in self.agents.values())}),
                "agents": len(self.ids), "rounds": 1, "agent_messages": 0, "comm": comm,
                "out_of_calls": sum(a.limit_hits > 0 for a in self.agents.values()),
                "duplicate_changes": comm["crossed_edits"], "trace": trace}


def run(task, make_agent, run_dir, level=None, claim_ttl=CLAIM_TTL, max_turns=100, sequential=False, reverse=False,
        latency=None, grain="file", release_tests=False, shared_imports=False, claim_on_edit=False,
        release_on_test=False, short_log=False, skip_releases=False):
    return Team(task, make_agent, run_dir, level, claim_ttl, max_turns, sequential, reverse, latency, grain,
                release_tests, shared_imports, claim_on_edit, release_on_test, short_log, skip_releases).run()
