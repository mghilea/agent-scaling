"""Single-agent (SAS) baseline: one LLM tool-calling loop against a vLLM server.

This is the baseline from "Towards a Science of Scaling Agent Systems"
(arXiv 2512.08296). The multi-agent topologies will reuse the Agent class.

Usage (on a compute node, with vLLM serving on localhost:8000):
    python agent.py                                  # run every task in tasks.jsonl
    python agent.py --only primes --show-reasoning   # one task, including the model's thinking
    python agent.py --ask "How many days until 2027?" # your own question (logged, not scored)
    python agent.py --reasoning-effort low --quiet
    python agent.py --benchmark workbench --limit 10  # 10 random WorkBench tasks (see workbench.py)
    python agent.py --benchmark workbench --limit 10 --topology centralized  # a multi-agent system (mas.py)
"""
import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

# openai is imported where the vLLM client is made and used, not here: Claude runs (claude_agent.py) don't need it, and
# in AppWorld's venv the current openai and anthropic SDKs can't be imported into the same process.

ROOT = Path(__file__).resolve().parent
MAX_TOOL_OUTPUT = 4000
PYTHON_TIMEOUT = 30

SYSTEM_PROMPT = """You are a careful problem solver with access to tools.
- Use run_python for any calculation, counting, or data processing. Do not do arithmetic in your head.
- Use read_file to look at files. Paths are relative to the project folder.
- When you are done, end your reply with a single line:
FINAL ANSWER: <answer>
Put only the answer on that line (a number or a short phrase), with no units or explanation."""


# ---- tools ------------------------------------------------------------------

def _print_last_expression(code: str) -> str:
    """Print a trailing bare expression's value, like a notebook cell (gpt-oss expects this)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code  # let Python report it
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return code
    last = tree.body.pop().value
    if isinstance(last, ast.Call) and getattr(last.func, "id", None) == "print":
        return code
    return ast.unparse(tree) + f"\n_ = ({ast.unparse(last)})\nif _ is not None:\n    print(repr(_))\n"


def run_python(code: str) -> str:
    # Runs model-written code as you, in the project folder. Fine for a sandbox
    # account on a compute node; don't point this at anything you care about.
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(_print_last_expression(code))
        path = Path(f.name)
    try:
        p = subprocess.run([sys.executable, str(path)], cwd=ROOT, capture_output=True,
                           text=True, timeout=PYTHON_TIMEOUT)
        out = p.stdout
        if p.stderr:
            out += f"\n[stderr]\n{p.stderr}"
        if p.returncode:
            out += f"\n[exit code {p.returncode}]"
    except subprocess.TimeoutExpired:
        out = f"[error] timed out after {PYTHON_TIMEOUT}s"
    finally:
        path.unlink(missing_ok=True)
    return out.strip() or "[no output - use print() to see results]"


def read_file(path: str) -> str:
    target = (ROOT / path).resolve()
    if not target.is_relative_to(ROOT):
        return "[error] path is outside the project folder"
    if not target.is_file():
        return f"[error] no such file: {path}"
    return target.read_text(errors="replace")


def _schema(name, description, params):
    return {"type": "function", "function": {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": params, "required": list(params)},
    }}


TOOLS = {
    "run_python": (run_python, _schema(
        "run_python",
        "Run a complete Python 3 script and return its stdout and stderr. "
        "Print anything you want to see. The working directory is the project folder.",
        {"code": {"type": "string", "description": "The full Python script to run"}})),
    "read_file": (read_file, _schema(
        "read_file",
        "Return the text contents of a file in the project folder.",
        {"path": {"type": "string", "description": "Path relative to the project folder, e.g. data/sales.csv"}})),
}


_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f"}


def _lenient_args(arguments: str):
    """--repair-calls: arguments that aren't valid JSON but are meant as {"key": "value"}, or None.

    gpt-oss often closes a string argument as if it were a list ("...\"]}", from a code tool it was trained on that
    takes a command list), and writes code with unescaped quotes or backslashes (Regex(r"\\d")). Drop the stray "]"; if
    the value still doesn't parse, take everything between the key and the closing quote, decoding only the valid
    escapes."""
    s = (arguments or "").strip()
    try:
        value = json.loads(re.sub(r'"\s*\]\s*\}$', '"}', s), strict=False)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    m = re.fullmatch(r'\{\s*"(\w+)"\s*:\s*"(.*)"\s*\]?\s*\}', s, re.S)
    if not m:
        return None

    def decode(t):
        e = t.group(1)
        return chr(int(e[1:], 16)) if e[0] == "u" else _ESCAPES.get(e, t.group(0))
    return {m.group(1): re.sub(r'\\(u[0-9a-fA-F]{4}|.)', decode, m.group(2), flags=re.S)}


def call_tool(name: str, arguments: str, tools=TOOLS, repair=False, max_output=None) -> str:
    if name not in tools:
        return f"[error] unknown tool: {name}"
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        args = None
    required = tools[name][1]["function"]["parameters"].get("required", [])
    if repair and not isinstance(args, dict):
        args = _lenient_args(arguments)  # a stray "]" or unescaped quotes and backslashes in a JSON object
    if repair and not isinstance(args, dict):
        # --repair-calls: gpt-oss sometimes writes the arguments as a Python dict, e.g. {"code": """..."""}, which
        # isn't JSON. Read it as Python instead of running the whole text as code (that "runs" a dict literal).
        try:
            args = ast.literal_eval((arguments or "").strip())
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            args = None
    if repair and isinstance(args, dict) and len(required) == 1 and required[0] not in args and len(args) == 1:
        # ... or garbles the argument's name, e.g. "analysis to=functions.execute_python code" for "code".
        key = next(iter(args))
        if key.split()[-1:] == [required[0]] or key.endswith(required[0]):
            args = {required[0]: args[key]}
    if not isinstance(args, dict):
        # gpt-oss was trained with a built-in python tool that takes raw code, so it
        # often sends the script itself instead of {"code": ...}. For single-argument
        # tools, treat the raw text as that argument rather than burning a turn.
        if len(required) != 1:
            return "[error] arguments must be a JSON object"
        args = {required[0]: arguments}
    params = tools[name][1]["function"]["parameters"].get("properties", {})
    if repair and params and set(args) - set(params):
        # --repair-calls: arguments the tool doesn't take (gpt-oss passes an API's arguments, e.g. username=...,
        # straight to execute_python). Say what the tool takes instead of a raw TypeError.
        wanted = ", ".join(f"{k} ({v.get('type', 'any')})" for k, v in params.items())
        hint = ""
        if len(required) == 1:
            hint = f" Pass a single argument, `{required[0]}`" + (
                " (to call an API, write the call as Python code in it)." if required[0] == "code" else ".")
        return (f"[error] {name} takes these arguments: {wanted}. You passed: {', '.join(sorted(args))}."
                f"{hint} Nothing ran.")
    try:
        out = tools[name][0](**args)
    except Exception as e:
        return f"[error] {type(e).__name__}: {e}"
    limit = max_output or MAX_TOOL_OUTPUT
    if len(out) > limit:
        out = out[:limit] + f"\n[truncated {len(out) - limit} chars]"
    return out


# ---- display ----------------------------------------------------------------

_COLOR = sys.stdout.isatty()
BOLD, DIM, GREEN, YELLOW, CYAN = "1", "2", "32", "33", "36"


def _c(color, text):
    return f"\033[{color}m{text}\033[0m" if _COLOR else text


def _block(label, text, color, limit=1500):
    """Render text as a labelled, indented block: '  run_python │ line 1\n             │ line 2'."""
    text = (text or "").strip()
    if len(text) > limit:
        text = text[:limit] + f"\n... [{len(text) - limit} more chars]"
    lines = text.splitlines() or [""]
    head, pad = _c(color, f"  {label:>10} │ "), _c(color, f"  {'':>10} │ ")
    return head + lines[0] + "".join(f"\n{pad}{line}" for line in lines[1:])


def _show_args(arguments: str) -> str:
    """Show a tool call's arguments readably: the code itself for run_python, not escaped JSON."""
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return arguments
    if isinstance(args, dict) and len(args) == 1:
        return str(next(iter(args.values())))
    return json.dumps(args, indent=2)


# ---- agent ------------------------------------------------------------------

MALFORMED_CALL = re.compile(r"<\|(start|channel|call|message)\|>|\bto=functions\.")


def repair_name(name, tools):
    """A tool name with format tokens or stray characters stuck to it ('x?commentary', 'x</commentary', 'x...',
    'xjson'), as the tool's own name if that is what it is; otherwise unchanged."""
    m = re.match(r"\w+", name)
    if m:
        for candidate in (m.group(0), re.sub(r"(json|commentary)$", "", m.group(0))):
            if candidate in tools:
                return candidate
    return name


def new_stats():
    return {"turns": 0, "tool_calls": 0, "tool_errors": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "max_prompt_tokens": 0, "context_drops": 0, "model_seconds": 0.0}


# Context limits (--context-total): an agent whose conversation would no longer fit replaces its oldest tool outputs
# with this note, keeping the system prompt, the task and its most recent tool outputs.
CONTEXT_DROPPED = "[This older tool output was removed to keep the conversation within your context limit.]"
CONTEXT_RESERVE = 8192   # tokens kept free for the model's reply (reasoning and tool calls)
CONTEXT_KEEP_RECENT = 4  # the latest tool outputs are never removed
CONTEXT_MARGIN = 1.05    # the prompt estimate is padded by 5%, so an undercount can't push a request past the window


def _chars(m):
    """Characters of a message as the model sees it: its text, reasoning and tool-call arguments."""
    n = len(str(m.get("content") or "")) + len(str(m.get("reasoning") or ""))
    for tc in m.get("tool_calls") or []:
        n += len(str((tc.get("function") or {}).get("arguments") or "")) + 20
    return n + 12  # per-message framing


class Agent:
    """One reasoning loop: ask the model, run any tools it calls, repeat until it answers.

    The conversation stays in self.messages, so a multi-agent system (mas.py) can send the same
    agent another message later and it carries on from where it stopped.
    """

    def __init__(self, client, model, tools=TOOLS, system_prompt=SYSTEM_PROMPT, max_turns=12,
                 reasoning_effort="medium", verbose=True, show_reasoning=False, name="", retry_malformed=False,
                 repair_calls=False, max_tool_output=None, context_limit=None):
        self.client = client
        self.model = model
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.reasoning_effort = reasoning_effort
        self.verbose = verbose
        self.show_reasoning = show_reasoning
        self.name = name  # shown in logs when several agents run at once
        # Retry tool calls written out as text instead of taking them as the answer. Off for WorkBench unless
        # --repair-calls, so its runs stay comparable with the ones made before this existed.
        self.retry_malformed = retry_malformed
        # --repair-calls (WorkBench): also retry an empty reply, which is almost always a call the parser dropped
        # (its reasoning ends "Let's do wal_append."), and strip stray characters from tool names.
        self.repair_calls = repair_calls
        self.max_tool_output = max_tool_output  # characters of a tool result the model sees (default MAX_TOOL_OUTPUT)
        # Tokens this agent's conversation may take, prompt and reply together (--context-total split among a team),
        # or None for the server's own limit. See _fit_context.
        self.context_limit = context_limit
        self._tokens_per_char = 1 / 3  # cautious until calibrated against the server's exact prompt counts
        self._schema_chars = 0  # characters of the tool schemas sent with the current call
        self.messages = [{"role": "system", "content": system_prompt}]
        self.stats = new_stats()
        self.call_seconds = []  # each model call's duration, in order (retries included)
        self.call_tokens = []   # and its [prompt, completion] tokens (to fit the simulated clock's latency model)
        self.clock = None       # vclock.VirtualClock (a team's --sim-clock): told when each model call starts and ends
        self.limit_hits = 0  # times a send() stopped at max_turns
        self._stats_lock = threading.Lock()  # an orchestrator's calls can run in parallel threads
        # Optional: a function returning text that arrived while the agent was working (messages from
        # teammates), or None. It is checked after each round of tool calls and added as a user message.
        self.inbox = None

    def log(self, text):
        if self.verbose:
            print(text, flush=True)

    def run(self, task: str) -> dict:
        """Start a fresh conversation on task."""
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.stats = new_stats()
        self.call_seconds = []
        self.call_tokens = []
        self.limit_hits = 0  # times a send() stopped at max_turns
        return self.send(task)

    def send(self, text: str) -> dict:
        """Add a user message and loop, running tools, until the model answers without calling one."""
        self.messages.append({"role": "user", "content": text})
        for _ in range(self.max_turns):
            msg, entry = self._call(self.messages, use_tools=True)
            if not msg.tool_calls and self.retry_malformed and MALFORMED_CALL.search(msg.content or ""):
                # gpt-oss sometimes writes a tool call out as text (raw "<|channel|>... to=functions.x"),
                # which vLLM doesn't parse. That isn't an answer: say so and let it call again.
                self.messages.append(entry)
                self.messages.append({"role": "user", "content": "Your last tool call was not in the right "
                                      "format and did not run. Call the tool again."})
                with self._stats_lock:
                    self.stats["tool_errors"] += 1
                continue
            if not msg.tool_calls and self.repair_calls and not (msg.content or "").strip():
                self.messages.append(entry)
                self.messages.append({"role": "user", "content": "Your last reply was empty and no tool ran. If you "
                                      "meant to call a tool, call it again; if you are done, say so."})
                with self._stats_lock:
                    self.stats["tool_errors"] += 1
                continue
            if not msg.tool_calls:
                self.messages.append(entry)
                self.log(_block("answer", msg.content, GREEN))
                return {"final": msg.content or "", "stop": "final", "messages": self.messages, **self.stats,
                        "call_seconds": list(self.call_seconds), "call_tokens": list(self.call_tokens)}

            if msg.content:
                self.log(_block("says", msg.content, DIM))
            for tc in msg.tool_calls:
                # vLLM's gpt-oss parser sometimes leaves format tokens on the name, like
                # "email_search_emails<|channel|>commentary". Keep just the tool name.
                tc.function.name = tc.function.name.split("<|")[0].strip()
                if self.repair_calls and tc.function.name not in self.tools:
                    tc.function.name = repair_name(tc.function.name, self.tools)
            entry["tool_calls"] = [tc.model_dump(exclude_none=True) for tc in msg.tool_calls]
            self.messages.append(entry)
            for tc in msg.tool_calls:
                self.log(_block(tc.function.name, _show_args(tc.function.arguments), CYAN, limit=3000))
                out = call_tool(tc.function.name, tc.function.arguments, self.tools, repair=self.repair_calls,
                                max_output=self.max_tool_output)
                failed = out.startswith("[error]") or "[exit code" in out
                with self._stats_lock:
                    self.stats["tool_calls"] += 1
                    self.stats["tool_errors"] += failed
                self.log(_block("output", out, YELLOW if failed else DIM, limit=800))
                self.messages.append({"role": "tool", "tool_call_id": tc.id,
                                      "name": tc.function.name, "content": out})
            arrived = self.inbox() if self.inbox else None
            if arrived:
                self.log(_block("arrived", arrived, DIM, limit=800))
                self.messages.append({"role": "user", "content": arrived})

        self.limit_hits += 1
        self.log(_c(YELLOW, f"  {self.name or 'agent'} stopped: hit --max-turns ({self.max_turns}) "
                            "without a final answer"))
        return {"final": "", "stop": "max_turns", "messages": self.messages, **self.stats,
                "call_seconds": list(self.call_seconds), "call_tokens": list(self.call_tokens)}

    def reply(self, text: str) -> str:
        """Add a user message and get one plain-text answer, with no tools (e.g. a summary)."""
        self.messages.append({"role": "user", "content": text})
        msg, entry = self._call(self.messages, use_tools=False)
        self.messages.append(entry)
        return msg.content or ""

    def ask(self, messages: list) -> tuple[str, str]:
        """One plain-text call on a standalone prompt, outside this agent's conversation.

        Returns the reply and the model's reasoning (empty if it gave none)."""
        msg, entry = self._call(messages, use_tools=False)
        return msg.content or "", entry.get("reasoning", "")

    def _estimate(self, messages):
        return int((sum(_chars(m) for m in messages) + self._schema_chars) * self._tokens_per_char)

    def _fit_context(self, messages):
        """Keep the conversation within self.context_limit: replace the oldest tool outputs (all but the last
        CONTEXT_KEEP_RECENT) with CONTEXT_DROPPED until the prompt leaves CONTEXT_RESERVE tokens for the reply.
        Returns the tokens left for the reply (None without a limit)."""
        if not self.context_limit:
            return None
        budget = int((self.context_limit - CONTEXT_RESERVE) / CONTEXT_MARGIN)
        est = self._estimate(messages)
        if est > budget:
            tools = [m for m in messages if m.get("role") == "tool" and m.get("content") != CONTEXT_DROPPED]
            for m in tools[:max(0, len(tools) - CONTEXT_KEEP_RECENT)]:
                if est <= budget:
                    break
                est -= int((len(str(m.get("content") or "")) - len(CONTEXT_DROPPED)) * self._tokens_per_char)
                m["content"] = CONTEXT_DROPPED
                with self._stats_lock:
                    self.stats["context_drops"] += 1
            if est > budget:  # still too long: earlier reasoning goes too (all but the latest reply's)
                replies = [m for m in messages if m.get("role") == "assistant" and m.get("reasoning")]
                for m in replies[:-1]:
                    est -= int(len(str(m["reasoning"])) * self._tokens_per_char)
                    m.pop("reasoning", None)
                    m.pop("reasoning_content", None)
                    if est <= budget:
                        break
            self.log(_c(YELLOW, f"  {self.name or 'agent'}: conversation trimmed to fit its context limit "
                                f"({self.context_limit} tokens): about {est} prompt tokens now"))
        return max(1024, self.context_limit - int(est * CONTEXT_MARGIN) - 16)

    def _call(self, messages, use_tools):
        from openai import NOT_GIVEN, BadRequestError
        started = time.time()
        schemas = [schema for _, schema in self.tools.values()] if use_tools else []
        self._schema_chars = len(json.dumps(schemas)) if schemas else 0
        room = self._fit_context(messages)
        if self.clock:
            self.clock.model_start(self.name)
        kwargs = dict(model=self.model, messages=messages, tools=schemas or NOT_GIVEN,
                      # reasoning_effort is gpt-oss's (Harmony) setting; other models served by vLLM don't take it
                      **({"reasoning_effort": self.reasoning_effort} if "gpt-oss" in (self.model or "") else {}),
                      **({"max_tokens": room} if room else {}))
        for attempt in range(4):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except BadRequestError as e:
                if not (self.context_limit and "context" in str(e).lower()) or attempt == 3:
                    raise
                # the estimate was too low (e.g. a denser tool output than the calibration saw): count more
                # conservatively, trim again and retry
                self._tokens_per_char *= 1.25
                kwargs["max_tokens"] = self._fit_context(messages)
        used = ""
        elapsed = time.time() - started
        with self._stats_lock:
            self.stats["model_seconds"] += elapsed
            self.call_seconds.append(round(elapsed, 2))
            u = getattr(resp, "usage", None)
            self.call_tokens.append([getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0])
            self.stats["turns"] += 1
            turn = self.stats["turns"]
            if resp.usage:
                self.stats["prompt_tokens"] += resp.usage.prompt_tokens
                self.stats["completion_tokens"] += resp.usage.completion_tokens
                self.stats["max_prompt_tokens"] = max(self.stats["max_prompt_tokens"], resp.usage.prompt_tokens)
                used = f"{resp.usage.prompt_tokens} prompt + {resp.usage.completion_tokens} completion tokens, "
                chars = sum(_chars(m) for m in messages) + self._schema_chars
                if chars:  # calibrate the estimate on this exact count (never below 1 token per 4.5 characters)
                    self._tokens_per_char = max(resp.usage.prompt_tokens / chars, 1 / 4.5)
        if self.clock:  # outside the stats lock: the next action waits for its virtual time, not for this call
            self.clock.model_end(self.name, *self.call_tokens[-1])
        who = f"{self.name} " if self.name else ""
        self.log(_c(BOLD, f"── {who}turn {turn} ──") + _c(DIM, f" {used}{time.time() - started:.1f}s"))

        msg = resp.choices[0].message
        entry = {"role": "assistant", "content": msg.content}
        # gpt-oss needs its earlier reasoning passed back between tool calls.
        reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
        if reasoning:
            entry["reasoning"] = reasoning
            if "gpt-oss" not in (self.model or ""):
                entry["reasoning_content"] = reasoning  # Qwen's chat templates read earlier thinking from this field
            if self.show_reasoning:
                self.log(_c(DIM, _block("thinking", reasoning, DIM)))
        return msg, entry


# ---- scoring ----------------------------------------------------------------

def extract_answer(text: str):
    found = re.findall(r"FINAL ANSWER:?\**\s*(.+)", text or "", re.IGNORECASE)
    return found[-1].strip() if found else None


def _normalize(s: str) -> str:
    return s.strip().strip("*`").strip().rstrip(".").replace(",", "").replace("$", "").strip().lower()


def is_correct(answer, expected) -> bool:
    if answer is None:
        return False
    a, e = _normalize(answer), _normalize(str(expected))
    try:
        return abs(float(a) - float(e)) <= 1e-6 * max(1.0, abs(float(e)))
    except ValueError:
        return a == e


# ---- main -------------------------------------------------------------------

def git_commit():
    """Short commit hash of the code that produced a run, with -dirty if there are uncommitted edits."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    try:
        commit = git("rev-parse", "--short", "HEAD")
        return (commit + ("-dirty" if git("status", "--porcelain") else "")) or None
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--base-urls",
                    help="comma-separated vLLM URLs, one model server per agent: a CooperBench team's i-th agent uses the "
                         "i-th (wrapping around), a single agent the first; overrides --base-url")
    ap.add_argument("--model", help="vLLM's --served-model-name (default: whatever the server is running)")
    ap.add_argument("--benchmark", default="toy", choices=["toy", "workbench", "browsecomp", "appworld", "cooperbench"],
                    help="toy: the task file (--tasks); workbench: WorkBench tasks, scored by its evaluator; "
                         "browsecomp: BrowseComp-Plus questions (the paper's 100), graded by an LLM judge; "
                         "appworld: AppWorld tasks (run with $APPWORLD_PYTHON), scored by its evaluator")
    ap.add_argument("--subset", default="core",
                    help="cooperbench: a subset of feature pairs from its dataset/subsets (core 10, flash 50, lite 100, all; "
                         "team3_250, team3_all: groups of three features)")
    ap.add_argument("--edit-tools", action="store_true",
                    help="cooperbench, single agent: bash is read-only and files change only through write_file, "
                         "replace_in_file and delete_file, as in the teams (which always have them)")
    ap.add_argument("--sequential-features", action="store_true",
                    help="cooperbench, single agent (user, 2026-12-11): the features one at a time in one conversation "
                         "instead of all at once; the next arrives when the agent replies without a tool call or has used "
                         "its share of --max-turns (split evenly among the features). Run names: -seq")
    ap.add_argument("--dataset", default="dev", choices=["train", "dev", "test_normal", "test_challenge"],
                    help="appworld: which split")
    ap.add_argument("--tasks", default=str(ROOT / "tasks.jsonl"))
    ap.add_argument("--only", help="run just the task with this id (several: comma-separated)")
    ap.add_argument("--limit", type=int, help="workbench: run a random sample of this many tasks; "
                                                  "browsecomp: the first this many of the paper's 100")
    ap.add_argument("--seed", type=int, default=0, help="workbench: which random sample --limit takes")
    ap.add_argument("--split", type=int, default=0,
                    help="browsecomp, multi-agent: split the document collection into this many parts, one per agent "
                         "(strict: an agent can only search and open its own part)")
    ap.add_argument("--offset", type=int, default=0,
                    help="browsecomp, appworld: skip this many tasks first (to split a run across jobs with --limit)")
    ap.add_argument("--domain", action="append", help="workbench: only this domain (repeatable), e.g. email")
    ap.add_argument("--min-changes", type=int, default=0,
                    help="workbench: only tasks whose correct answer makes at least this many changes")
    ap.add_argument("--topology", default="single",
                    choices=["single", "independent", "centralized", "decentralized", "hybrid", "agent-driven"],
                    help="one agent, one of the paper's multi-agent systems (mas.py), or an agent-driven team "
                         "with no rounds and a shared workspace (agent_driven.py); workbench only")
    ap.add_argument("--comm", default="all", choices=["all", "text", "a2a", "shared", "none"],
                    help="agent-driven: channels the agents may use (all = free choice)")
    ap.add_argument("--team-answer", default="propose", choices=["propose", "vote"],
                    help="agent-driven, browsecomp: how the team answers. propose: each agent proposes, then the team "
                         "decides and one agent submits (the first submission is final). vote: the last submission, "
                         "else a majority vote over final replies (runs before 7 October)")
    ap.add_argument("--wal-piggyback", action="store_true",
                    help="with --wal, agent-driven: append the log entries an agent hasn't seen to every tool result")
    ap.add_argument("--wal-mode", default="full", choices=["full", "changes-only", "post-anytime", "advisory"],
                    help="with --wal, agent-driven, ablations of the log: changes-only (no intents), post-anytime (no "
                         "read-before-posting rule), advisory (nothing enforced)")
    ap.add_argument("--wal-drafts", action="store_true",
                    help="with --wal, agent-driven: keep an intent whose post was refused for unread entries, and "
                         "record it when the agent makes a change it covers without posting again")
    ap.add_argument("--coordinate", action="store_true",
                    help="agent-driven: ask agents to agree on who does what before changing anything")
    ap.add_argument("--wal", action="store_true",
                    help="multi-agent, workbench: a write-ahead log agents must read and post their intent to "
                         "before each change (wal.py). Agent-driven teams share one workspace; the paper's topologies "
                         "keep a private copy per worker, and the log shows each what the others are doing")
    ap.add_argument("--repair-calls", action="store_true",
                    help="retry a tool call the model wrote out as text or that came back empty, and strip stray "
                         "characters from tool names, instead of taking them as the agent's answer (browsecomp always "
                         "retries calls written out as text)")
    ap.add_argument("--turn-budget", type=int,
                    help="agent-driven: model calls per agent for the whole task (default 30, as before)")
    ap.add_argument("--no-pause", action="store_true",
                    help="agent-driven: one activation may use the agent's whole budget, instead of pausing "
                         "after 12 calls until a teammate contacts it")
    ap.add_argument("--wal-level", choices=["L1", "L2", "L3", "L4", "L5", "L6", "L6s", "L7", "L4v0", "L4v0-strict"],
                    help="appworld and cooperbench teams (--topology agent-driven): the write-ahead log of wal2.py at this "
                         "enforcement level (L1 nothing checked; L2 claims; L3 L2 + catch-up on relevant entries; L4 L2 + "
                         "catch-up on every entry; L5 L3 + a teammate's open claim on the same target refused; L6 L4 + the "
                         "same; L6s (cooperbench): L6 with publish-subscribe catch-up: an agent must read new entries "
                         "about what it follows (claimed, edited, read, or subscribed to) before it posts or edits, "
                         "the rest only on wal_read; L7 (cooperbench): L6 with the agents taking turns, one at a time, so nothing runs "
                         "concurrently; L4v0, L4v0-strict: earlier definitions, runs lad02-lad06); without it, no log (L0)")
    ap.add_argument("--sim-clock", action="store_true",
                    help="cooperbench teams: the simulated clock of vclock.py: each agent's model calls take the time "
                         "they would on a model server of its own (from their tokens), and the agents' actions take "
                         "effect in that order, whatever the real servers' load; times in the results are virtual")
    ap.add_argument("--sim-latency", default="",
                    help="with --sim-clock: c0,prefill,decode of vclock.Latency (seconds; prompt and completion tokens "
                         "per second); default vclock's")
    ap.add_argument("--lock-grain", default="file", choices=["file", "function", "function-only"],
                    help="cooperbench teams with a claim-checking WAL level (L2-L7): what a claim locks: a whole file "
                         "(default), single functions (regions.py: path::name, with whole files still possible), or "
                         "function-only: single functions only, enforced (an edit's functions from the lines it changes)")
    ap.add_argument("--seq-reverse", action="store_true",
                    help="with --wal-level L7: the agents take turns from the last feature's to the first's")
    ap.add_argument("--claim-ttl", type=int,
                    help="with --wal-level: seconds a claim stays open without its change (default 90; cooperbench: "
                         "600 seconds without an edit to the claimed file)")
    ap.add_argument("--release-before-tests", action="store_true",
                    help="cooperbench teams with a claim-checking WAL level: a wal_release tool, and test commands "
                         "(pytest, go test, npm test, ...) refused while the agent holds claims (user, 2026-12-09)")
    ap.add_argument("--shared-imports", action="store_true",
                    help="with --lock-grain function or function-only: import statements are a claim target of their "
                         "own, path::<imports>, that teammates can hold at the same time (user, 2026-12-09)")
    # fewer tokens for the log (user, 2026-12-11), each its own switch
    ap.add_argument("--claim-on-edit", action="store_true",
                    help="cooperbench teams with a claim-checking WAL level: an edit to targets the agent hasn't claimed "
                         "claims them (logged as an intent) instead of being refused, unless a teammate holds one; "
                         "wal_intend becomes optional. Run names: -coe")
    ap.add_argument("--release-on-test", action="store_true",
                    help="cooperbench teams with a claim-checking WAL level: running tests releases the agent's claims "
                         "first (instead of --release-before-tests' refusal and wal_release tool). Run names: -rot")
    ap.add_argument("--short-log", action="store_true",
                    help="cooperbench teams with a WAL: compact log entries (targets without repo.edit, plans cut at 120 "
                         "characters, edits without the tool name, an agent's releases in a row on one line). Run "
                         "names: -slog")
    ap.add_argument("--catchup-skip-releases", action="store_true",
                    help="cooperbench teams at L4, L6 or L7: unread releases of claims don't refuse an intent or an edit "
                         "(the agent sees them at its next read); user, 2026-12-14. Run names: -srel")
    ap.add_argument("--team-complete", default="all", choices=["all", "first"],
                    help="appworld teams: all (default since 2026-11-17): the task ends once every agent has called "
                         "complete_task (or stopped), with the answer most gave; first: the first call ends it (earlier runs)")
    ap.add_argument("--context-total", type=int,
                    help="tokens of context for the whole setup: a single agent gets all of it, each agent of an "
                         "N-agent team 1/N (cooperbench). An agent whose conversation would no longer fit drops its "
                         "oldest tool outputs. Default: no limit beyond the server's")
    ap.add_argument("--context-per-agent", type=int,
                    help="tokens of context for every agent, a team's each (cooperbench): an agent whose conversation "
                         "would no longer fit drops its oldest tool outputs, as with --context-total, which splits one "
                         "window among a team instead")
    ap.add_argument("--agents", type=int,
                    help="multi-agent: number of worker agents (default 3, as in the paper; cooperbench teams have one "
                         "agent per feature of the task instead)")
    ap.add_argument("--rounds", type=int,
                    help="multi-agent: max rounds (default as in the paper: 5 centralized/hybrid, 3 decentralized)")
    ap.add_argument("--max-turns", type=int,
                    help="turns per agent (per round, for multi-agent): default 12, or 20 for workbench")
    ap.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--ask", help="ask your own question instead of running the task file")
    ap.add_argument("--show-reasoning", action="store_true", help="also print the model's reasoning each turn")
    ap.add_argument("--quiet", action="store_true", help="only print one result line per task")
    ap.add_argument("--tag", help="suffix for the run directory, e.g. rep03, so parallel repeats get distinct names")
    ap.add_argument("--max-dollars", type=float,
                    help="Claude models (--model claude-...): stop the run once it has spent this much (required)")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"],
                    help="Claude models: thinking effort (default high)")
    ap.add_argument("--no-fallbacks", action="store_true",
                    help="Claude models: if the model declines a request, stop instead of re-running it on another model")
    args = ap.parse_args()

    wb = bc = aw = cb = None
    if args.ask:
        tasks = [{"id": "ask", "question": args.ask}]
    elif args.benchmark == "workbench":
        import workbench as wb
        tasks = wb.load_tasks(args.domain, args.limit, args.seed, args.min_changes)
    elif args.benchmark == "browsecomp":
        import browsecomp as bc
        tasks = bc.load_tasks(args.limit, offset=args.offset)
    elif args.benchmark == "cooperbench":
        import cooperbench_bench as cb
        tasks = cb.load_tasks(args.subset, args.limit, args.offset)
    elif args.benchmark == "appworld":
        import appworld_bench as aw
        tasks = aw.load_tasks(args.dataset, args.limit, args.offset, args.seed)
    else:
        tasks = [json.loads(line) for line in open(args.tasks) if line.strip()]
    if args.only:
        wanted = set(args.only.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]
    if not tasks:
        sys.exit("no tasks to run")
    multi = args.topology != "single"
    if multi and not (wb or bc or ((aw or cb) and args.topology == "agent-driven")):
        sys.exit("the multi-agent topologies need --benchmark workbench or browsecomp (appworld, cooperbench: "
                 "--topology agent-driven)")
    if (aw or cb) and multi and args.comm != "none":
        sys.exit("AppWorld and CooperBench teams have no channels between agents yet: add --comm none")
    if cb and multi and args.agents is not None:
        sys.exit("CooperBench teams have one agent per feature of the task (2 for pairs, 3 in the team3 subsets): "
                 "drop --agents")
    if args.agents is None and not (cb and multi):  # cooperbench teams: one per feature, set by each task
        args.agents = 3
    if args.wal_level and not ((aw or cb) and args.topology == "agent-driven"):
        sys.exit("--wal-level is for AppWorld and CooperBench teams (--topology agent-driven); WorkBench uses --wal")
    if cb and args.wal_level and args.wal_level not in ("L1", "L2", "L3", "L4", "L5", "L6", "L6s", "L7"):
        sys.exit("CooperBench teams have WAL levels L1-L7 (L4v0 and L4v0-strict are AppWorld's earlier definitions)")
    if args.wal_level == "L6s" and not cb:
        sys.exit("--wal-level L6s (publish-subscribe catch-up) is for CooperBench teams")
    if args.wal_level == "L7" and not cb:
        sys.exit("--wal-level L7 (agents taking turns) is for CooperBench teams")
    if args.seq_reverse and args.wal_level != "L7":
        sys.exit("--seq-reverse goes with --wal-level L7")
    if args.release_before_tests and not (cb and args.wal_level in ("L2", "L3", "L4", "L5", "L6", "L6s", "L7")):
        sys.exit("--release-before-tests is for CooperBench teams at a WAL level that checks claims (L2-L7)")
    if (args.claim_on_edit or args.release_on_test) and not (cb and args.wal_level in ("L2", "L3", "L4", "L5", "L6", "L6s", "L7")):
        sys.exit("--claim-on-edit and --release-on-test are for CooperBench teams at a WAL level that checks claims (L2-L7)")
    if args.release_on_test and args.release_before_tests:
        sys.exit("--release-on-test replaces --release-before-tests: use one")
    if args.short_log and not (cb and args.wal_level):
        sys.exit("--short-log is for CooperBench teams with a WAL level")
    if args.catchup_skip_releases and not (cb and args.wal_level in ("L4", "L6", "L7")):
        sys.exit("--catchup-skip-releases is for CooperBench teams at L4, L6 or L7 (catch-up on every entry)")
    if args.shared_imports and args.lock_grain == "file":
        sys.exit("--shared-imports goes with --lock-grain function or function-only")
    if args.lock_grain != "file" and not (cb and args.wal_level in ("L2", "L3", "L4", "L5", "L6", "L6s", "L7")):
        sys.exit(f"--lock-grain {args.lock_grain} is for CooperBench teams at a WAL level that checks claims (L2-L7)")
    if args.sim_clock and not (cb and args.topology == "agent-driven" and args.wal_level != "L7"):
        sys.exit("--sim-clock is for concurrent CooperBench teams (L7's agents take turns anyway)")
    if args.context_total and args.context_per_agent:
        sys.exit("--context-total (one window split among a team) or --context-per-agent (a window each), not both")
    if args.context_per_agent and not cb:
        sys.exit("--context-per-agent is for --benchmark cooperbench")
    if args.context_total and not cb:
        sys.exit("--context-total is for --benchmark cooperbench (its teams split it among their agents)")
    if args.edit_tools and not cb:
        sys.exit("--edit-tools is for --benchmark cooperbench")
    if args.sequential_features and (not cb or multi or (args.model or "").startswith("claude-")):
        sys.exit("--sequential-features is for the single agent on --benchmark cooperbench (local model)")
    args.claim_ttl = args.claim_ttl or (600 if cb else 90)
    if args.wal and not (wb and multi):
        sys.exit("--wal needs --benchmark workbench and a multi-agent topology")
    if (args.wal_piggyback or args.wal_drafts or args.wal_mode != "full") and not (args.wal and args.topology == "agent-driven"):
        sys.exit("--wal-piggyback, --wal-drafts and --wal-mode need --wal and --topology agent-driven")
    if (args.turn_budget or args.no_pause) and args.topology != "agent-driven":
        sys.exit("--turn-budget and --no-pause are for --topology agent-driven (other setups: --max-turns)")
    if args.wal_mode != "full" and (args.wal_piggyback or args.wal_drafts):
        sys.exit("--wal-mode ablations run on the plain log, without --wal-piggyback or --wal-drafts")
    if args.split and not (bc and multi and args.split == args.agents):
        sys.exit("--split needs --benchmark browsecomp, a multi-agent topology, and one part per agent (--agents)")

    claude = (args.model or "").startswith("claude-")  # an Anthropic API model instead of the local vLLM server
    if (args.context_total or args.context_per_agent) and claude:
        sys.exit("--context-total and --context-per-agent are implemented for the vLLM agent only")
    if claude:
        import claude_agent
        if bc:
            sys.exit("BrowseComp grades with the vLLM model; Claude models run AppWorld, WorkBench or tasks.jsonl")
        if args.max_dollars is None:
            sys.exit("Claude models cost money: set --max-dollars (the run stops once it has spent that much)")
        client, budget = claude_agent.make_client(), claude_agent.Budget(args.max_dollars)
        clients = [client]
    else:
        from openai import OpenAI
        urls = args.base_urls.split(",") if args.base_urls else [args.base_url]
        clients = [OpenAI(base_url=u.strip(), api_key="EMPTY") for u in urls]
        client = clients[0]
        if not args.model:
            args.model = client.models.list().data[0].id

    args.max_turns = args.max_turns or (20 if wb else 30 if bc else 100 if (aw or cb) else 12)
    driven = args.topology == "agent-driven"
    if multi and not driven:
        import mas
        args.rounds = args.rounds or mas.DEFAULT_ROUNDS[args.topology]
    aw_team = bool(aw) and driven
    cb_team = bool(cb) and driven
    if driven and not (aw_team or cb_team):
        import agent_driven
    if aw_team:
        import appworld_team
    if cb_team:
        import cooperbench_team
        import vclock
    topo_name = f"agent-driven-{args.comm}{'-coord' if args.coordinate else ''}{'-wal' if args.wal else ''}{'-' + args.wal_mode if args.wal_mode != 'full' else ''}{'-pb' if args.wal_piggyback else ''}{'-dr' if args.wal_drafts else ''}" if driven else args.topology
    topo_name += "-wal" if args.wal and not driven else ""
    topo_name += f"-split{args.split}" if args.split else ""
    topo_name += "-propose" if driven and bc and args.team_answer == "propose" else ""
    topo_name += "-np" if args.no_pause else ""
    topo_name += f"-tb{args.turn_budget}" if args.turn_budget else ""
    topo_name += f"-{args.wal_level}" if args.wal_level else ""
    topo_name += {"function": "-fn", "function-only": "-fnx"}.get(args.lock_grain, "")
    topo_name += f"-ttl{args.claim_ttl}" if cb and args.wal_level and args.claim_ttl != 600 else ""  # cooperbench only: AppWorld runs keep their names
    topo_name += ("-rel" if args.release_before_tests else "") + ("-imp" if args.shared_imports else "")
    topo_name += ("-coe" if args.claim_on_edit else "") + ("-rot" if args.release_on_test else "") + \
        ("-slog" if args.short_log else "") + ("-srel" if args.catchup_skip_releases else "")
    topo_name += "-cfirst" if aw and driven and args.team_complete == "first" else ""
    kind = "ask" if args.ask else ("sas" if not multi else topo_name) + ("-et" if cb and not multi and args.edit_tools else "") + \
        ("-seq" if args.sequential_features else "") + \
        ("-rc" if args.repair_calls else "") + (f"-ctx{args.context_total // 1024}k" if args.context_total else "") + \
        (f"-cpa{args.context_per_agent // 1024}k" if args.context_per_agent else "") + \
        ("-sim" if args.sim_clock else "") + \
        ("-workbench" if wb else "-browsecomp" if bc else f"-appworld-{args.dataset}" if aw else f"-cooperbench-{args.subset}" if cb else "")
    # A run's directory is named by the second it starts. Several runs started together (suite.sbatch's chunks of one
    # run share their tag) can land on the same second: claim the directory atomically, else take the next second's.
    (ROOT / "runs").mkdir(exist_ok=True)
    while True:
        run_dir = ROOT / "runs" / f"{datetime.now():%Y%m%d-%H%M%S}-{kind}-{args.model}{'-' + args.tag if args.tag else ''}"
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            time.sleep(1.1)
    (run_dir / "traces").mkdir()
    (run_dir / "config.json").write_text(json.dumps({"git_commit": git_commit(), **vars(args)}, indent=2))

    def make_agent(**kwargs):
        team_size = kwargs.pop("team_size", 1)  # --context-total is split among a team's agents
        server = kwargs.pop("server", 0)        # --base-urls: which model server this agent uses
        if args.context_total and not claude:
            kwargs["context_limit"] = args.context_total // team_size
        elif args.context_per_agent and not claude:
            kwargs["context_limit"] = args.context_per_agent
        if claude:
            return claude_agent.ClaudeAgent(client, args.model, budget, max_turns=args.max_turns, effort=args.effort,
                                            verbose=not args.quiet, fallbacks=not args.no_fallbacks,
                                            max_tool_output=aw.MAX_TOOL_OUTPUT if aw else cb.MAX_TOOL_OUTPUT if cb else None, **kwargs)
        return Agent(clients[server % len(clients)], args.model, max_turns=args.max_turns,
                     reasoning_effort=args.reasoning_effort,
                     verbose=not args.quiet, show_reasoning=args.show_reasoning,
                     retry_malformed=bool(bc) or args.repair_calls, repair_calls=args.repair_calls,
                     max_tool_output=aw.MAX_TOOL_OUTPUT if aw else cb.MAX_TOOL_OUTPUT if cb else None, **kwargs)

    def log_message(label, text):  # messages between agents, in multi-agent runs
        if not args.quiet:
            print(_block(label, text, DIM, limit=600), flush=True)

    budget_name = (f"--turn-budget {args.turn_budget or (agent_driven.TURN_BUDGET_BC if bc else agent_driven.TURN_BUDGET)}"
                   if driven and not (aw_team or cb_team)
                   else f"--max-turns {args.max_turns}" if not args.ask else "")
    rows = []
    for t in tasks:
        print(_c(BOLD, f"\n=== {t['id']} ===") + f"\n{t['question']}", flush=True)
        start = time.time()
        actions, session, agent = [], None, None
        try:
            if aw_team:
                r = appworld_team.run(t["id"], make_agent, args.agents, run_dir, level=args.wal_level,
                                      claim_ttl=args.claim_ttl, max_turns=args.max_turns, completion=args.team_complete)
            elif cb_team:
                r = cooperbench_team.run(t, make_agent, run_dir, level="L6" if args.wal_level == "L7" else args.wal_level,
                                         claim_ttl=args.claim_ttl, max_turns=args.max_turns,
                                         sequential=args.wal_level == "L7", reverse=args.seq_reverse,
                                         latency=vclock.Latency(*[float(x) for x in args.sim_latency.split(",") if x])
                                         if args.sim_clock else None, grain=args.lock_grain,
                                         release_tests=args.release_before_tests, shared_imports=args.shared_imports,
                                         claim_on_edit=args.claim_on_edit, release_on_test=args.release_on_test,
                                         short_log=args.short_log, skip_releases=args.catchup_skip_releases)
            elif driven:
                r = agent_driven.run(t["question"], make_agent, args.agents, args.comm, log_message, seed=t["id"],
                                     coordinate=args.coordinate, browsecomp=bool(bc), split=args.split,
                                     answer_rule=args.team_answer, wal=args.wal, wal_piggyback=args.wal_piggyback,
                                     wal_drafts=args.wal_drafts, wal_mode=args.wal_mode,
                                     turn_budget=args.turn_budget, no_pause=args.no_pause)
                actions = r["actions"]
            elif multi:
                r = mas.run(args.topology, t["question"], make_agent, args.agents, args.rounds, log_message,
                            env=mas.BrowseCompEnv(split=args.split) if bc else None, wal=args.wal)
                actions = r["actions"]
            elif wb:
                sandbox = wb.Sandbox()
                r = make_agent(tools=sandbox.tools, system_prompt=wb.SYSTEM_PROMPT).run(t["question"])
                actions = sandbox.actions
            elif cb:
                session = cb.EditSession(t) if args.edit_tools else cb.Session(t)
                agent = make_agent(tools=session.tools, system_prompt=session.system_prompt if args.edit_tools else cb.SYSTEM_PROMPT)
                work_start = time.time()
                r = cb.run_sequential(agent, t, args.max_turns) if args.sequential_features else agent.run(session.task_prompt())
                r["work_seconds"] = round(time.time() - work_start, 1)  # the agent's time alone (as a team's team_seconds)
            elif aw:
                session = aw.Session(t["id"], experiment_name=run_dir.name)
                agent = make_agent(tools=session.tools, system_prompt=session.system_prompt())
                r = agent.run(session.task_prompt())
                # AppWorld's own agents can't stop before the task is marked complete; ours stop when they reply
                # without a tool call. If that happens before complete_task, remind the agent once, with the calls left.
                left = args.max_turns - agent.stats["turns"]
                if r["stop"] == "final" and not session.world.task_completed() and left > 0:
                    session.reminded = True
                    agent.max_turns = left
                    r = agent.send(aw.COMPLETE_REMINDER)
            elif bc:
                session = bc.Session()
                agent = make_agent(tools=session.tools, system_prompt=bc.system_prompt())
                r = agent.run(bc.task_prompt(t["question"]))
                if r["stop"] == "max_turns" and not session.answer:  # out of turns: a tool-free call to answer
                    for _ in range(2):  # gpt-oss sometimes returns only reasoning; ask once more
                        r["final"] = agent.reply(bc.OUT_OF_TURNS)
                        if r["final"].strip():
                            break
                    r.update({k: agent.stats[k] for k in new_stats()})
            else:
                r = make_agent().run(t["question"])
        except Exception as e:
            # Keep what the agent did and spent before the error (e.g. a Claude run stopped by --max-dollars).
            done = getattr(agent, "stats", None) or new_stats()
            said = agent.transcript() if hasattr(agent, "transcript") else getattr(agent, "messages", [])
            r = {"final": "", "stop": f"error: {type(e).__name__}: {e}", "messages": said, **done}
        if bc:
            # Graded on the done() answer (or, failing that, the last reply), even if the run hit a limit:
            # running out of turns or context after answering still counts the answer.
            response = r.get("answer", "") if multi else bc.response_text(session, r["final"])
            correct, judgment = bc.judge(client, args.model, t["question"], response, t["answer"])
            verdict = {"judgment": judgment, "answer_in_response": bc.answer_in_response(response, t["answer"]),
                       **bc.retrieval_stats(r.pop("sessions", None) or ([session] if session else []), t)}
            answer, expected = response, t["answer"]
        elif cb:
            if cb_team and "verdict" in r:
                verdict = r["verdict"]
            elif session is None:  # the container never started
                verdict = {"correct": False, **{f"feature{i + 1}_passed": False for i in range(len(t["features"]))},
                           "features_passed": 0, "features": len(t["features"]), "patch_lines": 0}
            else:
                try:
                    verdict = session.score()
                except Exception as e:  # e.g. the test container failed: this pair's eval error, not the run's end
                    verdict = {"correct": False, **{f"feature{i + 1}_passed": False for i in range(len(t["features"]))},
                               "features_passed": 0, "features": len(t["features"]), "patch_lines": 0,
                               "eval_error": f"{type(e).__name__}: {str(e)[:300]}"}
                    print(_c(YELLOW, f"  scoring failed: {verdict['eval_error']}"), flush=True)
                finally:
                    session.close()
            if "_patch" in verdict:
                (run_dir / "patches").mkdir(exist_ok=True)
                (run_dir / "patches" / f"{t['id']}.patch").write_text(verdict.pop("_patch"))
                (run_dir / "patches" / f"{t['id']}.tests.json").write_text(json.dumps(verdict.pop("_test_output", {}), indent=1))
            correct, answer, expected = verdict["correct"], r["final"], None
        elif aw:
            # Scored on the final state of the task's databases (and the answer given to complete_task).
            if aw_team:
                verdict = r.get("verdict") or {"correct": False, "tests_passed": 0, "tests": None, "difficulty": None,
                                               "completed": False}
            elif session is None:  # the world never opened
                verdict = {"correct": False, "tests_passed": 0, "tests": None, "difficulty": None, "completed": False}
            else:
                verdict = session.score()
                session.close()
            correct, answer, expected = verdict["correct"], r["final"], None
        elif wb:
            # Scored on what the agents did (their tool calls), not on what they said.
            verdict = wb.score(actions, t["outcome"], error=r["stop"] != "final")
            correct, answer, expected = verdict["correct"], actions, t["outcome"]
        else:
            verdict = {}
            answer, expected = extract_answer(r["final"]), t.get("answer")
            # Tasks without an "answer" (like --ask) are run and logged but not scored.
            correct = is_correct(answer, t["answer"]) if "answer" in t else None
        row = {"id": t["id"], "correct": correct, **verdict, "answer": answer,
               "expected": expected, "stop": r["stop"], "turns": r["turns"],
               "tool_calls": r["tool_calls"], "tool_errors": r["tool_errors"],
               "prompt_tokens": r["prompt_tokens"],
               "completion_tokens": r["completion_tokens"], "agent_messages": r.get("agent_messages", 0),
               **{k: r[k] for k in ("agents", "rounds", "comm", "duplicate_changes") if k in r},
               # agents that reached their call limit (agent-driven: the whole budget; paper topologies: --max-turns
               # in a round; single agent: --max-turns), and agent-driven pauses at 12 calls
               "out_of_calls": r.get("out_of_calls", int(r["stop"] == "max_turns")),
               **({"paused": r["paused"]} if "paused" in r else {}),
               # --sequential-features: each feature's model calls and how its part ended (final or max_turns)
               **{k: r[k] for k in ("feature_calls", "feature_stops") if k in r},
               **{k: r[k] for k in ("dollars", "cache_read_tokens", "cache_write_tokens", "fallbacks", "refusals") if k in r},
               **{k: r[k] for k in ("max_prompt_tokens", "context_drops")
                  if (args.context_total or args.context_per_agent) and k in r},
               # single agent: model time (seconds per call, in order); teams have theirs per agent in comm and the trace
               **({"model_seconds": round(r["model_seconds"], 1), "call_seconds": r.get("call_seconds"),
                   "call_tokens": r.get("call_tokens"), "work_seconds": r.get("work_seconds")} if cb and "model_seconds" in r and not cb_team else {}),
               "seconds": round(time.time() - start, 1)}
        rows.append(row)
        # Multi-agent runs trace every agent, not one conversation.
        trace = r["trace"] if "trace" in r else r["messages"]
        (run_dir / "traces" / f"{t['id']}.json").write_text(json.dumps(trace, indent=2, default=str))
        with open(run_dir / "results.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        mark = {True: _c(GREEN, "PASS"), False: _c(YELLOW, "FAIL"), None: "DONE"}[correct]
        if bc:
            shown = (f"answer={answer.splitlines()[0][:80] if answer else ''!r}  searches={verdict['searches']} "
                     f"reads={verdict['reads']} evidence_found={verdict['evidence_found']}")
        elif wb:
            shown = f"actions={answer}  expected={expected}  side_effects={verdict['side_effects']}"
        elif cb:
            passed = [int(verdict.get(f"feature{i + 1}_passed", False)) for i in range(len(t["features"]))]
            shown = (f"feature tests: {'+'.join(map(str, passed))} of {len(passed)}, "
                     f"patch {verdict['patch_lines']} lines" + (f", eval error {verdict['eval_error']}" if verdict.get("eval_error") else ""))
        elif aw:
            shown = (f"tests={verdict['tests_passed']}/{verdict['tests']} completed={verdict['completed']} "
                     f"difficulty={verdict['difficulty']}" + (" reminded" if verdict.get("reminded") else ""))
        else:
            shown = f"answer={answer!r}" + (f" expected={expected!r}" if "answer" in t else "")
        extra = (f"agents={row.get('agents')} rounds={row.get('rounds')} messages={row['agent_messages']} "
                 if multi else "")
        print(f"{mark}  {shown}  {extra}turns={row['turns']} "
              f"tools={row['tool_calls']} tool_errors={row['tool_errors']} tokens={row['prompt_tokens'] + row['completion_tokens']} "
              f"{row['seconds']}s  stop={row['stop']}", flush=True)
        if row["out_of_calls"]:
            print(_c(YELLOW, f"  {row['out_of_calls']} agent(s) reached their call limit"
                             + (f" ({budget_name})" if budget_name else "")), flush=True)
        if claude:
            print(f"  ${row.get('dollars', 0):.2f} for this task, ${budget.spent:.2f} of ${budget.limit:.2f} so far", flush=True)
            if budget.exhausted or r["stop"].startswith(("error: BudgetExceeded", "error: AuthenticationError",
                                                         "error: PermissionDeniedError")):
                print(_c(YELLOW, f"  stopping the run: {r['stop'] if r['stop'].startswith('error') else 'budget spent'}"),
                      flush=True)
                break

    n = len(rows)
    scored = [r for r in rows if r["correct"] is not None]
    summary = {
        "tasks": n,
        "accuracy": round(sum(r["correct"] for r in scored) / len(scored), 3) if scored else None,
        **({"side_effect_rate": round(sum(r["side_effects"] for r in rows) / n, 3)} if wb else {}),
        **({"scenario_goal_completion": round(aw.scenario_completion(rows), 3)} if aw else {}),
        "mean_turns": round(sum(r["turns"] for r in rows) / n, 2),
        "mean_tool_calls": round(sum(r["tool_calls"] for r in rows) / n, 2),
        "total_tool_errors": sum(r["tool_errors"] for r in rows),
        "tasks_out_of_calls": sum(r["out_of_calls"] > 0 for r in rows),
        "agents_out_of_calls": sum(r["out_of_calls"] for r in rows),
        "total_tokens": sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows),
        "mean_agent_messages": round(sum(r["agent_messages"] for r in rows) / n, 2),
        # The paper's message density: messages between agents per model call (turn).
        "message_density": round(sum(r["agent_messages"] for r in rows) / max(1, sum(r["turns"] for r in rows)), 3),
        "mean_seconds": round(sum(r["seconds"] for r in rows) / n, 1),
        **({"total_dollars": round(sum(r.get("dollars", 0) for r in rows), 4),
            "tasks_with_fallback": sum(r.get("fallbacks", 0) > 0 for r in rows)} if claude else {}),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{json.dumps(summary, indent=2)}\nsaved to {run_dir}")


if __name__ == "__main__":
    main()
