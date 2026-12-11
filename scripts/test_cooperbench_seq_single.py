"""Offline test of the single agent given the features one at a time (agent.py --sequential-features; user, 2026-12-11):
cooperbench_bench.run_sequential with agent.Agent against a stub OpenAI server.

    $COOPERBENCH_PYTHON scripts/test_cooperbench_seq_single.py

A three-feature task and a budget of 30 calls, so 10 per feature. The stub's model calls a tool 3 times on feature 1 and
then answers; never answers on feature 2 (so that part stops at its 10 calls); calls 2 times on feature 3, then answers.
Checks: the features arrive in order, one user message each, in one conversation (the system prompt once, the first
feature as the task); feature_calls [4, 10, 3], feature_stops [final, max_turns, final], out_of_calls 1; the counts and
call times cover the whole conversation; the agent's max_turns is restored.
"""
import json
import sys
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from openai import OpenAI  # noqa: E402
import agent  # noqa: E402
import cooperbench_bench as cb  # noqa: E402

PLAN = {1: 3, 2: None, 3: 2}  # feature -> tool calls before answering (None: never answers)
calls = Counter()


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"object": "list", "data": [{"id": "stub", "object": "model", "created": 0, "owned_by": "x"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        feature = sum(m["role"] == "user" for m in req["messages"])  # one user message per feature so far
        calls[feature] += 1
        n = PLAN[feature]
        call = n is None or calls[feature] <= n
        msg = ({"role": "assistant", "content": None, "tool_calls": [{"id": f"c{feature}-{calls[feature]}", "type": "function",
                                                                      "function": {"name": "look", "arguments": "{}"}}]}
               if call else {"role": "assistant", "content": f"feature {feature} done"})
        self._send({"id": "x", "object": "chat.completion", "created": 0, "model": "stub",
                    "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if call else "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}})


server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_address[1]}"
tools = {"look": (lambda: "ok", {"type": "function", "function": {"name": "look", "description": "look",
                                                                  "parameters": {"type": "object", "properties": {}}}})}
cb.feature_text = lambda task, i: f"## Feature {task['features'][i]}\n\nDo thing {i + 1}."  # no dataset needed
task = {"features": [11, 22, 33]}
a = agent.Agent(OpenAI(base_url=url + "/v1", api_key="x"), "stub", tools=tools, system_prompt="sys", max_turns=30,
                verbose=False)
r = cb.run_sequential(a, task, 30)

users = [m["content"] for m in a.messages if m["role"] == "user"]
print(f"feature calls {r['feature_calls']}, stops {r['feature_stops']}, out of calls {r['out_of_calls']}, "
      f"turns {r['turns']}, tool calls {r['tool_calls']}, call times {len(r['call_seconds'])}")
assert r["feature_calls"] == [4, 10, 3], r["feature_calls"]
assert r["feature_stops"] == ["final", "max_turns", "final"], r["feature_stops"]
assert r["out_of_calls"] == 1 and r["stop"] == "final"
assert r["turns"] == 17 and r["tool_calls"] == 3 + 10 + 2
assert len(r["call_seconds"]) == 17 and len(r["call_tokens"]) == 17
assert r["prompt_tokens"] == 1700 and r["completion_tokens"] == 170
assert [m["role"] for m in a.messages].count("system") == 1 and a.messages[0]["content"] == "sys"
assert len(users) == 3 and a.messages[1]["content"] == users[0]
assert "feature 1 of 3" in users[0] and "## Feature 11" in users[0] and "Feature 22" not in users[0]
assert "feature 2 of 3" in users[1] and "## Feature 22" in users[1] and "you will get the next one" in users[1]
assert "feature 3 of 3" in users[2] and "## Feature 33" in users[2] and "you will get the next one" not in users[2]
assert r["messages"] is a.messages and a.max_turns == 30
print("sequential features test passed")
server.shutdown()
