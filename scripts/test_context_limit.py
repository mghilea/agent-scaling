"""Offline test of agent.Agent's context limit (agent.py --context-total) and call timing, against a stub OpenAI server.

    $COOPERBENCH_PYTHON scripts/test_context_limit.py

The stub counts prompt tokens as characters / 3 (tool schemas included) and rejects a request whose prompt plus max_tokens
exceeds its limit, as vLLM does. Its model calls a tool returning 9,000 characters fifteen times, then answers. With a
20,000-token limit the agent must drop old tool outputs (keeping the system prompt, the task and the latest outputs),
never be rejected, and record each call's duration.
"""
import json
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from openai import OpenAI  # noqa: E402
import agent  # noqa: E402

LIMIT = 20000
seen = {"n": 0, "max_prompt": 0, "rejected": 0}


def chars(m):
    n = len(str(m.get("content") or "")) + len(str(m.get("reasoning") or ""))
    for tc in m.get("tool_calls") or []:
        n += len(str(tc["function"].get("arguments") or "")) + 20
    return n + 12


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send(200, seen if self.path.endswith("/stats") else
                   {"object": "list", "data": [{"id": "stub", "object": "model", "created": 0, "owned_by": "x"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        p = int(sum(chars(m) for m in req["messages"]) / 3 + len(json.dumps(req.get("tools") or [])) / 3)
        mx = req.get("max_tokens") or 0
        if p + mx > LIMIT:
            seen["rejected"] += 1
            return self._send(400, {"object": "error", "type": "BadRequestError", "code": 400,
                                    "message": f"This model's maximum context length is {LIMIT} tokens. However, you requested {p + mx} tokens."})
        seen["n"] += 1
        seen["max_prompt"] = max(seen["max_prompt"], p)
        call = seen["n"] <= 15
        msg = ({"role": "assistant", "content": None, "tool_calls": [{"id": f"c{seen['n']}", "type": "function",
                                                                      "function": {"name": "big", "arguments": "{}"}}]}
               if call else {"role": "assistant", "content": "done"})
        self._send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": "stub",
                         "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if call else "stop"}],
                         "usage": {"prompt_tokens": p, "completion_tokens": 20, "total_tokens": p + 20}})


server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_address[1]}"
tools = {"big": (lambda: "x" * 9000, {"type": "function", "function": {"name": "big", "description": "big output",
                                                                        "parameters": {"type": "object", "properties": {}}}})}
a = agent.Agent(OpenAI(base_url=url + "/v1", api_key="x"), "stub", tools=tools, system_prompt="sys", max_turns=30,
                verbose=False, context_limit=LIMIT)
r = a.run("task")
st = json.load(urllib.request.urlopen(url + "/stats"))
kept = [m for m in a.messages if m.get("role") == "tool" and m.get("content") != agent.CONTEXT_DROPPED]
print(f"stop {r['stop']}, calls {r['turns']}, outputs dropped {r['context_drops']}, kept {len(kept)}, "
      f"largest prompt {st['max_prompt']} of {LIMIT}, rejected {st['rejected']}, model seconds {r['model_seconds']:.2f}")
assert r["stop"] == "final" and r["context_drops"] > 0 and st["rejected"] == 0 and st["max_prompt"] <= LIMIT
assert a.messages[0]["content"] == "sys" and a.messages[1]["content"] == "task", "the system prompt and task stay"
assert len(kept) >= agent.CONTEXT_KEEP_RECENT
assert len(r["call_seconds"]) == r["turns"] and r["model_seconds"] > 0
assert len(r["call_tokens"]) == r["turns"] and all(p > 0 and c == 20 for p, c in r["call_tokens"])
print("context limit test passed")
server.shutdown()
