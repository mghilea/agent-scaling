"""Fit the simulated clock's latency model (vclock.Latency) on calls made with a model server per agent.

    python analysis/fit_latency.py [--tags ow01,ow02,...]

Reads every model call's duration and tokens (call_seconds, call_tokens) from the team-vs-single runs, where each agent
had a server of its own (single-agent rows; team traces, one list per agent), and fits by least squares

    seconds = c0 + new_prompt_tokens / prefill + completion_tokens / decode

where new_prompt_tokens is what the prompt added since the agent's previous call (the rest is in vLLM's prefix cache).
Prints the parameters for agent.py --sim-latency c0,prefill,decode and how well they predict (median error, R^2).
Only numbers are read.
"""
import glob
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAGS = sys.argv[sys.argv.index("--tags") + 1].split(",") if "--tags" in sys.argv else [f"ow{i:02d}" for i in range(1, 6)]
rows = []   # (new prompt tokens, completion tokens, seconds, setup)


def add(seconds, tokens, setup):
    prev = 0
    for s, (p, c) in zip(seconds or [], tokens or []):
        rows.append((max(0, p - prev), c, s, setup))
        prev = p


for tag in TAGS:
    for d in glob.glob(str(ROOT / "runs" / f"*-cooperbench-flash-gpt-oss-120b-{tag}")):
        setup = "single" if "-sas-" in d else "L7" if "-L7-" in d else "L6" if "-L6-" in d else "other"
        res = Path(d) / "results.jsonl"
        for line in (open(res) if res.exists() else []):
            r = json.loads(line)
            if r.get("call_tokens"):
                add(r.get("call_seconds"), r["call_tokens"], setup)
            elif r.get("comm"):
                tr = Path(d) / "traces" / f"{r['id']}.json"
                t = json.load(open(tr)) if tr.exists() else {}
                for a, toks in (t.get("call_tokens") or {}).items():
                    add(t["call_seconds"][a], toks, setup)
if len(rows) < 50:
    sys.exit(f"only {len(rows)} calls with tokens logged so far (runs {', '.join(TAGS)})")
X = [[1.0, n, c] for n, c, _, _ in rows]
y = [s for _, _, s, _ in rows]
# least squares through the normal equations (3 unknowns), Gaussian elimination with partial pivoting
A = [[sum(x[i] * x[j] for x in X) for j in range(3)] + [sum(x[i] * v for x, v in zip(X, y))] for i in range(3)]
for i in range(3):
    k = max(range(i, 3), key=lambda r: abs(A[r][i]))
    A[i], A[k] = A[k], A[i]
    for r in range(3):
        if r != i:
            f = A[r][i] / A[i][i]
            A[r] = [u - f * w for u, w in zip(A[r], A[i])]
c0, a, b = (A[i][3] / A[i][i] for i in range(3))
pred = [c0 + a * x[1] + b * x[2] for x in X]
mean = sum(y) / len(y)
r2 = 1 - sum((v - q) ** 2 for v, q in zip(y, pred)) / sum((v - mean) ** 2 for v in y)
err = [abs(v - q) for v, q in zip(y, pred)]
print(f"{len(rows)} calls ({', '.join(f'{k} {sum(r[3] == k for r in rows)}' for k in ('single', 'L6', 'L7'))})")
print(f"seconds = {c0:.2f} + new prompt / {1 / a if a > 0 else float('inf'):.0f} + completion / {1 / b if b > 0 else float('inf'):.1f}"
      f"   (R^2 {r2:.2f}, median |error| {st.median(err):.2f} s, median call {st.median(y):.2f} s)")
for setup in ("single", "L6", "L7"):
    idx = [i for i, r in enumerate(rows) if r[3] == setup]
    if idx:
        print(f"  {setup:6s} median call {st.median(y[i] for i in idx):.2f} s, predicted {st.median(pred[i] for i in idx):.2f} s")
print(f"--sim-latency {c0:.2f},{1 / a if a > 0 else 1e9:.0f},{1 / b if b > 0 else 1e9:.1f}")
