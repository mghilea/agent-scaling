"""How much of a CooperBench team agent's context the write-ahead log takes, and how much of that is about files the agent
never claimed or edited (team-vs-single runs ow01-ow05 by default).

    python analysis/cb_log_context.py [--kind agent-driven-none-L6-rc] [--tags ow01,...]

Per agent: the characters of log entries shown to it (lines '#<id> agent_<n> ...' in its tool outputs: wal_read, and the
entries shown with a refusal), against the characters of its whole conversation (≈ its final context); and the share of
those entries about files the agent itself never claimed or edited. Only numbers are printed."""
import glob, json, re, statistics as st, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
KIND, TAGS = arg("--kind", "agent-driven-none-L6-rc"), arg("--tags", "ow01,ow02,ow03,ow04,ow05").split(",")
SUBSET, CTX = arg("--subset", "flash"), "" if "--no-ctx" in sys.argv else "-ctx128k"
ENTRY = re.compile(r"^#\d+ (agent_\d+) .*$", re.M)
share, irrelevant_share, entries_tok, ctx_tok = [], [], [], []
for tag in TAGS:
    for d in glob.glob(str(ROOT / "runs" / f"*-{KIND}{CTX}-cooperbench-{SUBSET}-gpt-oss-120b-{tag}")):
        for l in (open(Path(d, "results.jsonl")) if Path(d, "results.jsonl").exists() else []):
            r = json.loads(l)
            tr = json.load(open(Path(d, "traces", f"{r['id']}.json")))
            mine = {}
            for e in tr["events"]:
                if e["kind"] == "edit": mine.setdefault(e["agent"], set()).add(e["file"])
                if e["kind"] == "wal_intend":
                    for c in e.get("claims") or []:
                        mine.setdefault(e["agent"], set()).add(str(c.get("target", "")).split("::")[0])
            for agent, msgs in tr["conversations"].items():
                total = sum(len(str(m.get("content") or "")) + len(str(m.get("reasoning") or "")) for m in msgs)
                lines = [m.group(0) for msg in msgs if msg.get("role") == "tool" for m in ENTRY.finditer(str(msg.get("content") or ""))]
                lines = [x for x in lines if not x.split()[1] == agent]  # teammates' entries only
                n = sum(len(x) for x in lines)
                files = mine.get(agent, set())
                irr = sum(len(x) for x in lines if files and not any(f in x for f in files))
                if total:
                    share.append(n / total); entries_tok.append(n / 3.5); ctx_tok.append(total / 3.5)
                    if n: irrelevant_share.append(irr / n)
print(f"{len(share)} agents ({KIND}, {SUBSET}, {', '.join(TAGS)}):")
print(f"  teammates' log entries in an agent's context: mean {st.mean(entries_tok):.0f} tokens (median {st.median(entries_tok):.0f}, max {max(entries_tok):.0f}),"
      f" {st.mean(share):.1%} of its context on average (max {max(share):.0%}); context ~{st.mean(ctx_tok)/1000:.0f}k tokens")
print(f"  of those entries, about files the agent never claimed or edited: {st.mean(irrelevant_share):.0%} on average")
