"""The enforcement ladder on CooperBench: gpt-oss-120b, single agent and teams at L0-L6 (2026-11-18 ladder), on flash
(50 feature pairs over 20 tasks, 2-agent teams) and flash3 (the same pairs plus a third feature, 3-agent teams), two
runs tagged fl01 and fl02 (each run's 50 tasks in 5 chunks of 10, merged by tag).

    python analysis/cb_ladder.py                    # prints the tables, writes analysis/cb_ladder.json
    python analysis/cb_ladder.py --subsets core --tags t2check     # other runs (here the 2026-11-17 2-agent check)
    python analysis/cb_ladder.py --ctx              # the equal-context ladder (runs cx01-cx10; writes cb_ladder_ctx.json)
    python analysis/cb_ladder.py --own              # team vs single, a model server per agent (runs ow01-ow05 on flash:
                                                    # single, L6, L7 = L6 taking turns; writes cb_own.json, cb_own_paired.json)

--ctx reads the runs made with --context-total 131072 (2026-11-24): one 131k-token window per setup, the single agent's
whole and split evenly among a team's agents, which drop their oldest tool outputs to stay within it; the single agent
also gets 100 calls per feature. Its extra columns: tool outputs dropped per task (drops), the share of agents that had
to drop any (trimmed), and the largest prompt in thousands of tokens (max_pk, the task's largest over its agents).

Per subset and setup, over the runs found so far (each over the pairs or triples it has finished):
- task runs that errored before the agents started (the task image couldn't be unpacked) are left out and counted
  (err); a later run of the same task and tag replaces them. Other errors (e.g. over the context window) count as failures
- solved: share of tasks with every feature's tests passing (mean over runs, and the spread across runs: sd);
  features: share of features passing
- per task: edits, edits interleaved with a teammate's on the same file (crossed), whole-file rewrites over a teammate's
  edit (overwrites), refusals by rule, wal_wait calls and seconds waited, refused edits never made (unmade at the end),
  team time, model calls, tokens
- agents that made no edit (share of team agents)
- solved with a 95% interval, and paired comparisons: setup A minus setup B on the tasks both ran, each task's solved
  rate averaged over its runs first, so task difficulty cancels; intervals bootstrap over tasks (10,000 resamples)
Only ids and numbers are read (CooperBench's dataset license is unknown).
"""
import glob
import json
import random
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# --scale: teams of 4 and 8 (big4, big8; runs sx01-sx05, 2026-12-02): single, L0, L6, L6fn, L6s, L7; a 131k window per
# agent (--context-per-agent: kinds end in -cpa128k); the concurrent teams on the simulated clock (-sim)
SCALE = "--scale" in sys.argv
# --cpl: the three coupling levels (cpl_heavy, cpl_medium, cpl_sep; runs cp01-cp05, 2026-12-07): single, L6, L6fnx
# (enforced function locks), L7, L1 (added by the user), L0 if run; the team-vs-single budget (--context-total 131072), concurrent teams on the clock
# --cplu: the medium level with an unequal budget, teams of 2, 4 and 6 (cpl_medium, cpl4_medium, cpl6_medium; runs
# cu01-cu05, user 2026-12-08): the same setups, but a 131k window and 100 calls per agent (-cpa128k; single: 100 calls per feature)
CPLU = "--cplu" in sys.argv
# --load: the load experiment (user, 2026-12-12; runs ld01-ld05): heavy, medium and separable at team sizes 2, 4 and 6
# (cpl_*, cpl4_*, cpl6_*), cplu's budget; single, single-seq, L0, L6 = L6lean (function locks, 60 s claims, shared
# imports, claim on edit, release on test, short log), L7 = the same taking turns
LOAD = "--load" in sys.argv
CPL = "--cpl" in sys.argv or CPLU
OWN = "--own" in sys.argv or SCALE or CPL or LOAD   # implies the context columns: those runs also split 131,072 tokens among a team's agents
CTX = "--ctx" in sys.argv or OWN
TAGS = (sys.argv[sys.argv.index("--tags") + 1].split(",") if "--tags" in sys.argv else
        [f"ld{i:02d}" for i in range(1, 6)] if LOAD else
        [f"sx{i:02d}" for i in range(1, 6)] if SCALE else [f"cu{i:02d}" for i in range(1, 6)] if CPLU else [f"cp{i:02d}" for i in range(1, 6)] if CPL else [f"ow{i:02d}" for i in range(1, 6)] if OWN else [f"cx{i:02d}" for i in range(1, 11)] if CTX else ["fl01", "fl02"])
# the 4/6/8-agent scaling runs: python analysis/cb_ladder.py --subsets big4,big6,big8 --tags bg01,bg02
SUBSETS = (sys.argv[sys.argv.index("--subsets") + 1].split(",") if "--subsets" in sys.argv else
           [f"cpl{n}_{load}" for n in ("", "4", "6") for load in ("heavy", "medium", "sep")] if LOAD else ["big4", "big8"] if SCALE
           else ["cpl_medium", "cpl4_medium", "cpl6_medium"] if CPLU else ["cpl_heavy", "cpl_medium", "cpl_sep"] if CPL
           else ["flash"] if OWN else ["flash", "flash3"])
# single-seq (user, 2026-12-11): the single agent given the features one at a time (--sequential-features)
SETUPS = {"single": "sas-et-rc", "single-seq": "sas-et-seq-rc", "L0": "agent-driven-none-rc",
          **{f"L{i}": f"agent-driven-none-L{i}-rc" for i in range(1, 8)}}
if OWN:
    SETUPS = {**{k: SETUPS[k] for k in ("single", "L6", "L7")}, "L6fn": "agent-driven-none-L6-fn-rc"}
if SCALE:
    SETUPS = {"single": "sas-et-rc", "single-seq": "sas-et-seq-rc", "L0": "agent-driven-none-rc", "L6": "agent-driven-none-L6-rc",
              "L6fn": "agent-driven-none-L6-fn-rc", "L6s": "agent-driven-none-L6s-rc", "L7": "agent-driven-none-L7-rc"}
if CPL:
    SETUPS = {"single": "sas-et-rc", "single-seq": "sas-et-seq-rc", "L0": "agent-driven-none-rc", "L1": "agent-driven-none-L1-rc",
              "L6": "agent-driven-none-L6-rc", "L6fnx": "agent-driven-none-L6-fnx-rc", "L7": "agent-driven-none-L7-rc"}
    # shorter claims (user, 2026-12-09; suites/cb-rel, and for the 2/4/6 sizes suites/cb-cplu2): 60 s claim lifetime,
    # release before tests, shared imports (setups without runs are skipped)
    SETUPS.update({"L6rel": "agent-driven-none-L6-ttl60-rel-rc", "L6fnxrel": "agent-driven-none-L6-fnx-ttl60-rel-imp-rc"})
    # fewer log tokens (user, 2026-12-11): L6fnxrel with claim on first edit, release when tests run, short log entries
    SETUPS["L6lean"] = "agent-driven-none-L6-fnx-ttl60-imp-coe-rot-slog-rc"
if LOAD:
    LEAN = "fnx-ttl60-imp-coe-rot-slog"
    SETUPS = {"single": "sas-et-rc", "single-seq": "sas-et-seq-rc", "L0": "agent-driven-none-rc",
              "L6": f"agent-driven-none-L6-{LEAN}-rc", "L7": f"agent-driven-none-L7-{LEAN}-rc",
              # added 2026-12-14 (user; suites/cb-load-l6fnxrel): the 2026-12-11 L6 arm
              "L6fnxrel": "agent-driven-none-L6-fnx-ttl60-rel-imp-rc",
              # added 2026-12-14 (user; suites/cb-load-l6srel): L6 with --catchup-skip-releases
              "L6srel": f"agent-driven-none-L6-{LEAN}-srel-rc"}
if CTX:
    SETUPS = {k: v + ("-cpa128k" if SCALE or CPLU or LOAD else "-ctx128k") for k, v in SETUPS.items()}
# --sim: the concurrent teams ran on the simulated clock (runs sc01-sc05 on sep/coup, 2026-12-02): their kinds end in
# -sim. Every setup's time is then on the dedicated-server scale: the clock's for those teams; for single and L7 (no
# concurrency) their working time with each model call's real duration replaced by its dedicated-server latency.
SIM = "--sim" in sys.argv or SCALE or CPL or LOAD
if SIM:
    SETUPS = {k: v + ("-sim" if k in ("L0", "L1", "L6", "L6fn", "L6fnx", "L6s", "L6rel", "L6fnxrel", "L6lean", "L6srel") else "") for k, v in SETUPS.items()}
sys.path.insert(0, str(ROOT))
import vclock  # noqa: E402


def dedicated(seconds, calls):
    """Working time with each call's real duration replaced by its dedicated-server latency. calls: {agent: (call
    seconds, call tokens)}; agents one at a time (single, L7)."""
    lat = vclock.Latency()
    real = sum(sum(cs) for cs, _ in calls.values())
    virtual = sum(lat(a, p, c) for a, (_, toks) in calls.items() for p, c in toks)
    return seconds - real + virtual
RULES = ["intent", "relevant_catchup", "read_before_post", "read_before_write", "no_conflict"]


def results(kind, subset, tag):
    rows = {}
    for d in sorted(glob.glob(str(ROOT / "runs" / f"*-{kind}-cooperbench-{subset}-gpt-oss-120b-{tag}"))):
        res = Path(d, "results.jsonl")
        for line in (open(res) if res.exists() else []):
            r = json.loads(line)
            # a later run of the same task replaces an earlier one, unless the later one errored and the earlier didn't
            if r["id"] not in rows or not infra_error(r):
                rows[r["id"]] = (Path(d), r)
    return list(rows.values())


INFRA = ("error: CalledProcessError: Command '['apptainer'", "error: RuntimeError: building ")  # the task image wasn't built


def infra_error(r):
    return str(r["stop"]).startswith(INFRA)


def ran(rows):
    """Task runs that ran: one that errored before the agents started (its task image couldn't be unpacked) is no
    result. Any other error (e.g. a model call over the context window) is the run's outcome and counts as a failure."""
    return [(d, r) for d, r in rows if not infra_error(r)]


def per_task(d, r):
    n = r.get("features") or 2
    s = {"solved": float(bool(r["correct"])), "features": (r.get("features_passed") or 0) / n,
         "calls": r["turns"], "tokens_k": (r["prompt_tokens"] + r["completion_tokens"]) / 1000, "seconds": r["seconds"]}
    c = r.get("comm")
    # time the agents worked (single: its run; team: first start to last stop; scoring excluded) and model time (summed
    # over agents); runs from before 2026-11-30 have neither for the single agent
    work = (c or {}).get("team_seconds") if c else r.get("work_seconds")
    model = sum((c or {}).get("model_seconds", {}).values()) if c else r.get("model_seconds")
    if work is not None:
        s["work_min"] = work / 60
        if SIM and not c and r.get("call_tokens"):  # single agent: put on the dedicated-server scale
            s["vwork_min"] = dedicated(work, {"agent": (r.get("call_seconds") or [], r["call_tokens"])}) / 60
    if model:
        s["model_min"] = model / 60
    if CTX:  # single agent: its own row; team: the comm's totals over agents
        src = c or r
        s.update({"drops": src.get("context_drops", 0), "max_pk": src.get("max_prompt_tokens", 0) / 1000})
    if not c:
        return s, ({"agents": 1, "trimmed": int(r.get("context_drops", 0) > 0)} if CTX else None)
    s.update({"edits": c.get("edits", 0), "crossed": c.get("crossed_edits", 0), "overwrites": c.get("overwrites", 0),
              "unmade_end": c.get("unmade_at_end", 0), "team_s": c.get("team_seconds", 0),
              **{f"ref_{k}": c.get(f"wal_refused_{k}", 0) for k in RULES}})
    tr = json.load(open(d / "traces" / f"{r['id']}.json"))
    ev = tr["events"]
    if SIM:  # teams on the clock: already dedicated-server time; L7: from its logged calls
        s["vwork_min"] = (c.get("team_seconds", 0) if c.get("sim_clock") else dedicated(
            c.get("team_seconds", 0), {a: (tr.get("call_seconds", {}).get(a, []), toks)
                                       for a, toks in (tr.get("call_tokens") or {}).items()})) / 60
    waits = [e for e in ev if e["kind"] == "wal_wait"]
    s.update({"waits": len(waits), "wait_s": sum(e["waited"] for e in waits)})
    writers = {e["agent"] for e in ev if e["kind"] == "edit" and e["ok"]}
    return s, {"agents": len(tr["features"]), "no_edit": len(tr["features"]) - len(writers),
               **({"trimmed": c.get("agents_trimmed", 0)} if CTX else {})}


out, by_task = {}, {}
for subset in SUBSETS:
    for name, kind in SETUPS.items():
        stats, agents, by_run, errored = [], Counter(), [], 0
        for tag in TAGS:
            rows = results(kind, subset, tag)
            errored += len(rows) - len(ran(rows))
            rows = ran(rows)
            if not rows:
                continue
            run = [per_task(d, r) for d, r in rows]
            for (d, r), (s, _) in zip(rows, run):
                by_task.setdefault((subset, name), {}).setdefault(r["id"], []).append(s["solved"])
            by_run.append(st.mean(s["solved"] for s, _ in run))
            stats += [s for s, _ in run]
            for _, a in run:
                agents.update(a or {})
        if not stats:
            continue
        mean = lambda k: round(st.mean(s[k] for s in stats if k in s), 3) if any(k in s for s in stats) else None  # noqa: E731
        row = {"runs": len(by_run), "tasks": len(stats), "errored": errored, "solved": mean("solved"),
               "solved_sd": round(st.stdev(by_run), 3) if len(by_run) > 1 else None, "features": mean("features"),
               "calls": mean("calls"), "tokens_k": round(mean("tokens_k")), "seconds": round(mean("seconds")),
               **({"work_min": round(mean("work_min"), 1), "work_min_median": round(st.median(s["work_min"] for s in stats if "work_min" in s), 1)}
                  if any("work_min" in s for s in stats) else {}),
               **({"model_min": round(mean("model_min"), 1)} if any("model_min" in s for s in stats) else {}),
               **({"vwork_min": round(mean("vwork_min"), 1), "vwork_min_median": round(st.median(s["vwork_min"] for s in stats if "vwork_min" in s), 1)}
                  if any("vwork_min" in s for s in stats) else {})}
        if CTX:
            row.update(drops=mean("drops"), max_pk=round(mean("max_pk"), 1),
                       trimmed=round(agents["trimmed"] / agents["agents"], 3) if agents["agents"] else None)
        if "no_edit" in agents:  # teams only
            row.update({k: mean(k) for k in ("edits", "crossed", "overwrites", "waits", "wait_s", "unmade_end", "team_s")},
                       **{f"ref_{k}": mean(f"ref_{k}") for k in RULES},
                       no_edit_agents=round(agents["no_edit"] / agents["agents"], 3))
        out[f"{subset} {name}"] = row



def boot(per_task_values, n=10000, seed=0):
    """Mean over tasks and its 95% interval, resampling tasks."""
    xs, rng = list(per_task_values), random.Random(seed)
    means = sorted(st.mean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return st.mean(xs), means[int(0.025 * n)], means[int(0.975 * n) - 1]


PAIRS = [("L0", "single"), ("L6", "single"), ("L5", "single"), ("L1", "L0"), ("L2", "L0"), ("L5", "L0"), ("L6", "L0"),
         ("L6", "L5"), ("L3", "L0"), ("L4", "L0"), ("L5", "L3"), ("L6", "L4"), ("L7", "single"), ("L6", "L7"), ("L6fn", "L6"), ("L6fn", "single"), ("L6fn", "L7"),
         ("L6s", "L6"), ("L6s", "single"), ("L6s", "L0"), ("L6fnx", "L6"), ("L6fnx", "single"), ("L6fnx", "L7"),
         ("L6", "L1"), ("L1", "single"), ("L1", "L7"),
         ("L6rel", "L6"), ("L6fnxrel", "L6fnx"), ("L6fnxrel", "L6rel"), ("L6rel", "L1"), ("L6fnxrel", "L1"), ("L6rel", "single"),
         ("L6fnxrel", "single"), ("L6fnxrel", "L7"),
         ("single-seq", "single"), ("L6", "single-seq"), ("L6fnx", "single-seq"), ("L6fnxrel", "single-seq"), ("L7", "single-seq"),
         ("L6lean", "L6fnxrel"), ("L6lean", "single"), ("L6lean", "single-seq"), ("L6lean", "L7"),
         ("L0", "single-seq"), ("L7", "L0"), ("L6", "L6fnxrel"), ("L6fnxrel", "L0"),
         ("L6srel", "L6"), ("L6srel", "L6fnxrel"), ("L6srel", "L7"), ("L6srel", "L0"), ("L6srel", "single"),
         ("L6srel", "single-seq")]
paired = {}
for (subset, name), tasks in by_task.items():
    out[f"{subset} {name}"]["solved_ci"] = [round(v, 3) for v in boot(st.mean(v) for v in tasks.values())[1:]]
for subset in SUBSETS:
    for a, b in PAIRS:
        A, B = by_task.get((subset, a)), by_task.get((subset, b))
        if not A or not B:
            continue
        ids = sorted(set(A) & set(B))
        m, lo, hi = boot(st.mean(A[i]) - st.mean(B[i]) for i in ids)
        paired[f"{subset} {a}-{b}"] = {"tasks": len(ids), "diff": round(m, 3), "lo": round(lo, 3), "hi": round(hi, 3)}

if "--tags" not in sys.argv and "--subsets" not in sys.argv:
    name, pname = (("cb_load", "cb_load_paired") if LOAD else ("cb_cplu", "cb_cplu_paired") if CPLU else ("cb_cpl", "cb_cpl_paired") if CPL else ("cb_own", "cb_own_paired") if OWN else ("cb_ladder_ctx", "cb_ladder_paired_ctx") if CTX else
                   ("cb_ladder", "cb_ladder_paired"))
    (ROOT / "analysis" / f"{name}.json").write_text(json.dumps(out, indent=1))
    (ROOT / "analysis" / f"{pname}.json").write_text(json.dumps(paired, indent=1))
cols = ["runs", "tasks", "errored", "solved", "solved_sd", "features", "edits", "crossed", "overwrites", "no_edit_agents",
        *(f"ref_{k}" for k in RULES), "waits", "wait_s", "unmade_end", "team_s", "calls", "tokens_k",
        *(["drops", "trimmed", "max_pk"] if CTX else []), *(["work_min", "work_min_median", "model_min"] if OWN else []), *(["vwork_min", "vwork_min_median"] if SIM else [])]
short = {"errored": "err", "solved_sd": "sd", "features": "feats", "overwrites": "overwr", "no_edit_agents": "no_edit",
         "ref_intent": "r_int", "ref_relevant_catchup": "r_rel", "ref_read_before_post": "r_post",
         "ref_read_before_write": "r_write", "ref_no_conflict": "r_confl", "unmade_end": "unmade", "tokens_k": "tok_k",
         "work_min": "work_m", "work_min_median": "work_md", "model_min": "model_m", "vwork_min": "ded_m",
         "vwork_min_median": "ded_md"}
print(f"gpt-oss-120b, CooperBench {' and '.join(SUBSETS)} (pairs: 2-agent teams; triples: 3-agent teams); per task unless noted")
print(f"{'':13s}" + "".join(f"{short.get(c, c):>8s}" for c in cols))
for name, row in out.items():
    print(f"{name:13s}" + "".join(f"{'' if row.get(c) is None else row[c]:>8}" for c in cols))
print("\nsolved, 95% interval over tasks:  " + "  ".join(f"{k} {v['solved']:.0%} [{v['solved_ci'][0]:.0%}, {v['solved_ci'][1]:.0%}]"
                                                    for k, v in out.items()))
print("paired (A - B on the same tasks), solved, points with 95% interval:")
for k, v in paired.items():
    print(f"  {k:20s} {v['diff'] * 100:+6.1f}  [{v['lo'] * 100:+6.1f}, {v['hi'] * 100:+6.1f}]  over {v['tasks']} tasks"
          + ("  *" if v["lo"] > 0 or v["hi"] < 0 else ""))
