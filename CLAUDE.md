# agent-scaling

Multi-agent harness inspired by "Towards a Science of Scaling Agent Systems" (arXiv 2512.08296):
single, independent, centralized, decentralized and hybrid topologies, compared with the paper's
metrics (turns, tokens/overhead, message density, redundancy, error amplification).
Current stage: single agent (`agent.py`) plus the paper's four multi-agent topologies (`mas.py`,
`agent.py --topology independent|centralized|decentralized|hybrid`, WorkBench only), following the
authors' released code (github.com/ybkim95/agent-scaling). Our own extension, `agent_driven.py`
(`--topology agent-driven --comm all|text|a2a|shared|none [--coordinate] [--wal]`), drops the fixed rounds:
peers share one workspace and choose whether and how to communicate. `--wal` (`wal.py`) adds a write-ahead
log to any multi-agent WorkBench team: agents must read it and post their intent before each change (in the paper's
topologies each worker still changes only its own private copy; the log shows it what the others are doing). `compare.py` tabulates runs with the
paper's metrics; `show_trace.py` prints a task's trace as a timeline; `trace_viz.py` builds an animated
HTML replay of one task across runs. Toy tasks in `tasks.jsonl`, outputs in `runs/`.
Benchmark: WorkBench (`workbench.py`, `agent.py --benchmark workbench --limit N`), one of the
paper's six; its repo is cloned by `setup.sh` into `/scratch/$USER/WorkBench` and scored with its own
state-based evaluator (accuracy plus side-effect rate).
Second benchmark, in progress: BrowseComp-Plus (`browsecomp.py`, `agent.py --benchmark browsecomp`, with every
topology: `mas.py` BrowseCompEnv, and agent-driven teams that share one answer slot where the last submission counts): the paper's 100 questions over a fixed 100K-document collection, dense search with the paper's
Qwen3-Embedding-4B index, graded by the local model with the paper's grader prompt. `BROWSECOMP=1` before
`source setup.sh` (or `sbatch --export=ALL,BROWSECOMP=1 run.sbatch ...`) downloads it into `/scratch/$USER/browsecomp`
and serves the query embedder as a second vLLM on PORT+1; `browsecomp_check.py` checks search. The decrypted
questions must never leave `/scratch`: not in git, not on artifact pages.
Third benchmark, started 2026-11-11: AppWorld (`appworld_bench.py`, `agent.py --benchmark appworld --dataset dev|test_normal|test_challenge`,
single agent so far): 9 apps driven by Python code through 457 APIs, scored by AppWorld's own state-based tests. It runs in its own
venv (`$APPWORLD_PYTHON`, built by `APPWORLD=1 source setup.sh`; `run.sbatch` does this for `--benchmark appworld`), with data in
`/scratch/$USER/appworld`. Its license requires encrypted redistribution, so task contents stay out of git and off artifact pages.
AppWorld teams (`appworld_team.py`, `--topology agent-driven --comm none --agents N`): one shared world, a shell per agent, code run
one cell at a time on the main thread; the task ends once every agent has called complete_task or stopped (`--team-complete all`,
the default since 2026-11-17; `first`, the first call ends it, for earlier runs). `--wal-level L1..L6` adds the second-version write-ahead log (`wal2.py`: claims {app, api, target}, a JSON-lines file per task).
The ladder (user, 2026-11-18): L0 no log; L1 nothing enforced; L2 intent required; L3 + catch-up on relevant entries only (others
only via wal_read); L4 + catch-up on all entries; L5 = L3 + open-claim conflicts refused; L6 = L4 + the same; no piggybacking.
Runs before 2026-11-18 named L3 are this L4; L4v0/L4v0-strict are the lad02-lad06 L4s; `wal.py`/`--wal` is the
first version, WorkBench only, kept unchanged so earlier runs stay reproducible. No more WorkBench work (user, 2026-11-11).
Fourth benchmark, started 2026-11-16: CooperBench (github.com/cooperbench/CooperBench, pinned; two coding agents on one repo).
It assumes Docker, which Neuronic lacks: `cooperbench/apptainer.patch` adds an Apptainer backend, `COOPERBENCH=1 source setup.sh`
installs it under /scratch, and `sbatch cooperbench.sbatch <cooperbench run args>` runs it on gpt-oss-20b through vLLM. Its dataset
license is unknown: keep task contents out of git and off artifact pages.
Our harness on CooperBench (`cooperbench_bench.py`, `agent.py --benchmark cooperbench --subset core [--edit-tools]`) and teams
(`cooperbench_team.py`, `--topology agent-driven --comm none [--wal-level L1-L6]`): one agent per feature on one shared repository;
with edit tools bash is read-only and files change only through write_file/replace_in_file/delete_file, which the log gates with
file-level claims (`wal_intend(plan, files)`). Claim options (user, 2026-12-09), each its own switch: `--claim-ttl S` (default
600 s without an edit), `--release-before-tests` (a `wal_release` tool; test commands refused while the agent holds claims),
`--shared-imports` (function locks: imports are `path::<imports>`, claimable by several agents at once).
Fewer log tokens (user, 2026-12-11), each its own switch: `--claim-on-edit` (-coe: an edit claims what it changes, logged as an
intent, unless a teammate holds it; wal_intend optional), `--release-on-test` (-rot: a test command releases the agent's claims,
replacing `--release-before-tests`), `--short-log` (-slog: compact entries, an agent's releases in a row on one line). With all
three on top of L6fnxrel (minus `--release-before-tests`) the arm is L6lean. Old entries stay in the context (prefix cache).
`--catchup-skip-releases` (-srel; user, 2026-12-14): at L4/L6/L7, unread releases don't refuse an intent or an edit (they
are shown at the agent's next read); with `--release-on-test` every test run's releases, the agent's own included, refused
its next edit.
The L6 arm from 2026-12-12 on (user): L6lean, `--wal-level L6 --lock-grain function-only --claim-ttl 60 --shared-imports
--claim-on-edit --release-on-test --short-log`, called L6 in new suites and tables (L6lean in experiments that also have an older
L6, as in `scripts/cb_make_cplu3_suites.py`). On 2026-12-11 it was L6fnxrel (`--wal-level L6 --lock-grain function-only
--claim-ttl 60 --release-before-tests --shared-imports`: suites/cb-rel, cb-cplu2). Code defaults stay as they were, so earlier
runs remain reproducible; new suites must pass these switches.
`--sequential-features` (user, 2026-12-11; single-seq in tables, -seq in run names): the single agent gets the features one at a
time in one conversation, each with an equal share of `--max-turns`, instead of all at once.
Load experiment (user, 2026-12-12; `scripts/cb_make_load_suites.py`, suites/cb-load, runs ld01-ld05, `analysis/cb_ladder.py
--load`): heavy, medium and separable features at team sizes 2, 4, 6 (subsets cpl{,4,6}_{heavy,medium,sep}; heavy and
separable groups matched to the medium ones by `scripts/cb_make_load_groups.py`; medium groups of 8 don't exist), setups
single, single-seq, L0, L6 (L6lean) and L7 (the same L6 taking turns), with cb-cplu's budget (a 131k window and 100 calls
per agent; single: 100 calls per feature). L6fnxrel and L6srel (L6 with `--catchup-skip-releases`) added on the
same grid (user, 2026-12-14; `--add L6fnxrel`, `--add L6srel`: suites/cb-load-l6fnxrel, cb-load-l6srel).

## Cluster: Princeton CS Neuronic (Slurm)
- Nodes: 8x NVIDIA L40 (46 GB each, PCIe, no NVLink), 512 GB RAM, 3.5 TB local SSD at `/scratch`,
  10 Gbps Ethernet (no InfiniBand, so never shard a model across nodes).
- Home is only 16 GB: keep code there; put the venv, HF cache and model weights in `/scratch/$USER`
  (local to one node, may be wiped between jobs).
- Compute nodes have internet access. Interactive jobs (`salloc`) are capped at 2 hours.
- Never run GPU or heavy work on the login node (`neuronic`). Do installs and downloads inside a job.

## Workflow
- Code lives in the private repo github.com/mghilea/agent-scaling. It's edited both on the Mac and
  on the cluster (the cluster clone pushes with a read-write deploy key scoped to this repo).
  `git pull` before starting work, commit in small steps, and push when a change works, so the
  other machine doesn't diverge. `runs/` and `logs/` contents are not in git.
- Real runs go through Slurm: `sbatch run.sbatch [20b|120b] [agent.py args]`, submitted from
  `~/agent-scaling`. Interactive `salloc` is for setup and debugging.

## Model serving
- After `salloc`, run `source ~/agent-scaling/setup.sh [20b|120b]`: it sets env vars, installs uv/vLLM
  and downloads weights into `/scratch/$USER` if missing, and starts vLLM. Re-sourcing is safe.
- The cluster shell has `noclobber` set: use `>|` to overwrite files in shell redirects.
- vLLM on the compute node, OpenAI-compatible API at `localhost:8000`.
- gpt-oss-20b on 1 GPU for development; gpt-oss-120b with `--tensor-parallel-size 2` as the main model.
- Tool calling needs `--enable-auto-tool-choice --tool-call-parser openai` on `vllm serve`.
