#!/bin/bash
# Batch job: start vLLM once, then run several agent.py configurations against it at the same time.
# Submit from ~/agent-scaling, with a suite file holding one agent.py argument list per line:
#
#   sbatch suite.sbatch 20b suites/hard-a.txt
#   sbatch suite.sbatch 20b suites/hard-a.txt --tag rep03   # extra args go to every line
#
# Each job serves vLLM on its own port, so several suite jobs can share a node.
# Each line gets its own log, logs/suite-<jobid>-<n>.log; this job's own log is logs/suite-<jobid>.out.
#SBATCH --job-name=suite
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR" || exit 1
echo "job $SLURM_JOB_ID on $(hostname -s), commit $(git rev-parse --short HEAD), started $(date)"
size="${1:-20b}"
suite="$2"
[[ -f "$suite" ]] || { echo "no suite file: $suite" >&2; exit 1; }
extra=("${@:3}")
export PORT=$((20000 + SLURM_JOB_ID % 10000 * 2))  # even, so PORT+1 (BrowseComp's embedder) is never another job's PORT
# ...unless something on the node already holds it: then the next even port whose pair is free (as in run.sbatch)
_port_free() { python3 -c "import socket,sys; s=socket.socket(); s.bind(('', int(sys.argv[1])))" "$1" 2>/dev/null; }
until _port_free "$PORT" && _port_free $((PORT + 1)); do PORT=$((PORT + 2)); done

export VLLM_LOG="$SLURM_SUBMIT_DIR/logs/vllm-$SLURM_JOB_ID.log"
# AppWorld lines run with AppWorld's own Python (its dependencies clash with vLLM's), set up by setup.sh with APPWORLD=1.
if grep -v "^#" "$suite" | grep -q -- "--benchmark appworld"; then export APPWORLD=1; fi
if grep -v "^#" "$suite" | grep -q -- "--benchmark cooperbench"; then export COOPERBENCH=1; fi
# SERVERS=N (sbatch --export=ALL,SERVERS=N ...): N model servers, each on its own share of the job's GPUs (2 each for 120b
# on 4 GPUs with N=2), on ports PORT, PORT+2, ...; every line gets them all as --base-urls, so a CooperBench team's i-th
# agent has the i-th server to itself (one line per job keeps it that way).
servers="${SERVERS:-1}"
ports=("$PORT")
p=$((PORT + 2))
while (( ${#ports[@]} < servers )); do
    if _port_free "$p" && _port_free $((p + 1)); then ports+=("$p"); fi
    p=$((p + 2))
done
if (( servers > 1 )); then
    IFS=, read -ra gpu_ids <<< "$CUDA_VISIBLE_DEVICES"
    per=$(( ${#gpu_ids[@]} / servers ))
    (( per >= 1 )) || { echo "SERVERS=$servers needs at least $servers GPUs (has: $CUDA_VISIBLE_DEVICES)" >&2; exit 1; }
    gpus_of() { local IFS=,; echo "${gpu_ids[*]:$(( $1 * per )):$per}"; }
    all_gpus="$CUDA_VISIBLE_DEVICES"
    export TP="$per"
    # One after another: two servers starting at once on a node can hang (2026-11-30, neu306: the second stalled after
    # loading the shared compile cache). Server 0 through setup.sh's own wait; each further one is started once the
    # previous answers, and restarted once (its whole process tree) if it isn't up in 15 minutes.
    export CUDA_VISIBLE_DEVICES="$(gpus_of 0)"
    echo "server 0: GPUs $CUDA_VISIBLE_DEVICES, port ${ports[0]}"
    source ./setup.sh "$size" || exit 1
    kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "$c"; done; kill -9 "$1" 2>/dev/null; }
    for ((k = 1; k < servers; k++)); do
        log="$SLURM_SUBMIT_DIR/logs/vllm-$SLURM_JOB_ID-$k.log"
        up=""
        for attempt in 1 2; do
            echo "server $k: GPUs $(gpus_of "$k"), port ${ports[$k]} (attempt $attempt)"
            ( export CUDA_VISIBLE_DEVICES="$(gpus_of "$k")" PORT="${ports[$k]}" VLLM_LOG="$log" VLLM_NOWAIT=1
              source ./setup.sh "$size" >/dev/null ) || exit 1
            start=$SECONDS
            until curl -sf "localhost:${ports[$k]}/health" >/dev/null; do
                pgrep -u "$USER" -f "vllm serve .*--port ${ports[$k]}( |$)" >/dev/null || break
                (( SECONDS - start > 900 )) && break
                sleep 5
            done
            if curl -sf "localhost:${ports[$k]}/health" >/dev/null; then up=1; echo "server $k ready ($(( SECONDS - start ))s)"; break; fi
            echo "server $k not up after $(( SECONDS - start ))s: stopping it" >&2
            for pid in $(pgrep -u "$USER" -f "vllm serve .*--port ${ports[$k]}( |$)"); do kill_tree "$pid"; done
            mv "$log" "$log.attempt$attempt" 2>/dev/null
            sleep 30
        done
        [[ -n "$up" ]] || { echo "server $k did not start in two attempts; see $log.attempt*" >&2; exit 1; }
    done
    export CUDA_VISIBLE_DEVICES="$all_gpus"
    unset TP
else
    source ./setup.sh "$size" || exit 1
fi
base_urls=$(printf "http://localhost:%s/v1," "${ports[@]}")
base_urls="${base_urls%,}"

n=0
pids=()
while IFS= read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    n=$((n + 1))
    echo "[$n] agent.py $line ${extra[*]}"
    # each line is an argument list
    py=python
    [[ " $line " == *" --benchmark appworld "* ]] && py="$APPWORLD_PYTHON"
    [[ " $line " == *" --benchmark cooperbench "* ]] && py="$COOPERBENCH_PYTHON"
    # shellcheck disable=SC2086
    "$py" agent.py $line "${extra[@]}" --base-url "http://localhost:$PORT/v1" --base-urls "$base_urls" --quiet \
        >| "logs/suite-$SLURM_JOB_ID-$n.log" 2>&1 &
    pids+=($!)
    sleep 5
done < "$suite"
# Wait for the agent runs only: a bare `wait` would also wait for the vLLM server that
# setup.sh started in the background, holding the GPU until the time limit.
wait "${pids[@]}"
echo "finished $(date)"
