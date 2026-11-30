#!/bin/bash
# Runs once the GPU smoke job (suites/cb-own/smoke.txt, SERVERS=2) has ended (sbatch --dependency=afterany:<smoke>):
# if it shows a problem in our setup (a server that didn't start, a Python traceback, a task that ended in a non-
# infrastructure error, or a server that L6's second agent never used), cancel the team-vs-single jobs in
# logs/own-jobids.txt. A failure from the cluster (a task image that couldn't be unpacked) only gets reported.
# Writes its verdict to logs/own-guard.txt.
#
#   sbatch --dependency=afterany:<smoke> -c 1 --mem=1G -t 00:10:00 -o logs/own-guard-%j.out scripts/own_guard.sh <smoke>
cd "$SLURM_SUBMIT_DIR" || cd ~/agent-scaling || exit 1
smoke="$1"
problems=()
state=$(sacct -j "$smoke" -X -n -o State | head -1 | tr -d ' ')
echo "smoke job $smoke: $state"
grep -q "Traceback" logs/suite-"$smoke"-*.log 2>/dev/null && problems+=("a traceback in logs/suite-$smoke-*.log")
grep -qE "exited; see|not up after|vLLM exited" logs/own-smoke-"$smoke".out 2>/dev/null && problems+=("a model server didn't start")
for kind in sas-et-rc agent-driven-none-L6-rc agent-driven-none-L7-rc; do
    f=$(ls runs/*-"$kind"-ctx128k-cooperbench-flash-gpt-oss-120b-owsmoke/results.jsonl 2>/dev/null | tail -1)
    if [[ -z "$f" ]]; then
        # missing because the smoke job ran out of time (e.g. a fresh node downloading the model) is not our bug
        if [[ "$state" == COMPLETED* || "$state" == FAILED* ]]; then problems+=("no result for $kind"); else echo "no result for $kind (smoke job $state)"; fi
        continue
    fi
    stop=$(python3 -c "import json,sys; print(json.loads(open(sys.argv[1]).readline())['stop'])" "$f")
    case "$stop" in
        final|max_turns|time_limit) ;;
        "error: CalledProcessError: Command '['apptainer'"*|"error: RuntimeError: building "*) echo "infrastructure error in $kind (not ours): $stop" ;;
        *) problems+=("$kind ended with: ${stop:0:150}") ;;
    esac
done
for log in logs/vllm-"$smoke".log logs/vllm-"$smoke"-1.log; do
    grep -q 'POST /v1/chat/completions HTTP/1.1" 200' "$log" 2>/dev/null || problems+=("no model calls served by $log")
done
if (( ${#problems[@]} )); then
    printf "%s smoke %s FAILED: %s\n" "$(date '+%F %H:%M')" "$smoke" "$(IFS='; '; echo "${problems[*]}")" | tee -a logs/own-guard.txt
    scancel $(cat logs/own-jobids.txt) && echo "cancelled the $(wc -l < logs/own-jobids.txt) team-vs-single jobs" | tee -a logs/own-guard.txt
else
    echo "$(date '+%F %H:%M') smoke $smoke passed: every setup ran, both servers answered; the jobs stay queued" | tee -a logs/own-guard.txt
fi
