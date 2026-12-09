#!/bin/bash
# Submit the "do teams beat the single agent?" jobs written by scripts/cb_make_own_suites.py, in jobs.tsv order (run by
# run, so a partial set is whole runs). Job ids go to logs/cooperbench-jobids.txt and logs/own-jobids.txt.
#
#   bash scripts/cb_submit_own.sh              # every job
#   bash scripts/cb_submit_own.sh ow01         # only the lines whose name contains ow01
#   ONLY=names.txt bash scripts/cb_submit_own.sh   # only the jobs named in the file (one per line; e.g. failed ones)
#   EXCLUDE=neu301,... overrides the nodes left out (default: those whose vLLM hangs or fails to start)
cd "$(dirname "$0")/.." || exit 1
dir="${DIR:-suites/cb-own/main}"   # DIR=suites/cb-sep for the separable/coupled pairs
filter="${1:-}"
echo "# $(date '+%F %H:%M') own-server jobs ($dir${filter:+, $filter}), commit $(git rev-parse --short HEAD)" \
    >> logs/cooperbench-jobids.txt
while IFS=$'\t' read -r name servers gpus cpus mem limit; do
    [[ -n "$filter" && "$name" != *"$filter"* ]] && continue
    # FILTER2 (a second name filter), NICE (lower priority), DEP (a --dependency) for ordering batches
    [[ -n "$FILTER2" && "$name" != *"$FILTER2"* ]] && continue
    [[ -n "$ONLY" ]] && ! grep -qx "$name" "$ONLY" && continue
    id=$(sbatch --parsable ${NICE:+--nice=$NICE} ${DEP:+--dependency=$DEP --kill-on-invalid-dep=yes} --exclude="${EXCLUDE:-neu301,neu306,neu315,neu307,neu311,neu313,neu322,neu314}" --gres=gpu:"$gpus" -c "$cpus" --mem="$mem" --time="$limit" \
        --job-name="ow-$name" --export=ALL,SERVERS="$servers" suite.sbatch 120b "$dir/$name.txt") || { echo "failed: $name" >&2; continue; }
    echo "$name $id" | tee -a logs/cooperbench-jobids.txt
    echo "$id" >> logs/own-jobids.txt
done < "$dir/jobs.tsv"
