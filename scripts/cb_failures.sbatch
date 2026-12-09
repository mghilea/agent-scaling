#!/bin/bash
# Why team features fail (scripts/cb_failures.py), on a compute node: no GPU, just CooperBench and its test containers.
# Submit from ~/agent-scaling; arguments go to cb_failures.py (default: every finished coupling task not yet looked at):
#
#   sbatch scripts/cb_failures.sbatch [--workers 12] [RUN_DIR ...]
#SBATCH --job-name=cbfail
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR" || exit 1
echo "job $SLURM_JOB_ID on $(hostname -s), commit $(git rev-parse --short HEAD), started $(date)"
export COOPERBENCH=1 API_ONLY=1
source ./setup.sh || exit 1
"$COOPERBENCH_PYTHON" scripts/cb_failures.py --workers 12 "$@"
python3 scripts/cb_failures.py --summary --write
echo "finished $(date)"
