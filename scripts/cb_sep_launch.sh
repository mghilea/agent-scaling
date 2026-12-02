#!/bin/bash
# After the reference checks of the separable/coupled candidates (sbatch --dependency=afterany:<check jobs>): build the
# matched final subsets (scripts/cb_make_sep_subsets.py final), their suites (scripts/cb_make_sep_suites.py), and submit
# them (scripts/cb_submit_own.sh with DIR=suites/cb-sep). Nothing is submitted if a step fails or no pair is left.
cd ~/agent-scaling || exit 1
python3 scripts/cb_make_sep_subsets.py final || exit 1
python3 scripts/cb_make_sep_suites.py || exit 1
[[ -s suites/cb-sep/jobs.tsv ]] || { echo "no jobs"; exit 1; }
DIR=suites/cb-sep bash scripts/cb_submit_own.sh | tee logs/sep-submitted.txt
echo "submitted $(wc -l < logs/sep-submitted.txt) jobs"
