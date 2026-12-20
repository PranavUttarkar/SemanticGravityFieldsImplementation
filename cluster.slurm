#!/bin/bash
#SBATCH --job-name=gemma-sgf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --array=0-12%2
#SBATCH --output=sgf-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${LENGTH:=4096}"
: "${ARM:=sgf}"
export PYTHONUTF8=1
task=$(python -c 'from sweep import TASKS;import os; print(TASKS[int(os.environ["SLURM_ARRAY_TASK_ID"])])')
dest="runs/slurm/$(git rev-parse --short HEAD)/$ARM/$LENGTH"
mkdir -p "$dest"
python sweep.py --arm "$ARM" --length "$LENGTH" --tasks "$task" --output "$dest/$task.jsonl"
