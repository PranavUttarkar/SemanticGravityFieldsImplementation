#!/bin/bash
#SBATCH --job-name=sgf-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --output=sgf-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load GCC/13.3.0 OpenMPI/5.0.3 PyTorch/2.7.1-CUDA-12.6.0
source .venv/bin/activate
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=4 PYTHONUTF8=1
srun nvidia-smi -L
srun python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'
python -m unittest
out="runs/aces-$(git rev-parse --short HEAD).jsonl"
for length in 16384 32768 65536 131072; do
    srun python -u sweep.py --length "$length" --tasks niah_single_1 --output "$out"
done
srun python -u sweep.py --length 8192 --output "$out"
