#!/bin/bash
# Submit from any directory:
#   sbatch --time=1-00:00:00 dispatch/train_ggcnn_continual.sbatch multitask
#   sbatch --time=3-00:00:00 dispatch/train_ggcnn_continual.sbatch fine_tune
# Optional: DATASET_PATH=/scratch/$USER/Jacquard_V2 sbatch ...
# Extra trainer flags can follow the mode, e.g. fine_tune --epochs 10.
#SBATCH --job-name=ggcnn-continual
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem=16G
#SBATCH --time=3-00:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail

# Use the same Python module that was loaded when uv synced the cluster environment.
module load "${PYTHON_MODULE:-Python/3.13.5-GCCcore-14.3.0}"
module load uv

mode=${1:-}
if [[ "$mode" != multitask && "$mode" != fine_tune ]]; then
    echo "Usage: sbatch [Slurm options] $0 {multitask|fine_tune} [trainer options...]" >&2
    exit 2
fi
shift

repo_dir="/scratch/${USER}/continual-ggcnn"
dataset_path="${DATASET_PATH:-${repo_dir}/Jacquard_V2_continual}"

[[ -f "${repo_dir}/train_ggcnn_continual.py" ]] || { echo "Missing repository: ${repo_dir}" >&2; exit 1; }
[[ -x "${repo_dir}/.venv/bin/python" ]] || { echo "Run 'uv sync --frozen' in ${repo_dir} before submitting" >&2; exit 1; }
[[ -d "$dataset_path" ]] || { echo "Missing dataset: $dataset_path" >&2; exit 1; }
for task in food kitchen tools tasks; do
    [[ -f "${repo_dir}/splits/${task}_train.csv" && -f "${repo_dir}/splits/${task}_test.csv" ]] || {
        echo "Missing CSV splits for ${task}" >&2
        exit 1
    }
done

cd "$repo_dir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

uv run --frozen --no-sync python -c 'import torch, tensorboardX; assert torch.cuda.is_available(), "CUDA is unavailable in this Python environment"; print("GPU:", torch.cuda.get_device_name(0))'
echo "Mode: $mode; dataset: $dataset_path; job: ${SLURM_JOB_ID:-unknown}"

srun uv run --frozen --no-sync python -u train_ggcnn_continual.py \
    --mode "$mode" \
    --dataset-path "$dataset_path" \
    --splits-dir "${repo_dir}/splits" \
    --num-workers 4 \
    --outdir "${repo_dir}/output/models" \
    --logdir "${repo_dir}/tensorboard" \
    "$@"
