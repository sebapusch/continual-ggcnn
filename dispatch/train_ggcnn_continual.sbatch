#!/bin/bash
# Submit from the repository root:
#   sbatch --partition=gpumedium --time=1-00:00:00 dispatch/train_ggcnn_continual.sbatch multitask
#   sbatch dispatch/train_ggcnn_continual.sbatch fine_tune
# Set DATASET_PATH, SPLITS_DIR or GGCNN_PYTHON to override the defaults.
# Extra trainer flags can follow the mode, e.g. fine_tune --epochs 10.
#SBATCH --job-name=ggcnn-continual
#SBATCH --partition=gpulong
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem=16G
#SBATCH --time=3-00:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail

mode=${1:-}
if [[ "$mode" != multitask && "$mode" != fine_tune ]]; then
    echo "Usage: sbatch [Slurm options] $0 {multitask|fine_tune} [trainer options...]" >&2
    exit 2
fi
shift

repo_dir="${SLURM_SUBMIT_DIR:-$PWD}"
dataset_path="${DATASET_PATH:-/scratch/${USER}/Jacquard_V2}"
splits_dir="${SPLITS_DIR:-${repo_dir}/splits/affordance}"
python_bin="${GGCNN_PYTHON:-${repo_dir}/.venv/bin/python}"

[[ -f "${repo_dir}/train_ggcnn_continual.py" ]] || { echo "Missing repository: ${repo_dir}" >&2; exit 1; }
cd "$repo_dir"
[[ -x "$python_bin" ]] || { echo "Missing Python interpreter: $python_bin" >&2; exit 1; }
# The trainer validates the CSV pairs selected by --task-order.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export SLURM_EXPORT_ENV=ALL

"$python_bin" -c 'import torch, tensorboardX; assert torch.cuda.is_available(), "CUDA is unavailable in this Python environment"; print("GPU:", torch.cuda.get_device_name(0))'
printf 'Job %s; Git %s; Python %s\n' "${SLURM_JOB_ID:-unknown}" "$(git rev-parse HEAD)" "$python_bin"
printf 'Trainer arguments:'
printf ' %q' --mode "$mode" --dataset-path "$dataset_path" --splits-dir "$splits_dir" "$@"
printf '\n'

srun "$python_bin" -u train_ggcnn_continual.py \
    --mode "$mode" \
    --dataset-path "$dataset_path" \
    --splits-dir "$splits_dir" \
    --num-workers 4 \
    --outdir "${repo_dir}/output/models" \
    --logdir "${repo_dir}/tensorboard" \
    "$@"
