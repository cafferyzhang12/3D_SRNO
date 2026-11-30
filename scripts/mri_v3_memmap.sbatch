#!/bin/bash
#SBATCH --qos=high
#SBATCH --partition=GPUA800,GPUA800S,GPUA800L
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=7
#SBATCH --time=00:40:00
#SBATCH --job-name=mri-v3-memmap
set -euo pipefail
cd "${MRI_V3_PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
source scripts/mri_v3_cluster.sh
export MRI_GPUS=1
mri_v3_environment
: "${MRI_COHORT_CONFIG:?}" "${MRI_CASE_INVENTORY:?}"
"$GSBM_PYTHON" tools/mri_pack_memmap.py --config "$MRI_COHORT_CONFIG" \
    --inventory "$MRI_CASE_INVENTORY" --output "$MRI_V3_PROJECT_ROOT/tmp/mri_memmap_cache" \
    --workers 6 --verify-slices 256
