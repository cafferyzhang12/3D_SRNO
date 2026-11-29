#!/bin/bash
#SBATCH --qos=high
#SBATCH --partition=GPUA800,GPUA800L
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --time=8-00:00:00
#SBATCH --job-name=mri-v3-isohat-train
#SBATCH --output=reports/slurm/%x-%j.out
#SBATCH --error=reports/slurm/%x-%j.err
set -euo pipefail
cd "${GSBM_PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
source scripts/mri_v3_cluster.sh
mri_v3_environment
[[ -s "$MRI_V3_SCRATCH/selected.json" ]]
resume=()
[[ ! -f "$MRI_V3_RUN_DIR/last.pt" ]] || resume=(--resume "$MRI_V3_RUN_DIR/last.pt")
gsbm_torchrun -m vemgsbm.mri_v2_train --config "$MRI_V3_SCRATCH/formal.yaml" --device cuda \
    --case-inventory "$MRI_V3_SCRATCH/trainval_inventory.json.gz" "${resume[@]}"
