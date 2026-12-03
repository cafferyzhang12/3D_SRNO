#!/bin/bash
#SBATCH --qos=high
#SBATCH --partition=GPUA800,GPUA800S,GPUA800L
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --time=2-00:00:00
#SBATCH --job-name=mri-v3-isohat-eval
#SBATCH --output=reports/slurm/%x-%j.out
#SBATCH --error=reports/slurm/%x-%j.err
set -euo pipefail
cd "${GSBM_PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
source scripts/mri_v3_cluster.sh
mri_v3_environment
checkpoint="$MRI_V3_RUN_DIR/best.pt"
[[ -s "$checkpoint" ]]
tta_mode=x4
if jq -e '.stages | length == 2' "$MRI_V3_SCRATCH/selected.json" >/dev/null; then
    tta_mode=x8
fi
gsbm_torchrun -m vemgsbm.mri_v2_compare --checkpoint "$checkpoint" --device cuda \
    --case-inventory "$MRI_V3_SCRATCH/trainval_inventory.json.gz" \
    --output "$MRI_V3_RUN_DIR/multimode_val" --tta-mode "$tta_mode" --step-ablation
