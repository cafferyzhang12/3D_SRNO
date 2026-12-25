#!/usr/bin/env bash
# The login node only checks paths and submits dependencies.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source .cluster/env.sh
source scripts/mri_slurm_dependencies.sh
: "${1:?Pass a unique run ID}"
[[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,60}$ ]]
export RUN_ID="$1" MRI_GPUS=4 MRI_V3_PROJECT_ROOT="$PWD"
export MRI_V3_SCRATCH="$PWD/tmp/$RUN_ID" MRI_V3_RUN_DIR="$PWD/runs/mri/v5/$RUN_ID"
unset MRI_TRAIN_GEOMETRY
export MRI_CASE_INVENTORY="$PWD/.cluster/inputs/trainval.json.gz"
export MRI_TEST_INVENTORY="$PWD/.cluster/inputs/test_isohat.json.gz"
export MRI_V3_CONFIG="$PWD/configs/mri_v5_detail_jetbridge.yaml"
export TMPDIR="$MRI_V3_SCRATCH" TMP="$MRI_V3_SCRATCH" TEMP="$MRI_V3_SCRATCH"
export SBATCH_QOS=normal
unset SBATCH_PARTITION SBATCH_NODES SBATCH_GRES SBATCH_GPUS SBATCH_NTASKS SBATCH_ACCOUNT
[[ -x "$GSBM_PYTHON" && -s "$NEURAL_ATLAS_SRC/neural_atlas/mls_atlas.py" ]]
for file in "$MRI_CASE_INVENTORY" "$MRI_TEST_INVENTORY" "$MRI_TEST_MANIFEST" \
            "runs/mri/v4/iso4_938b3cf/multimode_val/checkpoint.pt" \
            "$MRI_PERCEPTUAL_WEIGHTS/weights.json" "$MRI_V3_CONFIG"; do
    [[ -s "$file" ]] || { echo "Missing file $file" >&2; exit 2; }
done
[[ ! -e "$MRI_V3_RUN_DIR" && ! -e "$MRI_V3_SCRATCH" ]]
mkdir -p tmp runs/mri/v5 reports/slurm
mkdir "$MRI_V3_SCRATCH" "$MRI_V3_RUN_DIR"
git rev-parse HEAD > "$MRI_V3_RUN_DIR/source_commit"
receipt="$MRI_V3_RUN_DIR/jobs.tsv"
submit_stage() {
    local phase="$1" parent="$2" duration="$3" job
    job=$(mri_slurm_submit "$parent" --qos=normal --time="$duration" \
          --job-name="sr5-$phase" --output="reports/slurm/$RUN_ID-$phase-%j.out" \
          --error="reports/slurm/$RUN_ID-$phase-%j.err" scripts/mri_v5.sbatch "$phase")
    printf '%s\t%s\n' "$phase" "$job" | tee -a "$receipt"
    previous="$job"
}
# Same node and GPUs for the probe and training. No training on a failed probe.
submit_stage train "" 6-23:00:00
submit_stage val "$previous" 1-00:00:00
submit_stage test "$previous" 2-00:00:00
