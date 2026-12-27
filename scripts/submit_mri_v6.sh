#!/usr/bin/env bash
# The login node only checks paths and requests one allocation.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source .cluster/env.sh
source scripts/mri_slurm_dependencies.sh
: "${1:?Pass a unique run ID}"
[[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,60}$ ]]
export RUN_ID="$1" MRI_GPUS=3 MRI_V3_PROJECT_ROOT="$PWD" GSBM_PROJECT_ROOT="$PWD"
export MRI_DATA_ROOT="${MRI_DATA_ROOT:-$HOME/data/MRI_SR}"
export MRI_V3_SCRATCH="$PWD/tmp/$RUN_ID" MRI_V3_RUN_DIR="$PWD/runs/mri/v6/$RUN_ID"
unset MRI_TRAIN_GEOMETRY NEURAL_ATLAS_SRC
export MRI_CASE_INVENTORY="$PWD/.cluster/inputs/trainval.json.gz"
export MRI_TEST_INVENTORY="$PWD/.cluster/inputs/test_isohat.json.gz"
export MRI_V3_CONFIG="$PWD/configs/mri_v6_geometric_flow.yaml"
export TMPDIR="$MRI_V3_SCRATCH" TMP="$MRI_V3_SCRATCH" TEMP="$MRI_V3_SCRATCH"
export SBATCH_QOS=normal
unset SBATCH_PARTITION SBATCH_NODES SBATCH_GRES SBATCH_GPUS SBATCH_NTASKS SBATCH_ACCOUNT SBATCH_TIMELIMIT SBATCH_TIME_MIN
export GSBM_PYTHON="${GSBM_PYTHON:-$HOME/.conda/envs/fundiff/bin/python}"
[[ -x "$GSBM_PYTHON" ]]
[[ -d "$MRI_DATA_ROOT" ]] || { echo "Missing MRI data root $MRI_DATA_ROOT" >&2; exit 2; }
for file in "$MRI_CASE_INVENTORY" "$MRI_TEST_INVENTORY" "$MRI_TEST_MANIFEST" \
            "$MRI_PERCEPTUAL_WEIGHTS/weights.json" "$MRI_V3_CONFIG"; do
    [[ -s "$file" ]] || { echo "Missing file $file" >&2; exit 2; }
done
[[ ! -e "$MRI_V3_RUN_DIR" && ! -e "$MRI_V3_SCRATCH" ]]
mkdir -p tmp runs/mri/v6 reports/slurm
mkdir "$MRI_V3_SCRATCH" "$MRI_V3_RUN_DIR"
git rev-parse HEAD > "$MRI_V3_RUN_DIR/source_commit"
receipt="$MRI_V3_RUN_DIR/jobs.tsv"
# Hold the same three A800s through TEST so no second allocation is needed.
job=$(mri_slurm_submit "" --qos=normal --job-name=sr6-main \
      --output="reports/slurm/$RUN_ID-train-%j.out" \
      --error="reports/slurm/$RUN_ID-train-%j.err" scripts/mri_v6.sbatch)
printf 'train-test\t%s\n' "$job" | tee "$receipt"
