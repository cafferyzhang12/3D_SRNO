#!/bin/bash
#SBATCH --qos=normal
#SBATCH --partition=GPUA800,GPUA800S,GPUA800L
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=18
#SBATCH --time=2-00:00:00
#SBATCH --time-min=1-18:00:00
set -euo pipefail
umask 077
cd "${GSBM_PROJECT_ROOT:?}"
# Only the final process receives TEST paths.
test_inventory="$MRI_TEST_INVENTORY"
test_manifest="$MRI_TEST_MANIFEST"
unset MRI_TEST_INVENTORY MRI_TEST_MANIFEST
source scripts/mri_v3_cluster.sh
mri_v3_environment
run="$MRI_V3_RUN_DIR"
scratch="$MRI_V3_SCRATCH"
[[ "$run" == "$PWD/runs/mri/v6/$RUN_ID" && "$scratch" == "$PWD/tmp/$RUN_ID" ]]
[[ "$MRI_GPUS" == 3 && "$(git rev-parse HEAD)" == "$(<"$run/source_commit")" ]]
data_root=$(realpath -e "$MRI_DATA_ROOT")
printf 'Project %s\nMRI data %s\nRun %s\n' "$PWD" "$data_root" "$run"
if [[ ! -f "$run/last.pt" ]]; then
    "$GSBM_PYTHON" tools/mri_v3_preflight.py --config "$MRI_V3_CONFIG" \
        --inventory "$MRI_CASE_INVENTORY" --scratch "$scratch" --run-dir "$run" \
        --weights "$MRI_PERCEPTUAL_WEIGHTS" --geometry "$scratch/train_geometry.pt"
    cp "$scratch/selected.json" "$scratch/formal.yaml" "$scratch/trainval_inventory.json.gz" "$run/"
fi
jq -e '.main_only and .world_size == 3 and .architecture == "GeometricFlowSR25D" and
    (.stages | length == 2) and all(.stages[]; (.ranks | length == 3) and
        .peak_reserved <= (68 * 1073741824) and .patches_per_second > 0 and
        all(.ranks[]; .compiled_graphs > 0 and .gradients[-1].chart > 0 and
            .gradients[-1].flow > 0 and .gradients[-1].refinement > 0)) and
    .validation_smoke.slice_count == 595' "$run/selected.json" >/dev/null
read -r digest _ < <(sha256sum "$run/formal.yaml")
[[ "$digest" == "$(jq -r .formal_sha256 "$run/selected.json")" ]]
jq '{projected_hours, validation_seconds, batches: [.stages[].batch_size]}' "$run/selected.json"
resume=()
[[ ! -f "$run/last.pt" ]] || resume=(--resume "$run/last.pt")
echo "Starting formal three-GPU training"
gsbm_torchrun -m vemgsbm.mri_v2_train --config "$run/formal.yaml" --device cuda \
    --case-inventory "$run/trainval_inventory.json.gz" "${resume[@]}"
[[ -s "$run/best.pt" ]]
echo "Starting locked main-model TEST from the best VAL EMA"
gsbm_torchrun tools/mri_v4_test.py --device cuda --main-only --checkpoint "$run/best.pt" \
    --inventory "$test_inventory" --manifest "$test_manifest" --output "$run/test15"
jq -e '(.world_size == 3) and (.weights == "ema") and (.online_atlas == false) and
    (.results | keys == ["offline"]) and
    (.results.offline.slice_count == 14991)' "$run/test15/test.json" >/dev/null
echo "Completed main-model training and TEST"
