#!/bin/bash
#SBATCH --qos=normal
#SBATCH --partition=GPUA800,GPUA800S,GPUA800L
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --time=6-23:00:00
set -euo pipefail
umask 077
cd "${GSBM_PROJECT_ROOT:?}"
source scripts/mri_v3_cluster.sh
mri_v3_environment
[[ "$MRI_GPUS" == 4 && "$(git rev-parse HEAD)" == "$(<"$MRI_V3_RUN_DIR/source_commit")" ]]
run="$MRI_V3_RUN_DIR"
scratch="$MRI_V3_SCRATCH"
val="$run/multimode_val"
case "${1:?Pass train, val or test}" in
    train)
        unset MRI_TEST_INVENTORY MRI_TEST_MANIFEST
        if [[ ! -s "$run/last.pt" ]]; then
            "$GSBM_PYTHON" -m pytest -q -p no:cacheprovider --basetemp "$GSBM_SCRATCH_DIR/pytest" \
                --junitxml "$scratch/tests.xml" tests/test_v[45]_*.py tests/test_isohat_v3.py \
                tests/test_mri_v3_objective.py tests/test_mri_v2_train.py tests/test_mri_v2_compare.py \
                tests/test_mri_v2_losses.py tests/test_jetatlas_v2.py tests/test_mri_v35_preflight.py
            "$GSBM_PYTHON" tools/mri_v3_preflight.py --config "$MRI_V3_CONFIG" \
                --inventory "$MRI_CASE_INVENTORY" --scratch "$scratch" --run-dir "$run" \
                --weights "$MRI_PERCEPTUAL_WEIGHTS" --geometry "$scratch/train_geometry.pt"
            jq -e '(.stages | length) == 2 and all(.stages[]; (.ranks | length == 4) and
                (.peak_reserved <= 73014444032) and (.patches_per_second > 0))' "$scratch/selected.json" >/dev/null
            jq -e '.validation_smoke.slice_count == 595' "$scratch/selected.json" >/dev/null
            cp "$scratch/selected.json" "$scratch/formal.yaml" "$scratch/trainval_inventory.json.gz" "$run/"
        fi
        read -r digest _ < <(sha256sum "$run/formal.yaml")
        [[ "$digest" == "$(jq -r .formal_sha256 "$run/selected.json")" ]]
        resume=()
        [[ ! -f "$run/last.pt" ]] || resume=(--resume "$run/last.pt")
        echo "Starting formal four-GPU training"
        gsbm_torchrun -m vemgsbm.mri_v2_train --config "$run/formal.yaml" --device cuda \
            --case-inventory "$run/trainval_inventory.json.gz" "${resume[@]}"
        [[ -s "$run/best.pt" ]]
        ;;
    val)
        unset MRI_TEST_INVENTORY MRI_TEST_MANIFEST
        gsbm_torchrun -m vemgsbm.mri_v2_compare --checkpoint "$run/best.pt" --device cuda \
            --case-inventory "$run/trainval_inventory.json.gz" --output "$val" --tta-mode x8 --step-ablation
        jq -e '(.results | length == 7) and (.midpoint_dependence | length == 2)
            and (.results.offline.slice_count == 595)' "$val/comparison.json" >/dev/null
        ;;
    test)
        read -r digest _ < <(sha256sum "$val/checkpoint.pt")
        [[ "$digest" == "$(jq -r .identity.checkpoint_sha256 "$val/comparison.json")" ]]
        gsbm_torchrun tools/mri_v4_test.py --device cuda --checkpoint "$val/checkpoint.pt" \
            --inventory "$MRI_TEST_INVENTORY" --manifest "$MRI_TEST_MANIFEST" --output "$run/test15"
        "$GSBM_PYTHON" tools/mri_v5_report.py --run-dir "$run" \
            --baseline-dir "$GSBM_PROJECT_ROOT/runs/mri/v4/iso4_938b3cf"
        [[ -s "$run/high_frequency_report.json" ]]
        ;;
    *) exit 2 ;;
esac
