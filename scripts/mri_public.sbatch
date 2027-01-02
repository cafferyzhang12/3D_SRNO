#!/bin/bash
#SBATCH --qos=normal
#SBATCH --partition=GPUA800,GPUA800S,GPUA800L
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=18
#SBATCH --time=2-00:00:00
#SBATCH --time-min=1-12:00:00
set -euo pipefail
umask 077
cd "${GSBM_PROJECT_ROOT:?}"
source scripts/mri_v3_cluster.sh
mri_v3_environment
run="$MRI_V3_RUN_DIR"
scratch="$MRI_V3_SCRATCH"
profile="${MRI_PUBLIC_PROFILE:-detail}"
[[ "$run" == "$PWD/runs/mri/v6/$RUN_ID" && "$scratch" == "$PWD/tmp/$RUN_ID" ]]
[[ "$MRI_GPUS" == 3 && "$(git rev-parse HEAD)" == "$(<"$run/source_commit")" ]]
variant=()
if [[ "$profile" == loom ]]; then
    root="$PWD/runs/mri/v6/${MRI_LOOM_ROOT:?}"
    [[ "$(git rev-parse HEAD)" == "$(<"$root/source_commit")" ]]
    echo "Loom arm ${MRI_LOOM_ARM:?}, study=${MRI_LOOM_STUDY:-0}"
    if [[ "$MRI_LOOM_ARM" == VAL ]]; then
        [[ -s "$root/test/comparison.json" && "$RUN_ID" == "${MRI_LOOM_ROOT}_VAL" ]]
        gsbm_torchrun tools/mri_loom_study.py "$root" --probes "$run/probes"
        [[ -s "$run/probes/paired.json" ]]
        bash scripts/mri_loom_followup.sh
        exit 0
    fi
    variant=(--arm "$MRI_LOOM_ARM")
fi
if [[ ! -s "$scratch/public.yaml" && -n "${MRI_PREVIOUS_RUN:-}" ]]; then
    cp "$MRI_DETAIL_RECIPE" "$run/recipe.yaml"
    "$GSBM_PYTHON" tools/mri_public_reuse.py --previous "$MRI_PREVIOUS_RUN" \
        --run "$run" --scratch "$scratch" --recipe "$run/recipe.yaml" --profile "$profile" "${variant[@]}"
elif [[ ! -s "$scratch/public.yaml" ]]; then
    checksum=()
    if [[ "$MRI_BENCHMARK" == ixi_t2 ]]; then
        read -r sha _ < "$MRI_PUBLIC_RAW/IXI-T2.tar.sha256"
        [[ "$sha" =~ ^[0-9a-f]{64}$ ]]
        checksum=(--sha256 "$sha" --strip-weights "$PWD/cache/public/synthstrip.1.pt")
    fi
    ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    PYTHONPATH="$PWD/tmp/ixi_prep/deps:$PYTHONPATH" \
    "$GSBM_PYTHON" tools/mri_public_prepare.py --name "$MRI_BENCHMARK" \
        --base configs/mri_v6_geometric_flow.yaml --scratch "$scratch" --run "$run" \
        --raw "$MRI_PUBLIC_RAW" --pairs "$MRI_DATA_ROOT" --workers 10 "${checksum[@]}"
fi
if [[ ! -s "$run/formal.yaml" ]]; then
    "$GSBM_PYTHON" tools/mri_v3_preflight.py --config "$scratch/public.yaml" \
        --inventory "$scratch/dev.json.gz" --scratch "$scratch" --run-dir "$run" \
        --weights "$MRI_PERCEPTUAL_WEIGHTS" --geometry "$scratch/train_geometry.pt"
    cp "$scratch/selected.json" "$scratch/trainval_inventory.json.gz" "$scratch/formal.yaml" "$run/"
fi
jq -e --arg recipe "$profile" --slurpfile p "$run/protocol.json" '
    .main_only and .world_size == 3 and .architecture == "GeometricFlowSR25D" and
    (.stages | length == 2) and all(.stages[]; (.ranks | length == 3) and
        .peak_reserved <= ((if $recipe == "loom" then 70 else 68 end) * 1073741824) and .patches_per_second > 0 and
        all(.ranks[]; .compiled_graphs > 0 and .gradients[-1].chart > 0 and
            .gradients[-1].flow > 0 and .gradients[-1].refinement > 0)) and
    .validation_smoke.slice_count == $p[0].splits.val.slices' "$run/selected.json" >/dev/null
read -r digest _ < <(sha256sum "$run/formal.yaml")
[[ "$digest" == "$(jq -r .formal_sha256 "$run/selected.json")" ]]
jq '{projected_hours, validation_seconds, batches: [.stages[].batch_size]}' "$run/selected.json"
if [[ -n "${MRI_PREVIOUS_RUN:-}" ]]; then
    jq -e 'all(.stages[].ranks[]; .gradients[-1].corrector > 0 and
        .losses[-1].bounded_lr_mae >= 0 and .losses[-1].edge_nmse > 0)' "$run/selected.json" >/dev/null
    if [[ "$profile" =~ ^(pyramid|phase|ridge|weave|loom)$ ]]; then
        jq -e --arg profile "$profile" '
            def finite: type == "number" and isfinite and (isnan | not);
            def positive: finite and . > 0;
            def nonnegative: finite and . >= 0;
            all(.stages[].ranks[]; .gradients[-1] as $g | .losses[-1] as $l |
                ($g.pyramid | positive) and ($l.tissue_nmse | positive) and ($l.z_nmse | positive) and
                ($profile == "pyramid" or (
                    ($g.phase | positive) and ($l.fine_nmse | positive) and
                    ($l.phase_gradient | nonnegative) and ($l.texture_energy | nonnegative) and
                    ($l.dc_excess | nonnegative))) and
                (($profile != "ridge" and $profile != "weave" and $profile != "loom") or (
                    ($g.ridge | positive) and ($l.ridge_vector | nonnegative) and
                    ($l.ridge_alignment | nonnegative) and ($l.ridge_detail | nonnegative))) and
                (($profile != "weave" and $profile != "loom") or (
                    ($g.tissue | positive) and ($l.interior_detail | nonnegative) and
                    ($l.region_balance | nonnegative) and ($l.interior_mse_gain | finite))) and
                ($profile != "loom" or (
                    ($g.innovation | positive) and ($l.polarity | nonnegative) and
                    ($l.magnitude | nonnegative) and ($l.pyramid_excess | nonnegative) and
                    ($l.innovation_mse_gain | finite))))' \
            "$run/selected.json" >/dev/null
    fi
fi
resume=()
[[ ! -f "$run/last.pt" ]] || resume=(--resume "$run/last.pt")
echo "Starting formal three-GPU public training"
gsbm_torchrun -m vemgsbm.mri_v2_train --config "$run/formal.yaml" --device cuda \
    --case-inventory "$run/trainval_inventory.json.gz" "${resume[@]}"
[[ -s "$run/best.pt" ]]
echo "Starting full locked public TEST from the best VAL EMA"
gsbm_torchrun tools/mri_public_test.py --device cuda --checkpoint "$run/best.pt" \
    --inventory "$run/full_inventory.json.gz" --output "$run/test"
jq -e --slurpfile p "$run/protocol.json" '
    .world_size == 3 and .weights == "ema" and .main_only and .test_fraction == 1 and
    .inventory_sha256 == $p[0].inventory_sha256 and
    .metrics.slice_count == $p[0].splits.test.slices and
    .metrics.case_count == $p[0].splits.test.cases' "$run/test/test.json" >/dev/null
if [[ -n "${MRI_PREVIOUS_RUN:-}" ]]; then
    "$GSBM_PYTHON" tools/mri_public_report.py --previous "$MRI_PREVIOUS_RUN" --run "$run"
fi
echo "Completed public main-model training and TEST"
if [[ "$profile" == loom && "${MRI_LOOM_STUDY:-0}" == 1 ]]; then
    jq -e --arg arm "$MRI_LOOM_ARM" '.loom_arm == $arm' "$run/test/test.json" >/dev/null
    if [[ "$MRI_LOOM_ARM" == E ]]; then
        "$GSBM_PYTHON" tools/mri_loom_study.py "$root"
    else
        bash scripts/mri_loom_followup.sh
    fi
fi
