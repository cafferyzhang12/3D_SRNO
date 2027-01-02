#!/usr/bin/env bash
# Login node: inspect paths and submit a single normal-QoS allocation.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source .cluster/env.sh
source scripts/mri_slurm_dependencies.sh
: "${1:?Choose ixi_t2 or fastmri_knee}" "${2:?Pass a unique run ID}"
[[ "$2" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,60}$ ]]
export MRI_BENCHMARK="$1" RUN_ID="$2" MRI_GPUS=3 MRI_V3_PROJECT_ROOT="$PWD" GSBM_PROJECT_ROOT="$PWD"
unset MRI_PREVIOUS_RUN MRI_DETAIL_RECIPE MRI_PUBLIC_PROFILE
unset MRI_LOOM_ARM MRI_LOOM_ROOT
[[ $# -le 5 ]]
if [[ $# -ge 3 ]]; then
    [[ "$1" == ixi_t2 && "$3" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,60}$ && "$2" != "$3" ]]
    export MRI_PREVIOUS_RUN="$PWD/runs/mri/v6/$3"
    if [[ $# == 3 ]]; then
        export MRI_PUBLIC_PROFILE=detail MRI_DETAIL_RECIPE="$PWD/configs/mri_ixi_detail_transport.yaml"
    else
        [[ "$4" == pyramid || "$4" == phase || "$4" == ridge || "$4" == weave || "$4" == loom ]]
        export MRI_PUBLIC_PROFILE="$4" MRI_DETAIL_RECIPE="$PWD/configs/mri_ixi_$4.yaml"
    fi
    for file in protocol.json full_inventory.json.gz cohorts.json formal.yaml history.json test/test.json; do
        [[ -s "$MRI_PREVIOUS_RUN/$file" ]] || { echo "Missing previous $file" >&2; exit 2; }
    done
    [[ -s "$MRI_DETAIL_RECIPE" ]]
fi
case "$MRI_BENCHMARK" in
    ixi_t2)
        raw="$HOME/data/IXI_T2"
        if [[ -z "${MRI_PREVIOUS_RUN:-}" ]]; then
            [[ -s cache/public/synthstrip.1.pt ]] || { echo "Missing SynthStrip v1 weights" >&2; exit 2; }
            [[ -s "$raw/IXI-T2.tar" && -s "$raw/IXI-T2.tar.sha256" ]] || { echo "Missing IXI archive or checksum" >&2; exit 2; }
        fi
        ;;
    fastmri_knee)
        raw="$HOME/data/fastMRI_Knee"
        [[ -d "$raw/singlecoil_train" && -d "$raw/singlecoil_val" ]] || { echo "Missing authorized singlecoil train/val" >&2; exit 2; }
        ;;
    *) exit 2 ;;
esac
export MRI_PUBLIC_RAW="$raw" MRI_DATA_ROOT="$raw/xy4/$RUN_ID"
export MRI_V3_SCRATCH="$PWD/tmp/$RUN_ID" MRI_V3_RUN_DIR="$PWD/runs/mri/v6/$RUN_ID"
export TMPDIR="$MRI_V3_SCRATCH" TMP="$MRI_V3_SCRATCH" TEMP="$MRI_V3_SCRATCH"
export SBATCH_QOS=normal
unset MRI_TRAIN_GEOMETRY NEURAL_ATLAS_SRC MRI_CASE_INVENTORY MRI_TEST_INVENTORY MRI_TEST_MANIFEST
unset SBATCH_PARTITION SBATCH_NODES SBATCH_GRES SBATCH_GPUS SBATCH_NTASKS SBATCH_ACCOUNT SBATCH_TIMELIMIT SBATCH_TIME_MIN
export GSBM_PYTHON="$HOME/.conda/envs/fundiff/bin/python"
[[ -x "$GSBM_PYTHON" && -s "$MRI_PERCEPTUAL_WEIGHTS/weights.json" ]]
[[ ! -e "$MRI_V3_RUN_DIR" && ! -e "$MRI_V3_SCRATCH" && ! -e "$MRI_DATA_ROOT" ]]
if [[ -n "${MRI_PREVIOUS_RUN:-}" ]]; then
    # The comparison run may itself have reused an older run's paired data.
    # Inspect only its config here. Verify the locked inventory on the GPU node.
    # formal.yaml is the plain mapping emitted by our preflight writer.
    # Read the cache basename with shell builtins, keeping Python on compute nodes.
    data_run=''
    while read -r field value; do
        if [[ "$field" == memmap_dir: ]]; then
            [[ -z "$data_run" ]]
            cache=${value//\\//}
            [[ "$cache" == */tmp/*/train_cache ]]
            data_run=${cache%/train_cache}
            data_run=${data_run##*/}
        fi
    done < "$MRI_PREVIOUS_RUN/formal.yaml"
    [[ "$data_run" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,60}$ && "$RUN_ID" != "$data_run" ]]
    [[ $# -lt 5 || "$5" == "$data_run" ]] || { echo "Wrong original IXI data run" >&2; exit 2; }
    export MRI_DATA_ROOT="$raw/xy4/$data_run"
    [[ -d "$MRI_DATA_ROOT" && -s "$PWD/tmp/$data_run/train_cache/manifest.json" ]]
fi
mkdir -p tmp runs/mri/v6 reports/slurm
mkdir "$MRI_V3_SCRATCH" "$MRI_V3_RUN_DIR"
git rev-parse HEAD > "$MRI_V3_RUN_DIR/source_commit"
options=()
if [[ "${MRI_PUBLIC_PROFILE:-}" == loom ]]; then
    export MRI_LOOM_ARM=A MRI_LOOM_ROOT="$RUN_ID"
    # Fixed duration plus an eight-hour scheduling window.
    options=(--time=24:00:00 --time-min=24:00:00 --deadline="$(date -d 'now + 32 hours' +%Y-%m-%dT%H:%M:%S)")
fi
job=$(mri_slurm_submit "" "${options[@]}" --qos=normal --job-name="sr6-$MRI_BENCHMARK" \
      --output="reports/slurm/$RUN_ID-train-%j.out" \
      --error="reports/slurm/$RUN_ID-train-%j.err" scripts/mri_public.sbatch)
printf 'train-test\t%s\n' "$job" | tee "$MRI_V3_RUN_DIR/jobs.tsv"
