#!/bin/bash
# Submit exactly one training allocation and one dependent VAL allocation.
set -euo pipefail
: "${RUN_ID:?}" "${MRI_V3_SCRATCH:?}" "${MRI_V3_GATE_JOB:?}"
[[ "$RUN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,100}$ ]]
export MRI_V3_PROJECT_ROOT="$PWD" GSBM_PROJECT_ROOT="$PWD" MRI_GPUS=4 RUN_ID MRI_V3_SCRATCH
export MRI_V3_RUN_DIR="$PWD/runs/mri/v3/$RUN_ID"
[[ -s "$MRI_V3_SCRATCH/selected.json" && -s "$MRI_V3_SCRATCH/formal.yaml" ]]
[[ "$(realpath "$MRI_V3_SCRATCH")" == "$PWD/tmp/"* ]]
export TMPDIR="$MRI_V3_SCRATCH"
[[ "$MRI_V3_GATE_JOB" =~ ^[0-9]+$ ]]
[[ "$(jq -r '.gate_job_id' "$MRI_V3_SCRATCH/selected.json")" == "$MRI_V3_GATE_JOB" ]]
read -r formal_hash _ < <(sha256sum "$MRI_V3_SCRATCH/formal.yaml")
[[ "$(jq -r '.formal_sha256' "$MRI_V3_SCRATCH/selected.json")" == "$formal_hash" ]]
source scripts/mri_slurm_dependencies.sh
[[ "$(mri_slurm_state "$MRI_V3_GATE_JOB")" == COMPLETED ]]
mkdir -p reports/slurm reports/mri "$MRI_V3_RUN_DIR"
receipt="reports/mri/${RUN_ID}_jobs.tsv"
(set -o noclobber; : > "$receipt")
printf 'gate\t%s\n' "$MRI_V3_GATE_JOB" >> "$receipt"
options=()
[[ -z "${MRI_V3_TRAIN_TIME:-}" ]] || options+=(--time="$MRI_V3_TRAIN_TIME")
train=$(mri_slurm_submit "" "${options[@]}" scripts/mri_v3_train.sbatch)
printf 'train\t%s\n' "$train" >> "$receipt"
eval_job=$(mri_slurm_submit "$train" scripts/mri_v3_eval.sbatch)
printf 'multimode_val\t%s\n' "$eval_job" >> "$receipt"
cat "$receipt"
