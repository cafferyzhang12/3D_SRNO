#!/usr/bin/env bash
# Submit exactly one successor after the current job has published its results.
set -euo pipefail
umask 077
cd "${GSBM_PROJECT_ROOT:?}"
source scripts/mri_slurm_dependencies.sh
[[ "${MRI_LOOM_STUDY:-0}" == 1 && "${MRI_PUBLIC_PROFILE:?}" == loom ]]
[[ "${SLURM_JOB_ID:?}" =~ ^[0-9]+$ && "${MRI_LOOM_ROOT:?}" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,60}$ ]]
root="$PWD/runs/mri/v6/$MRI_LOOM_ROOT"
commit=$(git rev-parse HEAD)
[[ "$commit" == "$(<"$root/source_commit")" && -s "$root/test/comparison.json" ]]
hours=24
case "${MRI_LOOM_ARM:?}" in
    A) next=VAL; hours=8 ;;
    VAL) next=B; [[ -s "$MRI_V3_RUN_DIR/probes/paired.json" ]] ;;
    B) next=C ;;
    C) next=D ;;
    D) next=E ;;
    *) exit 2 ;;
esac
if [[ "$MRI_LOOM_ARM" != VAL ]]; then
    [[ -s "$MRI_V3_RUN_DIR/test/comparison.json" ]]
fi
export MRI_LOOM_ARM="$next" RUN_ID="${MRI_LOOM_ROOT}_$next"
export MRI_V3_RUN_DIR="${root}_$next" MRI_V3_SCRATCH="$PWD/tmp/$RUN_ID"
export TMPDIR="$MRI_V3_SCRATCH" TMP="$MRI_V3_SCRATCH" TEMP="$MRI_V3_SCRATCH"
mkdir "$MRI_V3_RUN_DIR" "$MRI_V3_SCRATCH"
printf '%s\n' "$commit" > "$MRI_V3_RUN_DIR/source_commit"
deadline=$(date -d "now + $((hours+8)) hours" +%Y-%m-%dT%H:%M:%S)
job=$(mri_slurm_submit "" --dependency="afterok:$SLURM_JOB_ID" --kill-on-invalid-dep=yes \
    --qos=normal --job-name="loom-$next" --time="$hours:00:00" --time-min="$hours:00:00" \
    --deadline="$deadline" --output="reports/slurm/$RUN_ID-train-%j.out" \
    --error="reports/slurm/$RUN_ID-train-%j.err" scripts/mri_public.sbatch)
printf '%s\t%s\n' "$next" "$job" | tee "$MRI_V3_RUN_DIR/jobs.tsv" >> "$root/jobs.tsv"
echo "Submitted $next as $job after $SLURM_JOB_ID"
