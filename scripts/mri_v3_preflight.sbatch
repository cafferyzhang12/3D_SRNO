#!/bin/bash
#SBATCH --qos=high
#SBATCH --partition=GPUA800,GPUA800S,GPUA800L
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --time=00:40:00
#SBATCH --job-name=mri-v3-isohat-gate
set -euo pipefail
cd "${GSBM_PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
source scripts/mri_v3_cluster.sh
mri_v3_environment
: "${MRI_CASE_INVENTORY:?}" "${MRI_PERCEPTUAL_WEIGHTS:?}" "${MRI_TRAIN_GEOMETRY:?}"
(
    # Deployments can also contain private and historical configs. Validate the
    # exact tracked checkout on its own when a clean test source is supplied.
    cd "${MRI_V3_TEST_SOURCE:-$PWD}"
    export PYTHONPATH="$PWD/src${NEURAL_ATLAS_SRC:+:$NEURAL_ATLAS_SRC}"
    timeout 7m "$GSBM_PYTHON" -m pytest -q --basetemp "$GSBM_SCRATCH_DIR/pytest" -p no:cacheprovider \
        --junitxml "$MRI_V3_SCRATCH/pytest.xml"
)
"$GSBM_PYTHON" tools/mri_v3_preflight.py --config "${MRI_V3_CONFIG:-configs/mri_v3_isohat_bridge_jetatlas.yaml}" \
    --inventory "$MRI_CASE_INVENTORY" --scratch "$MRI_V3_SCRATCH" \
    --run-dir "$MRI_V3_RUN_DIR" --weights "$MRI_PERCEPTUAL_WEIGHTS" \
    --geometry "$MRI_TRAIN_GEOMETRY"
