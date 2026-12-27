#!/bin/bash
# Source inside the Slurm allocation before starting Python.
mri_v3_environment() {
    : "${SLURM_JOB_ID:?}" "${MRI_V3_PROJECT_ROOT:?}" "${MRI_V3_SCRATCH:?}" "${MRI_V3_RUN_DIR:?}"
    local root scratch
    root=$(realpath "$MRI_V3_PROJECT_ROOT")
    scratch=$(realpath "$MRI_V3_SCRATCH")
    [[ "$scratch" == "$root/tmp/"* && "$MRI_V3_RUN_DIR" == "$root/runs/mri/"v[3456]"/"* ]] || {
        echo "Expected scratch under project tmp and outputs under runs/mri/v3 through v6" >&2; return 2;
    }
    export MRI_GPUS="${MRI_GPUS:-${SLURM_GPUS_ON_NODE:-4}}"
    # Keep multiprocessing's UNIX socket names below Linux's sockaddr_un limit.
    export GSBM_SCRATCH_DIR="$root/tmp/j$SLURM_JOB_ID"
    export TMPDIR="$GSBM_SCRATCH_DIR" TMP="$GSBM_SCRATCH_DIR" TEMP="$GSBM_SCRATCH_DIR"
    export XDG_CACHE_HOME="$scratch/cache" PYTHONPYCACHEPREFIX="$scratch/pycache"
    export TORCH_HOME="$scratch/torch" MPLCONFIGDIR="$scratch/mpl" XDG_CONFIG_HOME="$scratch/config"
    export TORCH_EXTENSIONS_DIR="$scratch/extensions" NUMBA_CACHE_DIR="$scratch/numba"
    export TRITON_CACHE_DIR="$scratch/triton" CUDA_CACHE_PATH="$scratch/cuda-cache"
    export TORCHINDUCTOR_CACHE_DIR="$scratch/inductor" TORCHINDUCTOR_COMPILE_THREADS=1
    export PYTORCH_KERNEL_CACHE_PATH="$scratch/torch-kernels"
    mkdir -p "$GSBM_SCRATCH_DIR" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX" \
        "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TORCHINDUCTOR_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"
    source scripts/mri_common.sh
    gsbm_environment
}
