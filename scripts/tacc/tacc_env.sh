# Shared environment and guardrails for TACC Lonestar6 scripts.
# Source this file; do not execute it directly.

set -euo pipefail

die() { echo "ERROR: $*" >&2; exit 1; }

[[ -n "${WORK:-}" && -n "${SCRATCH:-}" ]] \
    || die "WORK and SCRATCH must be set (this script runs on TACC Lonestar6 only)"
if [[ "${TACC_SYSTEM:-}" != "ls6" && "$(hostname -f 2>/dev/null || hostname)" != *ls6* ]]; then
    die "not a Lonestar6 node (TACC_SYSTEM='${TACC_SYSTEM:-}', hostname='$(hostname)')"
fi

SV_T2M_WORK=${SV_T2M_WORK:-$WORK/sv_t2m}
SV_T2M_REPO=${SV_T2M_REPO:-$SV_T2M_WORK/repo}
SV_T2M_HF_ROOT=${SV_T2M_HF_ROOT:-$SV_T2M_WORK/hf}
SV_T2M_HF_MODEL=${SV_T2M_HF_MODEL:-$SV_T2M_HF_ROOT/LLaDA-8B-Instruct}
SV_T2M_DATA=${SV_T2M_DATA:-$SV_T2M_WORK/data}
SV_T2M_DATA_RAW=${SV_T2M_DATA_RAW:-$SV_T2M_DATA/raw}
SV_T2M_RETAINED=${SV_T2M_RETAINED:-$SV_T2M_WORK/retained}
SV_T2M_SCRATCH=${SV_T2M_SCRATCH:-$SCRATCH/sv_t2m}
SV_T2M_VENV=${SV_T2M_VENV:-$SV_T2M_SCRATCH/venv}
SV_T2M_PY=$SV_T2M_VENV/bin/python
SV_T2M_CLI=$SV_T2M_VENV/bin/sv-t2m

SV_T2M_ACCOUNT=${SV_T2M_ACCOUNT:-ASC26098}
SV_T2M_PARTITION=gpu-a100
SV_T2M_UV_VERSION=0.13.9
SV_T2M_UV_SHA256=a7fbaff2b9a271d85c1bdb540941090fd1ce011797b4abeb48e4dcd39c2471d5
SV_T2M_PYTHON_VERSION=3.14.7
SV_T2M_TORCH_VERSION=2.14.1+cu126
SV_T2M_TORCH_INDEX=https://download.pytorch.org/whl/cu126
SV_T2M_CUDA_RUNTIME=12.6
SV_T2M_MIN_DRIVER=560.35.05

export UV_CACHE_DIR=$SV_T2M_SCRATCH/uv-cache
export UV_PYTHON_INSTALL_DIR=$SV_T2M_SCRATCH/python
export PYTHONNOUSERSITE=1
export HF_HOME=$SV_T2M_SCRATCH/hf-cache

version_ge() {
    [[ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -1)" == "$2" ]]
}

# Compute-node guardrails: Slurm job, full gpu-a100 partition, single node, offline HF.
require_job() {
    [[ -n "${SLURM_JOB_ID:-}" ]] || die "model execution must run inside sbatch (never on a login node)"
    [[ "${SLURM_JOB_PARTITION:-}" == "$SV_T2M_PARTITION" ]] \
        || die "partition '${SLURM_JOB_PARTITION:-}' != '$SV_T2M_PARTITION' (avoid gpu-a100-small)"
    [[ "${SLURM_NNODES:-1}" == "1" ]] || die "multi-node jobs are disallowed (SLURM_NNODES=${SLURM_NNODES:-})"
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
}

enter_repo() {
    [[ -d "$SV_T2M_REPO/.git" ]] || die "$SV_T2M_REPO is not a git checkout"
    cd "$SV_T2M_REPO"
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && "$(cd "$SLURM_SUBMIT_DIR" && pwd -P)" != "$(pwd -P)" ]]; then
        die "submit jobs from $SV_T2M_REPO (submitted from $SLURM_SUBMIT_DIR)"
    fi
    [[ -x "$SV_T2M_PY" ]] || die "$SV_T2M_PY missing: run scripts/tacc/setup_env.sh on vm-small first"
    [[ -f "$SV_T2M_WORK/env/BUILD.txt" ]] || die "$SV_T2M_WORK/env/BUILD.txt missing: run scripts/tacc/setup_env.sh"
    echo "repo $(pwd -P) commit $(git rev-parse --short HEAD)"
}

# Pin a single GPU (default index 0, or explicit 2nd arg for 1-GPU-per-process jobs on a 3-GPU node).
select_gpu() {  # select_gpu <record_file> [gpu_index]
    command -v nvidia-smi >/dev/null || die "nvidia-smi not found: not a GPU node"
    [[ -z "${SV_T2M_GPU_SELECTED:-}" ]] || die "select_gpu already ran ($SV_T2M_GPU_SELECTED)"
    [[ -z "${CUDA_DEVICE_ORDER:-}" || "$CUDA_DEVICE_ORDER" == "PCI_BUS_ID" ]] \
        || die "CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER: expected PCI_BUS_ID"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID

    local req_idx="${2:-}"
    local sel how fields=index,pci.bus_id,uuid,name,memory.total,driver_version phys chosen
    if [[ -n "$req_idx" ]]; then
        sel="$req_idx"
        how="explicit GPU index $req_idx"
    elif [[ -z "${CUDA_VISIBLE_DEVICES+set}" ]]; then
        sel=0
        how="device 0 (no scheduler CUDA_VISIBLE_DEVICES)"
    else
        [[ -n "$CUDA_VISIBLE_DEVICES" && "$CUDA_VISIBLE_DEVICES" != "NoDevFiles" ]] \
            || die "no GPU assigned (CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES')"
        sel=${CUDA_VISIBLE_DEVICES%%,*}
        how="first device of CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    fi

    phys=$(nvidia-smi --query-gpu=$fields --format=csv,noheader) || die "nvidia-smi inventory failed"
    [[ -n "$phys" ]] || die "nvidia-smi lists no GPU"
    chosen=$(nvidia-smi -i "$sel" --query-gpu=$fields --format=csv,noheader 2>/dev/null) \
        || die "GPU '$sel' not in physical inventory"

    export CUDA_VISIBLE_DEVICES=$sel
    export SV_T2M_GPU_SELECTED=$sel
    mkdir -p "$(dirname "$1")"
    {
        echo "job ${SLURM_JOB_ID:-?} partition ${SLURM_JOB_PARTITION:-?} node $(hostname)"
        echo "physical GPUs ($fields): $(grep -c . <<< "$phys")"
        echo "$phys"
        echo "selection: $how"
        echo "selected: $chosen"
        echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER"
    } | tee "$1"
}

check_gpu() {
    command -v nvidia-smi >/dev/null || die "nvidia-smi not found"
    [[ -n "${SV_T2M_GPU_SELECTED:-}" ]] || die "select_gpu must run before check_gpu"
    local driver name
    driver=$(nvidia-smi -i "$SV_T2M_GPU_SELECTED" --query-gpu=driver_version --format=csv,noheader)
    name=$(nvidia-smi -i "$SV_T2M_GPU_SELECTED" --query-gpu=name --format=csv,noheader)
    echo "selected GPU $SV_T2M_GPU_SELECTED: $name; driver $driver"
    [[ "$name" == *A100* ]] || die "expected A100, found '$name'"
    [[ "$driver" =~ ^[0-9]+(\.[0-9]+)+$ ]] || die "cannot parse driver '$driver'"
    version_ge "$driver" "$SV_T2M_MIN_DRIVER" \
        || die "driver $driver < $SV_T2M_MIN_DRIVER for torch $SV_T2M_TORCH_VERSION"
}

check_torch_gpu() {
    "$SV_T2M_PY" -c "import sys, torch; n = torch.cuda.device_count(); \
name = torch.cuda.get_device_name(0) if n else ''; \
print('torch-visible CUDA devices:', n, name); \
sys.exit(0 if n == 1 and 'A100' in name else 1)" || die "PyTorch must see exactly 1 A100"
}
