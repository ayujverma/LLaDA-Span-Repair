#!/bin/bash
# RUNS ON: Lonestar6 interactive compute session (never run torch builds on login node):
#   idev -A ASC26098 -p vm-small -N 1 -n 1 -t 00:30:00
#   bash $WORK/sv_t2m/repo/scripts/tacc/setup_env.sh
#
# Creates $SCRATCH/sv_t2m/venv with uv, CPython 3.14.7, torch 2.14.1+cu126,
# transformers, peft, accelerate, pytest, and editable sv-t2m.

source "$(dirname "$(readlink -f "$0")")/tacc_env.sh"

cd "$SV_T2M_REPO"
[[ ! -e "$SV_T2M_VENV" ]] || die "$SV_T2M_VENV already exists; move it aside before rebuilding"

TOOLS=$SV_T2M_WORK/tools/uv-$SV_T2M_UV_VERSION
UV=$TOOLS/uv
if [[ ! -x "$UV" ]]; then
    mkdir -p "$TOOLS"
    TGZ=$TOOLS/uv-x86_64-unknown-linux-gnu.tar.gz
    curl -fsSL -o "$TGZ" \
        "https://github.com/astral-sh/uv/releases/download/$SV_T2M_UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz"
    got=$(sha256sum "$TGZ" | cut -d' ' -f1)
    [[ "$got" == "$SV_T2M_UV_SHA256" ]] || die "uv sha256 mismatch: $got != $SV_T2M_UV_SHA256"
    tar -xzf "$TGZ" -C "$TOOLS" --strip-components=1
fi
"$UV" --version

mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$SV_T2M_SCRATCH/runs" "$SV_T2M_RETAINED" "$SV_T2M_REPO/runs/slurm"
"$UV" python install "$SV_T2M_PYTHON_VERSION"
"$UV" venv --python "$SV_T2M_PYTHON_VERSION" --python-preference only-managed "$SV_T2M_VENV"

# Install pinned CUDA 12.6 torch wheel first (R570 driver compatible; avoid cu13+ builds).
"$UV" pip install --python "$SV_T2M_PY" --index-url "$SV_T2M_TORCH_INDEX" "torch==$SV_T2M_TORCH_VERSION"

# Pin torch so project install does not replace the cu126 wheel.
CONSTRAINT=$SV_T2M_SCRATCH/torch-constraint.txt
echo "torch==$SV_T2M_TORCH_VERSION" > "$CONSTRAINT"
"$UV" pip install --python "$SV_T2M_PY" -c "$CONSTRAINT" -e ".[dev]"

mkdir -p "$SV_T2M_WORK/env"
"$UV" pip freeze --python "$SV_T2M_PY" > "$SV_T2M_WORK/env/freeze.txt"
"$SV_T2M_PY" -c "import sys, platform; print(sys.version); print(platform.platform())" \
    | tee "$SV_T2M_WORK/env/python.txt"
{
    echo "built $(date -u +%FT%TZ) on $(hostname)"
    echo "uv $("$UV" --version)"
    echo "repo commit $(git rev-parse HEAD)"
    echo "torch $SV_T2M_TORCH_VERSION (CUDA $SV_T2M_CUDA_RUNTIME)"
} > "$SV_T2M_WORK/env/BUILD.txt"
cat "$SV_T2M_WORK/env/BUILD.txt"
echo "Setup complete. Next on login node: bash scripts/tacc/download_hf.sh"
