#!/bin/bash
# RUNS ON: Lonestar6 login node ONLY (internet access, no torch import, no GPU use).
# Downloads GSAI-ML/LLaDA-8B-Instruct into $WORK/sv_t2m/hf/LLaDA-8B-Instruct
# and writes a SHA256 manifest so compute jobs can verify and run with HF_HUB_OFFLINE=1.
#
# Usage (from $WORK/sv_t2m/repo on a login node):
#   bash scripts/tacc/download_hf.sh

source "$(dirname "$(readlink -f "$0")")/tacc_env.sh"

[[ -z "${SLURM_JOB_ID:-}" ]] || die "download_hf.sh runs on a login node (compute nodes lack outbound internet)"
[[ -x "$SV_T2M_PY" ]] || die "$SV_T2M_PY missing: run scripts/tacc/setup_env.sh on vm-small first"

MODEL_ID=${1:-GSAI-ML/LLaDA-8B-Instruct}
DEST=${2:-$SV_T2M_HF_MODEL}
mkdir -p "$DEST"

export HF_HUB_OFFLINE=0
"$SV_T2M_PY" - "$MODEL_ID" "$DEST" <<'EOF'
import json
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

model_id = sys.argv[1]
dest = Path(sys.argv[2])
path = snapshot_download(
    repo_id=model_id,
    local_dir=str(dest),
    ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
)
cfg = dest / "config.json"
if not cfg.exists():
    raise SystemExit(f"missing config.json after download in {dest}")
weights = sorted(p.name for p in dest.glob("*.safetensors"))
if not weights:
    raise SystemExit(f"no .safetensors shards found in {dest}")
print(json.dumps({"model_id": model_id, "local_dir": path, "safetensors_count": len(weights)}, indent=2))
EOF

MANIFEST="$SV_T2M_HF_ROOT/$(basename "$DEST").sha256"
(cd "$DEST" && find . -maxdepth 2 -type f ! -path './.cache/*' | sort | xargs sha256sum) > "$MANIFEST"
echo "Wrote SHA256 manifest: $MANIFEST ($(wc -l < "$MANIFEST") files)"
echo "Next: sbatch scripts/tacc/env_check.slurm"
