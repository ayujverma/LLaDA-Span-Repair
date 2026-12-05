#!/bin/bash
#SBATCH -J sv-t2m-envcheck
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:15:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: Lonestar6 gpu-a100 compute node. Submit from $WORK/sv_t2m/repo:
#   sbatch scripts/tacc/env_check.slurm

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
require_job
enter_repo

OUT=$SV_T2M_RETAINED/env_check/$SLURM_JOB_ID
mkdir -p "$OUT"
select_gpu "$OUT/gpu_inventory.txt"
check_gpu 2>&1 | tee "$OUT/gpu.txt"
check_torch_gpu 2>&1 | tee -a "$OUT/gpu.txt"
cp "$SV_T2M_WORK/env/freeze.txt" "$SV_T2M_WORK/env/BUILD.txt" "$OUT/"

"$SV_T2M_PY" - "$OUT/torch_check.json" "$SV_T2M_HF_MODEL" <<'EOF'
import json
import os
import sys
from pathlib import Path
import torch

hf_dir = Path(sys.argv[2])
props = torch.cuda.get_device_properties(0)
checks = {
    "cuda_available": torch.cuda.is_available(),
    "one_visible_gpu": torch.cuda.device_count() == 1,
    "a100": "A100" in props.name,
    "compute_capability_8_0": (props.major, props.minor) == (8, 0),
    "sm_80_in_arch_list": "sm_80" in torch.cuda.get_arch_list(),
    "bf16_supported": torch.cuda.is_bf16_supported(),
    "memory_at_least_39_gb": props.total_memory >= 39e9,
    "hf_offline_enabled": os.environ.get("HF_HUB_OFFLINE") == "1",
    "hf_config_present": (hf_dir / "config.json").is_file(),
}
out = {
    "checks": checks,
    "passed": all(checks.values()),
    "torch": torch.__version__,
    "cuda_runtime": torch.version.cuda,
    "device_name": props.name,
    "total_memory_bytes": props.total_memory,
}
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
sys.exit(0 if out["passed"] else 1)
EOF

"$SV_T2M_PY" -m pytest -q -p no:cacheprovider 2>&1 | tee "$OUT/pytest.txt"
"$SV_T2M_CLI" doctor --device cuda --dtype bfloat16 --gradient-checkpointing 2>&1 | tee "$OUT/doctor.txt"

{
    date -u +%FT%TZ
    echo "job $SLURM_JOB_ID"
    echo "commit $(git rev-parse HEAD)"
} > "$OUT/ENV_CHECK_PASSED"
echo "ENV CHECK PASSED: $OUT"
