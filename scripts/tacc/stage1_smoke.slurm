#!/bin/bash
#SBATCH -J sv-t2m-stage1
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:15:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: Lonestar6 gpu-a100 compute node (15-minute Stage 1 LLaDA-8B sampler smoke check).
# Submit from $WORK/sv_t2m/repo:
#   sbatch scripts/tacc/stage1_smoke.slurm

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
require_job
enter_repo

[[ -f "$SV_T2M_HF_MODEL/config.json" ]] \
    || die "Missing $SV_T2M_HF_MODEL/config.json"

OUT=$SV_T2M_RETAINED/stage1_smoke/$SLURM_JOB_ID
mkdir -p "$OUT"
select_gpu "$OUT/gpu_inventory.txt"
check_gpu 2>&1 | tee "$OUT/gpu.txt"
check_torch_gpu 2>&1 | tee -a "$OUT/gpu.txt"

"$SV_T2M_PY" -m pytest -q -p no:cacheprovider 2>&1 | tee "$OUT/pytest.txt"

PYTHONUNBUFFERED=1 "$SV_T2M_CLI" sample-smoke \
    --backbone llada \
    --model-dir "$SV_T2M_HF_MODEL" \
    --device cuda \
    --dtype bfloat16 \
    --budget 16 \
    --max-new-tokens 64 \
    --span-len 16 \
    --block-length 32 \
    > "$OUT/sample_smoke.json" 2> >(tee "$OUT/sample_smoke.stderr.log" >&2)

cat "$OUT/sample_smoke.json"

{
    date -u +%FT%TZ
    echo "job $SLURM_JOB_ID"
    echo "commit $(git rev-parse HEAD)"
} > "$OUT/STAGE1_SMOKE_PASSED"
echo "STAGE 1 SMOKE PASSED: $OUT"
