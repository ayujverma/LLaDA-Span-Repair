#!/bin/bash
#SBATCH -J sv-t2m-stage3
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: Lonestar6 gpu-a100 compute node (1 GPU).
# Stage 3 Early Gate:
#   1. Collects on-policy LLaDA-8B rollouts (train + held-out val) on crb, countdown, gsm8k.
#   2. Trains g_m span detector head + PRISM token probe on train rollouts.
#   3. Evaluates g_m vs PRISM vs raw token probabilities on held-out from-scratch & CRB rollouts.
#
# Submit from $WORK/sv_t2m/repo:
#   sbatch scripts/tacc/stage3_detector_gate.slurm

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
require_job
enter_repo

[[ -f "$SV_T2M_HF_MODEL/config.json" ]] || die "Missing $SV_T2M_HF_MODEL/config.json"
[[ -f "$SV_T2M_DATA/manifest.json" ]] || die "Missing $SV_T2M_DATA/manifest.json"

OUT=$SV_T2M_RETAINED/stage3_gate/$SLURM_JOB_ID
ROLLOUT_DIR=${ROLLOUT_DIR:-$SV_T2M_RETAINED/rollouts/stage3_v1}
mkdir -p "$OUT" "$ROLLOUT_DIR"

select_gpu "$OUT/gpu_inventory.txt"
check_gpu 2>&1 | tee "$OUT/gpu.txt"
check_torch_gpu 2>&1 | tee -a "$OUT/gpu.txt"

MODEL_PATH=$SV_T2M_HF_MODEL
TMP_MODEL="/tmp/sv_t2m_hf_${SLURM_JOB_ID}/LLaDA-8B-Instruct"
cleanup_tmp() { rm -rf "/tmp/sv_t2m_hf_${SLURM_JOB_ID}"; }
trap cleanup_tmp EXIT
avail_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc '0-9')
if [[ -n "$avail_gb" && "$avail_gb" -ge 25 ]]; then
    mkdir -p "$(dirname "$TMP_MODEL")"
    cp -r "$SV_T2M_HF_MODEL" "$TMP_MODEL"
    MODEL_PATH=$TMP_MODEL
fi

MAX_TRAIN=${MAX_TRAIN:-250}
MAX_VAL=${MAX_VAL:-150}
TASKS=${TASKS:-crb,countdown,gsm8k}

if [[ ! -s "$ROLLOUT_DIR/train.jsonl" || ! -s "$ROLLOUT_DIR/val.jsonl" ]]; then
    PYTHONUNBUFFERED=1 "$SV_T2M_CLI" collect-rollouts \
        --backbone llada \
        --model-dir "$MODEL_PATH" \
        --data-dir "$SV_T2M_DATA" \
        --tasks "$TASKS" \
        --splits train,val \
        --max-train "$MAX_TRAIN" \
        --max-val "$MAX_VAL" \
        --batch-size 4 \
        --draft-nfes 32 \
        --max-new-tokens 128 \
        --max-draft-tokens 384 \
        --span-len 16 \
        --block-length 32 \
        --cf-steps 8 \
        --device cuda \
        --dtype bfloat16 \
        --out-dir "$ROLLOUT_DIR" \
        > "$OUT/collect_rollouts.json" 2> >(tee "$OUT/collect_rollouts.stderr.log" >&2)
else
    echo "Reusing existing rollouts in $ROLLOUT_DIR"
fi

PYTHONUNBUFFERED=1 "$SV_T2M_CLI" detector-gate \
    --backbone llada \
    --model-dir "$MODEL_PATH" \
    --rollouts-dir "$ROLLOUT_DIR" \
    --batch-size 4 \
    --epochs 20 \
    --lr 1e-3 \
    --weight-decay 5e-2 \
    --mlp-hidden 128 \
    --pooling mil \
    --dropout 0.2 \
    --device cuda \
    --dtype bfloat16 \
    --out-dir "$OUT" \
    > "$OUT/gate_report.stdout.json" 2> >(tee "$OUT/detector_gate.stderr.log" >&2)

"$SV_T2M_PY" - "$OUT/gate_report.json" <<'EOF'
import json
import sys
from pathlib import Path

rep = json.loads(Path(sys.argv[1]).read_text())
print("gate_passed:", rep["gate_passed"])
print("checks:", json.dumps(rep["checks"], indent=2))
for split_name, methods in rep["results"].items():
    print(f"\n=== {split_name} ===")
    print("| method | span_auroc | span_hit@1 | draft_auroc_max | draft_auroc_nor | clean_fp@0.5 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for m, d in methods.items():
        def fmt(k):
            v = d.get(k)
            return f"{v:.3f}" if isinstance(v, float) else "-"
        print(f"| {m} | {fmt('span_auroc')} | {fmt('span_hit_at_1')} | {fmt('draft_auroc_max')} | {fmt('draft_auroc_noisy_or')} | {fmt('clean_fp_rate_at_0_5')} |")
EOF

if "$SV_T2M_PY" -c "import json, sys; sys.exit(0 if json.loads(open(sys.argv[1]).read())['gate_passed'] else 1)" "$OUT/gate_report.json"; then
    {
        date -u +%FT%TZ
        echo "job $SLURM_JOB_ID"
        echo "commit $(git rev-parse HEAD)"
    } > "$OUT/STAGE3_GATE_PASSED"
    echo "STAGE 3 GATE PASSED: $OUT"
else
    echo "STAGE 3 GATE DID NOT PASS ALL CHECKS (inspect $OUT/gate_report.json)"
fi
