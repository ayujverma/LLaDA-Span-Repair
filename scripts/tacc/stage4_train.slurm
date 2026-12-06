#!/bin/bash
#SBATCH -J sv-t2m-train
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: Lonestar6 gpu-a100 compute node (3 independent 1-GPU processes on 1 node, no DDP).
# GPU 0 -> sv_t2m, GPU 1 -> cdlm, GPU 2 -> scope.
# Submit from $WORK/sv_t2m/repo:
#   sbatch scripts/tacc/stage4_train.slurm
#
# Optional overrides:
#   SEED=1 MAX_UPDATES=400 TASKS=crb,countdown,gsm8k sbatch scripts/tacc/stage4_train.slurm

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
require_job
enter_repo

[[ -f "$SV_T2M_HF_MODEL/config.json" ]] || die "Missing $SV_T2M_HF_MODEL/config.json"
[[ -f "$SV_T2M_DATA/manifest.json" ]] || die "Missing $SV_T2M_DATA/manifest.json"

SEED=${SEED:-0}
MAX_UPDATES=${MAX_UPDATES:-400}
TASKS=${TASKS:-crb,countdown,gsm8k}
MAX_PER_TASK=${MAX_PER_TASK:-}
LORA_R=${LORA_R:-16}

OUT=$SV_T2M_RETAINED/stage4_train/seed${SEED}_${SLURM_JOB_ID}
mkdir -p "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

nvidia-smi --query-gpu=index,pci.bus_id,name,memory.total,driver_version --format=csv,noheader \
    | tee "$OUT/gpu_inventory.txt"
n_gpus=$(wc -l < "$OUT/gpu_inventory.txt")
[[ "$n_gpus" -ge 3 ]] || die "expected 3 A100 GPUs on gpu-a100 node, found $n_gpus"

# Stage HF weights once onto node-local /tmp to avoid 3x Lustre contention.
MODEL_PATH=$SV_T2M_HF_MODEL
TMP_MODEL="/tmp/sv_t2m_hf_${SLURM_JOB_ID}/LLaDA-8B-Instruct"
cleanup_tmp() { rm -rf "/tmp/sv_t2m_hf_${SLURM_JOB_ID}"; }
trap cleanup_tmp EXIT
avail_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc '0-9')
if [[ -n "$avail_gb" && "$avail_gb" -ge 25 ]]; then
    echo "Staging LLaDA-8B-Instruct to /tmp (${avail_gb}G free)..."
    mkdir -p "$(dirname "$TMP_MODEL")"
    cp -r "$SV_T2M_HF_MODEL" "$TMP_MODEL"
    MODEL_PATH=$TMP_MODEL
fi

# Auto-discover Stage 3 training rollouts & span head warm-start if available (never blocks if absent).
if [[ -z "${ROLLOUTS_PATH:-}" ]]; then
    cand_rollouts="$SV_T2M_RETAINED/rollouts/stage3_v1/train.jsonl"
    if [[ -s "$cand_rollouts" ]]; then
        ROLLOUTS_PATH=$cand_rollouts
    fi
fi
if [[ -z "${INIT_SPAN_HEAD:-}" ]]; then
    cand_head=$(ls -t "$SV_T2M_RETAINED"/stage3_gate/*/span_detector.pt 2>/dev/null | head -n1 || true)
    if [[ -n "$cand_head" && -f "$cand_head" ]]; then
        INIT_SPAN_HEAD=$cand_head
    fi
fi

echo "Stage 4 Train config: SEED=$SEED MAX_UPDATES=$MAX_UPDATES LORA_R=$LORA_R ROLLOUTS_PATH=${ROLLOUTS_PATH:-none} INIT_SPAN_HEAD=${INIT_SPAN_HEAD:-none}"

COMMON_ARGS=(
    --backbone llada
    --model-dir "$MODEL_PATH"
    --data-dir "$SV_T2M_DATA"
    --tasks "$TASKS"
    --max-updates "$MAX_UPDATES"
    --micro-batch-size 4
    --grad-accum-steps 4
    --lora-r "$LORA_R"
    --max-prompt-tokens 384
    --max-target-tokens 128
    --max-draft-tokens 512
    --ce-chunk-size 1024
    --seed "$SEED"
    --device cuda
    --dtype bfloat16
)
if [[ -n "$MAX_PER_TASK" ]]; then
    COMMON_ARGS+=(--max-per-task "$MAX_PER_TASK")
fi
if [[ -n "${ROLLOUTS_PATH:-}" && -f "$ROLLOUTS_PATH" ]]; then
    COMMON_ARGS+=(--rollouts-path "$ROLLOUTS_PATH")
fi

run_train_worker() {
    local gpu_idx=$1 method=$2
    shift 2
    CUDA_VISIBLE_DEVICES=$gpu_idx PYTHONUNBUFFERED=1 "$SV_T2M_CLI" train \
        --method "$method" \
        "${COMMON_ARGS[@]}" \
        "$@" \
        --out-dir "$OUT/$method" \
        > "$OUT/$method.summary.json" 2> "$OUT/$method.stderr.log"
}

SV_EXTRA=()
if [[ -n "${INIT_SPAN_HEAD:-}" && -f "$INIT_SPAN_HEAD" ]]; then
    SV_EXTRA+=(--init-span-head "$INIT_SPAN_HEAD")
fi

run_train_worker 0 sv_t2m "${SV_EXTRA[@]}" &
pid0=$!
run_train_worker 1 cdlm &
pid1=$!
run_train_worker 2 scope &
pid2=$!

fail=0
wait "$pid0" || { echo "sv_t2m (GPU 0) failed; tail log:"; tail -n 30 "$OUT/sv_t2m.stderr.log"; fail=1; }
wait "$pid1" || { echo "cdlm (GPU 1) failed; tail log:"; tail -n 30 "$OUT/cdlm.stderr.log"; fail=1; }
wait "$pid2" || { echo "scope (GPU 2) failed; tail log:"; tail -n 30 "$OUT/scope.stderr.log"; fail=1; }
[[ "$fail" -eq 0 ]] || die "one or more training workers failed"

ln -sfn "$OUT" "$SV_T2M_RETAINED/stage4_train/latest"
ln -sfn "$OUT" "$SV_T2M_RETAINED/stage4_train/latest_seed${SEED}"

"$SV_T2M_PY" - "$OUT" <<'EOF'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
print("| method | updates | corpus | rep_loss | mask_loss | det_loss | peak_gib |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for method in ("sv_t2m", "cdlm", "scope"):
    s = json.loads((out / method / "train_summary.json").read_text())
    m = s["last_metrics"]
    mem = s.get("memory", {})
    peak = mem.get("peak_allocated_gib")
    peak_str = f"{peak:.2f}" if isinstance(peak, (int, float)) else "-"
    print(
        f"| {method} | {s['updates']} | {s['corpus_size']} | "
        f"{m['loss_rep']:.4f} | {m['loss_mask']:.4f} | {m['loss_det']:.4f} | {peak_str} |"
    )
EOF

{
    date -u +%FT%TZ
    echo "job $SLURM_JOB_ID"
    echo "seed $SEED"
    echo "commit $(git rev-parse HEAD)"
} > "$OUT/STAGE4_TRAIN_DONE"
echo "STAGE 4 TRAIN COMPLETE: $OUT"
