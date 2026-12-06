#!/bin/bash
#SBATCH -J sv-t2m-eval
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 08:00:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: Lonestar6 gpu-a100 compute node (3 independent 1-GPU processes on 1 node, no DDP).
# Evaluates Stage 4 methods at matched NFE budgets B in {16, 32, 64}:
#   GPU 0 -> sv_t2m
#   GPU 1 -> cdlm, then prism_frozen
#   GPU 2 -> scope, then divr
# Submit from $WORK/sv_t2m/repo:
#   sbatch scripts/tacc/stage4_eval.slurm
#
# Optional overrides:
#   SEED=0 TRAIN_DIR=$SV_T2M_RETAINED/stage4_train/latest TASKS=crb,humaneval_plus,mbpp_plus,countdown,gsm8k sbatch scripts/tacc/stage4_eval.slurm

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
require_job
enter_repo

[[ -f "$SV_T2M_HF_MODEL/config.json" ]] || die "Missing $SV_T2M_HF_MODEL/config.json"
[[ -f "$SV_T2M_DATA/manifest.json" ]] || die "Missing $SV_T2M_DATA/manifest.json"

SEED=${SEED:-0}
TASKS=${TASKS:-crb,humaneval_plus,mbpp_plus,countdown,gsm8k}
BUDGETS=${BUDGETS:-16,32,64}
SPLIT=${SPLIT:-test}
BATCH_SIZE=${BATCH_SIZE:-4}
MAX_EXAMPLES=${MAX_EXAMPLES:-}
DET_THRESHOLD=${DET_THRESHOLD:-0.5}

TRAIN_DIR=${TRAIN_DIR:-$SV_T2M_RETAINED/stage4_train/latest}
TRAIN_DIR=$(readlink -f "$TRAIN_DIR")
[[ -d "$TRAIN_DIR/sv_t2m/checkpoint" ]] || die "Missing checkpoint: $TRAIN_DIR/sv_t2m/checkpoint"
[[ -d "$TRAIN_DIR/cdlm/checkpoint" ]] || die "Missing checkpoint: $TRAIN_DIR/cdlm/checkpoint"
[[ -d "$TRAIN_DIR/scope/checkpoint" ]] || die "Missing checkpoint: $TRAIN_DIR/scope/checkpoint"

if [[ -z "${PRISM_PROBE_PATH:-}" ]]; then
    cand_prism=$(ls -t "$SV_T2M_RETAINED"/stage3_gate/*/prism_probe.pt 2>/dev/null | head -n1 || true)
    if [[ -n "$cand_prism" && -f "$cand_prism" ]]; then
        PRISM_PROBE_PATH=$cand_prism
    fi
fi

OUT=$SV_T2M_RETAINED/stage4_eval/seed${SEED}_${SLURM_JOB_ID}
mkdir -p "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

nvidia-smi --query-gpu=index,pci.bus_id,name,memory.total,driver_version --format=csv,noheader \
    | tee "$OUT/gpu_inventory.txt"
n_gpus=$(wc -l < "$OUT/gpu_inventory.txt")
[[ "$n_gpus" -ge 3 ]] || die "expected 3 A100 GPUs on gpu-a100 node, found $n_gpus"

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

EXTRA_ARGS=()
if [[ -n "$MAX_EXAMPLES" ]]; then
    EXTRA_ARGS+=(--max-examples "$MAX_EXAMPLES")
fi

run_eval_worker() {
    local gpu_idx=$1 label=$2 sampler=$3
    shift 3
    CUDA_VISIBLE_DEVICES=$gpu_idx PYTHONUNBUFFERED=1 "$SV_T2M_CLI" eval-baselines \
        --backbone llada \
        --model-dir "$MODEL_PATH" \
        --data-dir "$SV_T2M_DATA" \
        --tasks "$TASKS" \
        --split "$SPLIT" \
        --samplers "$sampler" \
        --budgets "$BUDGETS" \
        --batch-size "$BATCH_SIZE" \
        --max-prompt-tokens 384 \
        --max-new-tokens 128 \
        --max-draft-tokens 512 \
        --det-threshold "$DET_THRESHOLD" \
        --seed "$SEED" \
        --device cuda \
        --dtype bfloat16 \
        --out-dir "$OUT/$label" \
        "$@" \
        "${EXTRA_ARGS[@]}" \
        > "$OUT/$label.stdout.json" 2> "$OUT/$label.stderr.log"
}

run_gpu0() {
    run_eval_worker 0 sv_t2m sv_t2m --checkpoint-dir "$TRAIN_DIR/sv_t2m/checkpoint"
}

run_gpu1() {
    run_eval_worker 1 cdlm cdlm --checkpoint-dir "$TRAIN_DIR/cdlm/checkpoint"
    local prism_args=()
    if [[ -n "${PRISM_PROBE_PATH:-}" && -f "$PRISM_PROBE_PATH" ]]; then
        prism_args+=(--prism-probe-path "$PRISM_PROBE_PATH")
    fi
    run_eval_worker 1 prism_frozen prism_frozen "${prism_args[@]}"
}

run_gpu2() {
    run_eval_worker 2 scope scope --checkpoint-dir "$TRAIN_DIR/scope/checkpoint"
    local divr_args=()
    if [[ -f "$TRAIN_DIR/sv_t2m/checkpoint/span_detector.pt" ]]; then
        divr_args+=(--span-head-path "$TRAIN_DIR/sv_t2m/checkpoint/span_detector.pt")
    fi
    run_eval_worker 2 divr divr "${divr_args[@]}"
}

run_gpu0 &
pid0=$!
run_gpu1 &
pid1=$!
run_gpu2 &
pid2=$!

fail=0
wait "$pid0" || { echo "GPU 0 (sv_t2m) failed; logs:"; tail -n 30 "$OUT/sv_t2m.stderr.log"; fail=1; }
wait "$pid1" || { echo "GPU 1 (cdlm/prism_frozen) failed; logs:"; tail -n 30 "$OUT/cdlm.stderr.log" "$OUT/prism_frozen.stderr.log"; fail=1; }
wait "$pid2" || { echo "GPU 2 (scope/divr) failed; logs:"; tail -n 30 "$OUT/scope.stderr.log" "$OUT/divr.stderr.log"; fail=1; }
[[ "$fail" -eq 0 ]] || die "one or more Stage 4 evaluation workers failed"

"$SV_T2M_PY" - "$OUT" <<'EOF'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
rows = []
for method in ("sv_t2m", "cdlm", "scope", "prism_frozen", "divr"):
    p = out / method / "summaries.json"
    if p.is_file():
        rows.extend(json.loads(p.read_text()))

(out / "all_summaries.json").write_text(json.dumps(rows, indent=2) + "\n")
header = "| task | sampler | B | n | acc/pass@1 | hit@1 | clean_dmg | mean_nfe | wall_s |"
sep = "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
lines = [header, sep]
for r in rows:
    hit = f"{r['crb_hit_at_1']:.3f}" if r["crb_hit_at_1"] is not None else "-"
    dmg = f"{r['clean_damage_rate']:.3f}" if r["clean_damage_rate"] is not None else "-"
    lines.append(
        f"| {r['task']} | {r['sampler']} | {r['budget']} | {r['n_examples']} | "
        f"{r['accuracy']:.3f} | {hit} | {dmg} | {r['mean_realized_nfes']:.1f} | {r['wall_clock_s']:.1f} |"
    )
table = "\n".join(lines) + "\n"
(out / "results_table.md").write_text(table)
print(table)
EOF

{
    date -u +%FT%TZ
    echo "job $SLURM_JOB_ID"
    echo "seed $SEED"
    echo "train_dir $TRAIN_DIR"
    echo "commit $(git rev-parse HEAD)"
} > "$OUT/STAGE4_EVAL_DONE"
echo "STAGE 4 EVAL COMPLETE: $OUT"
