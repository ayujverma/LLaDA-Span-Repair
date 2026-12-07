#!/bin/bash
#SBATCH -J sv-t2m-clean
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 05:00:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: Lonestar6 gpu-a100 compute node (3 independent 1-GPU processes on 1 node, no DDP).
# Runs all 3 follow-up evaluations in parallel in ~2.5 hours:
#   GPU 0 -> sv_t2m_frozen (frozen LLaDA-8B + Stage 3 3647914 span_detector.pt across all 5 tasks)
#   GPU 1 -> cdlm_crb (trained CDLM LoRA checkpoint on CRB using remdm_conf in-place remasking)
#   GPU 2 -> divr_frozen (DiVR on frozen LLaDA-8B + matched Stage 3 3647914 span_detector.pt across all 5 tasks)
#
# Submit from $WORK/sv_t2m/repo:
#   sbatch scripts/tacc/stage4_cleanup.slurm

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

FROZEN_HEAD=${FROZEN_HEAD:-$SV_T2M_RETAINED/stage3_gate/3647914/span_detector.pt}
[[ -f "$FROZEN_HEAD" ]] || die "Missing Stage 3 frozen span head: $FROZEN_HEAD"

TRAIN_DIR=${TRAIN_DIR:-$SV_T2M_RETAINED/stage4_train/latest}
TRAIN_DIR=$(readlink -f "$TRAIN_DIR")
CDLM_CKPT="$TRAIN_DIR/cdlm/checkpoint"
[[ -d "$CDLM_CKPT" ]] || die "Missing CDLM checkpoint: $CDLM_CKPT"

OUT=$SV_T2M_RETAINED/stage4_cleanup/seed${SEED}_${SLURM_JOB_ID}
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

run_worker() {
    local gpu_idx=$1 label=$2 tasks_arg=$3 sampler=$4
    shift 4
    CUDA_VISIBLE_DEVICES=$gpu_idx PYTHONUNBUFFERED=1 "$SV_T2M_CLI" eval-baselines \
        --backbone llada \
        --model-dir "$MODEL_PATH" \
        --data-dir "$SV_T2M_DATA" \
        --tasks "$tasks_arg" \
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

run_worker 0 sv_t2m_frozen "$TASKS" sv_t2m --span-head-path "$FROZEN_HEAD" &
pid0=$!
run_worker 1 cdlm_crb crb remdm_conf --checkpoint-dir "$CDLM_CKPT" &
pid1=$!
run_worker 2 divr_frozen "$TASKS" divr --span-head-path "$FROZEN_HEAD" &
pid2=$!

fail=0
wait "$pid0" || { echo "GPU 0 (sv_t2m_frozen) failed; tail log:"; tail -n 30 "$OUT/sv_t2m_frozen.stderr.log"; fail=1; }
wait "$pid1" || { echo "GPU 1 (cdlm_crb) failed; tail log:"; tail -n 30 "$OUT/cdlm_crb.stderr.log"; fail=1; }
wait "$pid2" || { echo "GPU 2 (divr_frozen) failed; tail log:"; tail -n 30 "$OUT/divr_frozen.stderr.log"; fail=1; }
[[ "$fail" -eq 0 ]] || die "one or more Stage 4 cleanup workers failed"

"$SV_T2M_PY" - "$OUT" <<'EOF'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
rows = []
for label in ("sv_t2m_frozen", "cdlm_crb", "divr_frozen"):
    p = out / label / "summaries.json"
    if p.is_file():
        for r in json.loads(p.read_text()):
            r["run_label"] = label
            rows.append(r)

(out / "all_summaries.json").write_text(json.dumps(rows, indent=2) + "\n")
header = "| label | task | sampler | B | n | acc/pass@1 | hit@1 | clean_dmg | mean_nfe | wall_s |"
sep = "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
lines = [header, sep]
for r in rows:
    hit = f"{r['crb_hit_at_1']:.3f}" if r["crb_hit_at_1"] is not None else "-"
    dmg = f"{r['clean_damage_rate']:.3f}" if r["clean_damage_rate"] is not None else "-"
    lines.append(
        f"| {r['run_label']} | {r['task']} | {r['sampler']} | {r['budget']} | {r['n_examples']} | "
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
    echo "frozen_head $FROZEN_HEAD"
    echo "cdlm_ckpt $CDLM_CKPT"
    echo "commit $(git rev-parse HEAD)"
} > "$OUT/STAGE4_CLEANUP_DONE"
echo "STAGE 4 CLEANUP COMPLETE: $OUT"
