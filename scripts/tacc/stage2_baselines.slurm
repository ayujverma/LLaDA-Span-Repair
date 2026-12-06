#!/bin/bash
#SBATCH -J sv-t2m-stage2
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 08:00:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: Lonestar6 gpu-a100 compute node (3 independent 1-GPU processes on 1 node, no DDP).
# GPU 0 -> ordinary, GPU 1 -> remdm_conf, GPU 2 -> span_t2m across B in {16, 32, 64}.
# Submit from $WORK/sv_t2m/repo:
#   sbatch scripts/tacc/stage2_baselines.slurm
#
# Optional overrides:
#   TASKS=crb,humaneval_plus,mbpp_plus,countdown,gsm8k MAX_EXAMPLES=100 sbatch scripts/tacc/stage2_baselines.slurm

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
require_job
enter_repo

[[ -f "$SV_T2M_HF_MODEL/config.json" ]] || die "Missing $SV_T2M_HF_MODEL/config.json"
[[ -f "$SV_T2M_DATA/manifest.json" ]] || die "Missing $SV_T2M_DATA/manifest.json: run bash scripts/tacc/download_data.sh on login node first"

TASKS=${TASKS:-crb,humaneval_plus,mbpp_plus,countdown,gsm8k}
BUDGETS=${BUDGETS:-16,32,64}
SPLIT=${SPLIT:-test}
BATCH_SIZE=${BATCH_SIZE:-4}
MAX_EXAMPLES=${MAX_EXAMPLES:-}

OUT=$SV_T2M_RETAINED/stage2_baselines/$SLURM_JOB_ID
mkdir -p "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

nvidia-smi --query-gpu=index,pci.bus_id,name,memory.total,driver_version --format=csv,noheader \
    | tee "$OUT/gpu_inventory.txt"
n_gpus=$(wc -l < "$OUT/gpu_inventory.txt")
[[ "$n_gpus" -ge 3 ]] || die "expected 3 A100 GPUs on gpu-a100 node, found $n_gpus"

# Stage HF weights once onto node-local /tmp when enough space is free to avoid 3x Lustre contention.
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
    echo "Staged model to $MODEL_PATH"
fi

EXTRA_ARGS=()
if [[ -n "$MAX_EXAMPLES" ]]; then
    EXTRA_ARGS+=(--max-examples "$MAX_EXAMPLES")
fi

run_worker() {
    local gpu_idx=$1 sampler=$2
    CUDA_VISIBLE_DEVICES=$gpu_idx PYTHONUNBUFFERED=1 "$SV_T2M_CLI" eval-baselines \
        --backbone llada \
        --model-dir "$MODEL_PATH" \
        --data-dir "$SV_T2M_DATA" \
        --tasks "$TASKS" \
        --split "$SPLIT" \
        --samplers "$sampler" \
        --budgets "$BUDGETS" \
        --batch-size "$BATCH_SIZE" \
        --max-new-tokens 128 \
        --max-draft-tokens 384 \
        --device cuda \
        --dtype bfloat16 \
        --out-dir "$OUT/$sampler" \
        "${EXTRA_ARGS[@]}" \
        > "$OUT/$sampler.stdout.json" 2> "$OUT/$sampler.stderr.log"
}

run_worker 0 ordinary &
pid0=$!
run_worker 1 remdm_conf &
pid1=$!
run_worker 2 span_t2m &
pid2=$!

fail=0
wait "$pid0" || { echo "ordinary (GPU 0) failed; tail log:"; tail -n 30 "$OUT/ordinary.stderr.log"; fail=1; }
wait "$pid1" || { echo "remdm_conf (GPU 1) failed; tail log:"; tail -n 30 "$OUT/remdm_conf.stderr.log"; fail=1; }
wait "$pid2" || { echo "span_t2m (GPU 2) failed; tail log:"; tail -n 30 "$OUT/span_t2m.stderr.log"; fail=1; }
[[ "$fail" -eq 0 ]] || die "one or more baseline workers failed"

"$SV_T2M_PY" - "$OUT" <<'EOF'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
rows = []
for sampler in ("ordinary", "remdm_conf", "span_t2m"):
    p = out / sampler / "summaries.json"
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
    echo "commit $(git rev-parse HEAD)"
} > "$OUT/STAGE2_BASELINES_DONE"
echo "STAGE 2 BASELINES COMPLETE: $OUT"
