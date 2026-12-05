#!/bin/bash
#SBATCH -J sv-t2m-vramgate
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:05:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: Lonestar6 gpu-a100 compute node (5-minute VRAM budget gate).
# Submit from $WORK/sv_t2m/repo:
#   sbatch scripts/tacc/vram_gate.slurm
#
# Checks peak VRAM < 28 GiB on 40 GB A100 at L=512, micro_batch=4 with
# bf16 LLaDA-8B-Instruct + LoRA r=16 + gradient checkpointing + sliced lm_head
# + no_grad Pass 1 + sequential .backward().

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
require_job
enter_repo

[[ -f "$SV_T2M_HF_MODEL/config.json" ]] \
    || die "Missing $SV_T2M_HF_MODEL/config.json: run scripts/tacc/download_hf.sh on login node first"

OUT=$SV_T2M_RETAINED/vram_gate/$SLURM_JOB_ID
mkdir -p "$OUT"
select_gpu "$OUT/gpu_inventory.txt"
check_gpu 2>&1 | tee "$OUT/gpu.txt"
check_torch_gpu 2>&1 | tee -a "$OUT/gpu.txt"

"$SV_T2M_PY" scripts/tacc/vram_gate_probe.py \
    --model-dir "$SV_T2M_HF_MODEL" \
    --seq-len 512 \
    --micro-batch 4 \
    --lora-r 16 \
    --max-peak-gib 28.0 \
    --out "$OUT/vram_gate.json" 2>&1 | tee "$OUT/vram_gate.log"

{
    date -u +%FT%TZ
    echo "job $SLURM_JOB_ID"
    echo "commit $(git rev-parse HEAD)"
} > "$OUT/VRAM_GATE_PASSED"
echo "VRAM GATE PASSED: $OUT"
