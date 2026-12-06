#!/bin/bash
# RUNS ON: Lonestar6 login node ONLY (internet access, no torch/GPU execution).
# Downloads HumanEval+, MBPP+, and GSM8K raw files into $WORK/sv_t2m/data/raw
# and builds deterministic JSONL splits + CRB + Countdown + SHA256 manifest in $WORK/sv_t2m/data.
#
# Usage (from $WORK/sv_t2m/repo on a login node):
#   bash scripts/tacc/download_data.sh

source "$(dirname "$(readlink -f "$0")")/tacc_env.sh"

[[ -z "${SLURM_JOB_ID:-}" ]] || die "download_data.sh runs on a login node (compute nodes lack outbound internet)"
[[ -x "$SV_T2M_CLI" ]] || die "$SV_T2M_CLI missing: run scripts/tacc/setup_env.sh on vm-small first"

mkdir -p "$SV_T2M_DATA_RAW" "$SV_T2M_DATA"

fetch() {
    local url=$1 dst=$2
    if [[ -s "$dst" ]]; then
        echo "cached $dst"
    else
        echo "downloading $url -> $dst"
        curl -fsSL -o "$dst.tmp" "$url"
        mv "$dst.tmp" "$dst"
    fi
}

fetch "https://github.com/evalplus/humanevalplus_release/releases/latest/download/HumanEvalPlus.jsonl.gz" \
      "$SV_T2M_DATA_RAW/HumanEvalPlus.jsonl.gz"
fetch "https://github.com/evalplus/mbppplus_release/releases/latest/download/MbppPlus.jsonl.gz" \
      "$SV_T2M_DATA_RAW/MbppPlus.jsonl.gz"
fetch "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl" \
      "$SV_T2M_DATA_RAW/gsm8k_train.jsonl"
fetch "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl" \
      "$SV_T2M_DATA_RAW/gsm8k_test.jsonl"

"$SV_T2M_CLI" prepare-data \
    --raw-dir "$SV_T2M_DATA_RAW" \
    --out-dir "$SV_T2M_DATA" \
    --seed 2026

echo "Data preparation complete: $SV_T2M_DATA/manifest.json"
echo "Next: sbatch scripts/tacc/stage2_baselines.slurm"
