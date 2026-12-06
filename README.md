# SV-T2M: Span-Verified Mask-and-Regenerate on LLaDA-8B

Research codebase for **SV-T2M** (Span-Verified Mask-and-Regenerate) on `GSAI-ML/LLaDA-8B-Instruct`.

## Status

- **Stage 0 (complete, verified on Mac + Lonestar6 A100):**
  - Package skeleton, `ForwardMeter`, unshifted bidirectional `MDMAdapter`, ~1M `TinyMDM`, `env_check.slurm`, `vram_gate.slurm` (`17.346 GiB` peak VRAM at `L=512, micro_batch=4`).
- **Stage 1 (complete, verified on Mac + Lonestar6 A100 `3647018`):**
  - `LLaDA-8B-Instruct` adapter (`sv_t2m.models.llada`) + `OrdinarySampler`, `ReMDMConfSampler`, and `SpanT2MSampler` at matched NFEs.
- **Stage 2 (complete locally & verified on Lonestar6 50-example sweep `3647407`):**
  - Datasets & builders (`sv_t2m.data`): `CRB`, `HumanEval+`, `MBPP+`, `Countdown`, `GSM8K`.
  - Verifiers & NFE-matched evaluator (`sv_t2m.eval`), `scripts/tacc/download_data.sh`, `scripts/tacc/stage2_baselines.slurm`.
- **Stage 3 (complete locally & verified on Lonestar6 A100):**
  - Zero-extra-NFE `SpanDetectorHead` (`g_m`) + `PRISMTokenProbe` baseline + `AUROC`/`Hit@1` metrics (`sv_t2m.detector`).
  - On-policy & counterfactual span rollout collector (`sv-t2m collect-rollouts`) + Stage 3 comparator (`sv-t2m detector-gate`).
  - `scripts/tacc/stage3_detector_gate.slurm` (1-GPU A100 early gate verifying `g_m` beats raw token probs & `PRISM` on held-out from-scratch & CRB rollouts).
- **Stage 4 (complete locally, ready for TACC training & NFE-matched evaluation):**
  - `sv_t2m.training`: `SV-T2M` joint trainer (`L_det` + `L_rep` on multi-block/on-policy imperfect drafts + `L_mask` regularization) with sequential `.backward()`, sliced `lm_head`, and LoRA `r=16`, alongside `CDLM` and `SCOPE` trainers.
  - `PRISMTokenRemaskSampler`, `DiVRSearchSampler`, and trained `SV-T2M` evaluation across `CRB`, `HumanEval+`, `MBPP+`, `Countdown`, `GSM8K` at `B ∈ {16, 32, 64}`.
  - `scripts/tacc/stage4_train.slurm` (3-GPU single-node training) and `scripts/tacc/stage4_eval.slurm` (3-GPU single-node NFE-matched evaluation).

## Local Setup & Tests (Mac)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/sv-t2m doctor --device cpu --gradient-checkpointing
.venv/bin/sv-t2m sample-smoke --backbone tiny --device cpu --budget 16 --max-new-tokens 16
```

## TACC Lonestar6 Commands (User-Submitted)

```bash
cd "$WORK/sv_t2m/repo"
bash scripts/tacc/download_data.sh             # login node
sbatch scripts/tacc/stage2_baselines.slurm     # 3-GPU single-node baseline sweep
sbatch scripts/tacc/stage3_detector_gate.slurm # 1-GPU Stage 3 early detector gate
sbatch scripts/tacc/stage4_train.slurm         # 3-GPU single-node Stage 4 training (sv_t2m, cdlm, scope)
sbatch scripts/tacc/stage4_eval.slurm          # 3-GPU single-node Stage 4 NFE-matched evaluation
```
