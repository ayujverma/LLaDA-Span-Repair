# SV-T2M: Span-Verified Mask-and-Regenerate on LLaDA-8B

Research codebase for **SV-T2M** (Span-Verified Mask-and-Regenerate) on `GSAI-ML/LLaDA-8B-Instruct`.

## Status

- **Stage 0 (complete, verified on Mac + Lonestar6 A100):**
  - Package skeleton, `ForwardMeter`, unshifted bidirectional `MDMAdapter`, ~1M `TinyMDM`, `env_check.slurm`, `vram_gate.slurm` (`17.346 GiB` peak VRAM at `L=512, micro_batch=4`).
- **Stage 1 (complete, verified on Mac + Lonestar6 A100 `3647018`):**
  - `LLaDA-8B-Instruct` adapter (`sv_t2m.models.llada`) + `OrdinarySampler`, `ReMDMConfSampler`, and `SpanT2MSampler` at matched NFEs (`~0.4–0.6s` per 16-NFE sample on A100).
- **Stage 2 (complete locally, ready for TACC data prep + baseline sweeps):**
  - Benchmark loaders & generators (`sv_t2m.data`): `CRB`, `HumanEval+`, `MBPP+`, `Countdown` (3–4 numbers), `GSM8K`.
  - Strict verifiers (`sv_t2m.eval.verifiers`): AST exact-rational Countdown, GSM8K canonical decimal, subprocess-isolated Python sandbox with timeouts, CRB localization `Hit@1` & clean-draft damage.
  - NFE-matched evaluator (`sv_t2m.eval.runner`), `sv-t2m prepare-data`, `sv-t2m eval-baselines`, `scripts/tacc/download_data.sh`, and 3-GPU single-node `scripts/tacc/stage2_baselines.slurm`.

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
# On login node: download & prepare datasets into $WORK/sv_t2m/data
cd "$WORK/sv_t2m/repo"
bash scripts/tacc/download_data.sh

# On compute node (uses 3 A100 GPUs on 1 node, 1 GPU per sampler):
sbatch scripts/tacc/stage2_baselines.slurm
```
