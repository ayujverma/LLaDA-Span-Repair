# SV-T2M: Span-Verified Mask-and-Regenerate on LLaDA-8B

Research codebase for **SV-T2M** (Span-Verified Mask-and-Regenerate) on `GSAI-ML/LLaDA-8B-Instruct`.

## Status

- **Stage 0 (complete, verified on Mac + Lonestar6 A100):**
  - Package skeleton (`pyproject.toml`, `src/sv_t2m/`, `tests/`)
  - `ForwardMeter` (`sv_t2m.meter`): strict NFE accounting and budget enforcement
  - Unshifted bidirectional MDM contract (`sv_t2m.models.contract`): `TokenSpec`, `MDMBatch` (copy-over invariants), `MDMAdapter` with sliced `lm_head`
  - ~1M-parameter `TinyMDM` (`sv_t2m.models.tiny_mdm`)
  - TACC Lonestar6 scripts (`scripts/tacc/`) + `env_check.slurm` + `vram_gate.slurm` (`17.346 GiB` peak allocated at `L=512, micro_batch=4`)
- **Stage 1 (complete locally, ready for TACC smoke):**
  - `LLaDA-8B-Instruct` adapter (`sv_t2m.models.llada`): `transformers 5.x` compatibility shim, `llada:whole_layer` activation checkpointing, PEFT LoRA excluding `model.transformer.ff_out`, and `ff_out` head-skip hook
  - NFE-matched samplers (`sv_t2m.sampling`): `OrdinarySampler`, `ReMDMConfSampler` (`ReMDM-conf` / `T2M`), and `SpanT2MSampler` (`Span-T2M` whole-block `[MASK]` wipe with zero-extra-NFE span scoring)
  - `sv-t2m sample-smoke` CLI + `scripts/tacc/stage1_smoke.slurm`

## Local Setup & Tests (Mac)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/sv-t2m doctor --device cpu --gradient-checkpointing
.venv/bin/sv-t2m sample-smoke --backbone tiny --device cpu --budget 16 --max-new-tokens 16
```

## TACC Lonestar6 Setup (User-Submitted)

1. Clone repo to `$WORK/sv_t2m/repo`.
2. Build venv on `$SCRATCH` inside an interactive `vm-small` session:
   ```bash
   idev -A ASC26098 -p vm-small -N 1 -n 1 -t 00:30:00
   bash $WORK/sv_t2m/repo/scripts/tacc/setup_env.sh
   exit
   ```
3. Download `GSAI-ML/LLaDA-8B-Instruct` on the login node (no `torch` import/GPU use):
   ```bash
   cd $WORK/sv_t2m/repo
   bash scripts/tacc/download_hf.sh
   ```
4. Submit checks from `$WORK/sv_t2m/repo`:
   ```bash
   sbatch scripts/tacc/env_check.slurm
   sbatch scripts/tacc/vram_gate.slurm
   sbatch scripts/tacc/stage1_smoke.slurm
   ```
