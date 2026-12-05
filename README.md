# SV-T2M: Span-Verified Mask-and-Regenerate on LLaDA-8B

Research codebase for **SV-T2M** (Span-Verified Mask-and-Regenerate) on `GSAI-ML/LLaDA-8B-Instruct`.

## Stage 0 Status

Implemented and locally tested:
- Package skeleton (`pyproject.toml`, `src/sv_t2m/`, `tests/`)
- `ForwardMeter` (`sv_t2m.meter`): strict NFE accounting and budget enforcement
- Unshifted bidirectional MDM contract (`sv_t2m.models.contract`): `TokenSpec`, `MDMBatch` (copy-over invariants), `MDMAdapter` with sliced `lm_head` projection (no `[B, L, V]` logits materialization)
- ~1M-parameter `TinyMDM` (`sv_t2m.models.tiny_mdm`) matching LLaDA's unshifted bidirectional contract with RoPE, GQA, SwiGLU, and gradient checkpointing
- CLI (`sv-t2m env-report`, `sv-t2m doctor`)
- TACC Lonestar6 scripts (`scripts/tacc/`): `tacc_env.sh`, `setup_env.sh`, `download_hf.sh`, `env_check.slurm`, `vram_gate.slurm`, `vram_gate_probe.py`

## Local Setup & Tests (Mac)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/sv-t2m doctor --device cpu --gradient-checkpointing
```

## TACC Lonestar6 Setup (User-Submitted)

1. Copy/clone repo to `$WORK/sv_t2m/repo`.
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
4. Submit environment and 40 GB VRAM gates from `$WORK/sv_t2m/repo`:
   ```bash
   sbatch scripts/tacc/env_check.slurm
   sbatch scripts/tacc/vram_gate.slurm
   ```
