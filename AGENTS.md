# AGENTS.md

## Repository — DL_Final/

- `configs/` — Configurations for models, datasets, and experiments.
- `instructions/` — Project instructions, requirements, and reference materials. Official course team instruction is instructions/project.pdf.
- `physics_jepa/` — Core JEPA implementation, training, and evaluation code.
- `scripts/` — Utility scripts, experiment launchers, and automation.
- `README.md` — Project overview and setup documentation.
- `requirements.txt` — Python dependencies.

## Workspace — /scratch/$USER/fall26/

Data, environments, checkpoints, and logs are stored separately under `/scratch/$USER/fall26/`.
 
- `code/` — Source repositories and development workspace, including DL_Final/.

- `data/` — Datasets and associated data files used for training and evaluation.

- `env/` — Python environments, dependencies, and container configurations.

- `checkpoints/` — Saved model weights and training states for recovery and evaluation.

- `logs/` — Training logs, experiment outputs, diagnostics, and execution records.

## Agent Instructions

At the beginning of a session, locate and read the instructions at DL_Final/instructions for general context and constraints.

When you write any major run scripts remember to keep WANDB on by default.

Respect the existing project structure.

## Slurm Submission Hints

Slurm batch jobs need to source `scripts/env_setup.sh` explicitly to load the project's Apptainer environment. The interactive Bash activation hook only runs in terminal sessions.

Open OnDemand can also pass `SLURM_GET_USER_ENV=1` to `sbatch`, causing the job to stop before the script runs with “user env retrieval failed requeued held.” The `scripts/active_matter/submit_gpu_smoke.sh` launcher clears the inherited login-environment flags and submits with `--export=ALL`.
