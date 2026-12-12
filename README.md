# Deep Learning Final Project

This repository contains our final project for NYU Deep Learning, Fall 2026. We study how anti-collapse regularization affects the representations learned by a JEPA on The Well's Active Matter dataset. See the [course brief](instructions/project.pdf) for the experiment requirements.

## V7 submission

The [FSZ seed-137 package](results/v7/README.md) contains the frozen encoder, the submission embeddings, the official scoring receipt and the reproduction instructions.

## Instructions

Every thing that has been published in the course announcements and assignments area are documented in `instructions/`.

## Installation

1. Activate a Python 3.10+ environment with CUDA-enabled PyTorch and matching torchvision. From the repository root, install the remaining dependencies.

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Set the parent directory for The Well datasets and download Active Matter.

   ```bash
   export THE_WELL_DATA_DIR=/path/to/the_well
   hf download polymathic-ai/active_matter --repo-type dataset \
     --local-dir "$THE_WELL_DATA_DIR/active_matter"
   ```

The [original baseline README](docs/README_Original.md) is archived in `docs/`.

## Documentations

See the [baseline runtime settings](docs/init_baseline_runtime_settings.md) for baseline launch commands, evaluation details, and saved artifacts.
