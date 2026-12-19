# Matched SIGReg environment

The original OOD launcher is preserved in [run-sigreg.sbatch](run-sigreg.sbatch).
Container: `/share/apps/images/ubuntu-20.04.1.sif`; read-only project overlay
`/scratch/jf4421/dl_jepa/dl_jepa.ext3`; Python executable
`/ext3/envs/dl_jepa/bin/python`. The Slurm log path indicates Python 3.11;
the exact patch version and complete dependency versions were not captured.
The preflight terminal reported PyTorch 2.7.1+cu126. The GPU log records
two NVIDIA A100-SXM4-40GB GPUs (40960 MiB each), driver 610.43.02,
and NVIDIA-SMI CUDA UMD 13.3 (distinct from PyTorch's CUDA build 12.6).
Run metadata records BF16 and math attention, and the startup profile
selected microbatch 64. W&B ran offline.

The original V7 run used PyTorch 2.9.1+cu130 under a different image/overlay.
The two frame-pack metadata hashes and observation-cache hashes differ.
The OOD preflight verified compatible shapes and observation metadata;
channel means differed by at most 1.40e-12 and channel scales were identical.
Cache bytes and complete dependency equivalence have not been verified.
These are limitations of this cross-account comparison, not evidence of an
exact environment/data reproduction.
