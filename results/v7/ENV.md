# V7 environment

The archived NYU OOD run used the CUDA 13.0.1 and cuDNN 9.13.0 Ubuntu 24.04.3 Apptainer image with the course PyTorch overlay and the project dependencies. Its training allocation used two NVIDIA A100-SXM4-40GB GPUs. The embedding export used one A100.

| Dependency | Recorded version |
| --- | --- |
| Python | 3.13.11 |
| PyTorch | 2.9.1+cu130 |
| torchvision | 0.24.1+cu130 |
| NumPy | 2.3.5 |
| scikit-learn | 1.8.0 |
| h5py | 3.16.0 |
| OmegaConf | 2.3.1 |
| timm | 1.0.31 |
| W&B | 0.31.2 |

Activate the project environment or install CUDA-enabled PyTorch and torchvision, then install the [project dependencies](../../requirements.txt). Set `THE_WELL_DATA_DIR` to the directory containing the official The Well `active_matter` dataset. The training commands use the train and validation frame caches. The scorer reads official dataset metadata to verify sample IDs and labels.
