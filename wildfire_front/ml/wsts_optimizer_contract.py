"""Explicit next-campaign optimizer choices and observed runtime provenance."""
PINNED_ADAMW_KWARGS = {
    "lr": 0.001, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01,
    "amsgrad": False, "maximize": False, "foreach": False, "capturable": False,
    "differentiable": False, "fused": False,
}


def training_environment():
    import importlib.metadata
    import platform
    import sys

    import torch

    versions = {}
    for package in ("torch", "torchvision", "numpy", "scikit-learn", "h5py", "einops"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": sys.version, "platform": platform.platform(), "packages": versions,
        "torch_cuda_build": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "environment_locked": False,
    }
