import random
import os
import numpy as np
import torch


def seed_everything(seed: int, log: bool = True):
    """
    Best-effort reproducibility for training. Does not change model logic.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # cudnn: benchmark picks nondeterministic fast paths; must be False for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # TF32 on Ampere+ can add variance; disable for stricter bitwise reproducibility attempts
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False

    # CuBLAS workspace for deterministic matmul on CUDA (safe default when unset)
    if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    # Prefer deterministic CUDA ops where implemented; warn instead of hard-fail on unsupported ops
    if hasattr(torch, "use_deterministic_algorithms"):
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)

    if log:
        log_determinism_state(seed)


def log_determinism_state(seed: int):
    tf32_mm = getattr(torch.backends.cuda, "matmul", None)
    tf32_mm_s = getattr(tf32_mm, "allow_tf32", None) if tf32_mm else None
    print(
        "[determinism] "
        f"seed={seed} "
        f"cudnn.deterministic={torch.backends.cudnn.deterministic} "
        f"cudnn.benchmark={torch.backends.cudnn.benchmark} "
        f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32} "
        f"cuda.matmul.allow_tf32={tf32_mm_s} "
        f"CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG', '')!r} "
        f"torch_det_algorithms_warn_only=True"
    )


def dataloader_worker_init_fn(worker_id: int, base_seed: int):
    """Per-worker seeds when DataLoader num_workers > 0."""
    wseed = (base_seed + worker_id) % (2**32)
    random.seed(wseed)
    np.random.seed(wseed)
    torch.manual_seed(wseed)
