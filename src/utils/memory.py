"""GPU memory management utilities.

Adapted from hallucination-detection project for managing memory
during attention weight extraction in step-by-step generation.
"""

import gc
import logging
from typing import Dict
from contextlib import contextmanager

import torch

logger = logging.getLogger(__name__)


def clear_gpu_memory() -> None:
    """Clear GPU memory cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def get_gpu_memory_info(device_id: int = 0) -> Dict[str, float]:
    """Get GPU memory usage info in GB."""
    if not torch.cuda.is_available():
        return {"allocated": 0.0, "reserved": 0.0, "total": 0.0, "free": 0.0}

    if device_id >= torch.cuda.device_count():
        device_id = 0

    allocated = torch.cuda.memory_allocated(device_id) / 1024**3
    reserved = torch.cuda.memory_reserved(device_id) / 1024**3
    total = torch.cuda.get_device_properties(device_id).total_memory / 1024**3
    free = total - reserved

    return {
        "allocated": round(allocated, 2),
        "reserved": round(reserved, 2),
        "total": round(total, 2),
        "free": round(free, 2),
    }


@contextmanager
def gpu_memory_scope(label: str = ""):
    """Context manager that clears GPU memory on exit.

    Usage:
        with gpu_memory_scope("attention extraction"):
            # ... extract attention weights, compute entropy ...
        # GPU memory is freed here
    """
    try:
        yield
    finally:
        clear_gpu_memory()
        if label:
            info = get_gpu_memory_info()
            logger.debug(f"[{label}] GPU memory after cleanup: {info}")
