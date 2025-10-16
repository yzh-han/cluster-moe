"""Common utilities and configurations for myproj package."""

import random

from .config import Config, my_config, setup_logger
from .utils import append_csv
from .memory_analyzer import print_mem_stats, obj_size_mb

# Set a fixed seed for reproducibility
random.seed(42)

__all__ = [
    "Config",
    "my_config",
    "setup_logger",
    "append_csv",
    "random",
    # Memory analysis functions
    "print_mem_stats",
    "obj_size_mb",
]
