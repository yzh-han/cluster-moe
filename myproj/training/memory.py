# myproj/training/memory.py
"""GPU memory management utilities for training."""

import gc
import psutil
import torch
from functools import wraps
from typing import Optional

from myproj.common import setup_logger, my_config

logger = setup_logger(__name__, level=my_config.get("log_level", "INFO"))


def print_system_memory(prefix: str = "") -> None:
    """Print system memory usage information.
    
    Args:
        prefix: Prefix string for the log message.
    """
    memory = psutil.virtual_memory()
    used_gb = memory.used / 1024**3
    available_gb = memory.available / 1024**3
    total_gb = memory.total / 1024**3
    percent = memory.percent
    
    logger.info(f"{prefix}System Memory - Used: {used_gb:.2f}GB, "
               f"Available: {available_gb:.2f}GB, Total: {total_gb:.2f}GB, "
               f"Usage: {percent:.1f}%")


def print_gpu_memory(prefix: str = "") -> None:
    """Print GPU memory usage information.
    
    Args:
        prefix: Prefix string for the log message.
    """
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        cached = torch.cuda.memory_reserved() / 1024**3     # GB
        max_allocated = torch.cuda.max_memory_allocated() / 1024**3  # GB
        logger.info(f"{prefix}GPU Memory - Allocated: {allocated:.2f}GB, "
                   f"Cached: {cached:.2f}GB, Max: {max_allocated:.2f}GB")
    else:
        logger.info(f"{prefix}CUDA not available")


def print_memory_usage(prefix: str = "") -> None:
    """Print both system and GPU memory usage information.
    
    Args:
        prefix: Prefix string for the log messages.
    """
    print_system_memory(prefix)
    print_gpu_memory(prefix)


def clear_gpu_memory(aggressive: bool = False) -> None:
    """Clear GPU memory and run garbage collection.
    
    Args:
        aggressive: Whether to perform aggressive memory cleanup.
    """
    if torch.cuda.is_available():
        # Record memory state before cleanup
        before_cached = torch.cuda.memory_reserved() / 1024**3
        before_system = psutil.virtual_memory().percent
        
        # Force garbage collection
        gc.collect()
        # Clear cache
        torch.cuda.empty_cache()
        
        if aggressive:
            # Synchronize GPU operations
            torch.cuda.synchronize()
            
            # Multiple rounds of forced cleanup
            for i in range(5):  # Increase cleanup rounds
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                
                # Check effect every two rounds
                if i % 2 == 1:
                    current_cached = torch.cuda.memory_reserved() / 1024**3
                    if abs(current_cached - before_cached) < 0.01:  # If change is small, break
                        break
                    before_cached = current_cached
            
            # Reset memory statistics
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.reset_accumulated_memory_stats()
            
            # Final thorough cleanup
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # Record state after cleanup
        after_cached = torch.cuda.memory_reserved() / 1024**3
        after_system = psutil.virtual_memory().percent
        
        if aggressive:
            logger.debug(f"GPU memory cleared (aggressive) - GPU Cached: {before_cached:.2f}GB -> {after_cached:.2f}GB, "
                        f"System Memory: {before_system:.1f}% -> {after_system:.1f}%")
        else:
            logger.debug(f"GPU memory cleared - System Memory: {after_system:.1f}%")


def memory_cleanup_decorator(func):
    """Decorator: automatically clean memory after function execution.
    
    Args:
        func: Function to decorate.
        
    Returns:
        Wrapped function with automatic memory cleanup.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            clear_gpu_memory()
    return wrapper


def track_memory(func):
    """Decorator: track memory changes before and after function execution.
    
    Args:
        func: Function to decorate.
        
    Returns:
        Wrapped function with memory tracking.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        print_gpu_memory(f"[BEFORE {func.__name__}] ")
        result = func(*args, **kwargs)
        print_gpu_memory(f"[AFTER {func.__name__}] ")
        return result
    return wrapper
