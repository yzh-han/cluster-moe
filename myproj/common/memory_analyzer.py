"""
Memory Analysis Tools Module
Provides detailed memory usage analysis and monitoring functionality
"""
import gc
import sys
import os
import psutil
import torch
import numpy as np
from pympler import asizeof


def print_mem_stats(tag=""):
    """
    Print detailed memory usage statistics.
    
    Args:
        tag: Identifier tag to distinguish memory states at different time points
    """
    # 1. Python layer all active objects (excluding underlying buffers)
    total_obj_size = 0
    obj_count = 0
    objs = []
    for obj in gc.get_objects():
        try:
            # total_obj_size += sys.getsizeof(obj)
            obj_size = obj_size_mb(obj)
            total_obj_size += obj_size
            obj_count += 1
            
            objs.append((obj, obj_size))
        except Exception:
            pass
    objs.sort(reverse=True, key=lambda x: x[1])    

    # 2. All active torch.Tensor / np.ndarray buffer sizes
    total_tensor_bytes = 0
    tensor_cnt = 0
    for obj in gc.get_objects():
        try:
            if torch.is_tensor(obj):
                total_tensor_bytes += obj.numel() * obj.element_size()
                tensor_cnt += 1
            elif hasattr(obj, 'data') and torch.is_tensor(obj.data):
                total_tensor_bytes += obj.data.numel() * obj.data.element_size()
                tensor_cnt += 1
            elif isinstance(obj, np.ndarray):
                total_tensor_bytes += obj.nbytes
                tensor_cnt += 1
        except Exception:
            pass

    # 3. Current process actual physical memory (including C/CUDA buffers not referenced by Python layer but not yet returned to system)
    process = psutil.Process(os.getpid())
    mem_rss_mb = process.memory_info().rss / 1024 / 1024

    # 4. Print results
    print(
        f"\n--- {tag} Memory Usage Statistics ---\n"
        f"Python active objects total: {obj_count}, usage: {total_obj_size:.2f} MB\n"
        f"Active tensor/array total: {tensor_cnt}, buffer usage: {total_tensor_bytes / 1024 / 1024:.2f} MB\n"
        f"Process physical memory (RSS): {mem_rss_mb:.2f} MB\n"
        f"-----------------------------"
    )
    
    print(f"Objects with largest usage:")
    for i, (obj, size_mb) in enumerate(objs[:15]):
        print(f"{i+1}: type={type(obj)}, id={id(obj)}, size={size_mb:.2f} MB")

def obj_size_mb(obj) -> float:
    """
    Calculate object memory usage, using the most appropriate method for different types.
    
    Args:
        obj: Object to calculate size for
        
    Returns:
        Object size in MB
    """
    # For torch.Tensor
    if isinstance(obj, torch.Tensor):
        return round(obj.numel() * obj.element_size() / 1024 / 1024, 2)
    # For numpy array
    if isinstance(obj, np.ndarray):
        return round(obj.nbytes / 1024 / 1024, 2)
    # For other objects
    try:
        return round(asizeof.asizeof(obj) / 1024 / 1024, 2)
    except (ValueError, TypeError, AttributeError):
        return round(sys.getsizeof(obj) / 1024 / 1024, 4)
