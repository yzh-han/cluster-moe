# myproj/training/utils.py
"""Training utilities module for federated learning experiments."""

import gc
import json
import shutil
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union, TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

from myproj.common import my_config, setup_logger

if TYPE_CHECKING:
    from .config import OptimizerConfig, SchedulerConfig

logger = setup_logger(__name__, level=my_config.get("log_level", "INFO"))


@dataclass
class EarlyStopping:
    """Early stopping mechanism for training.
    
    Monitors a metric and stops training when it stops improving
    for a specified number of epochs.
    
    Attributes:
        patience: Number of epochs to wait before stopping.
        min_delta: Minimum change to qualify as an improvement.
        mode: Whether to minimize ('min') or maximize ('max') the metric.
        best_score: Best score observed so far.
        best_epoch: Epoch when best score was achieved.
        counter: Number of epochs without improvement.
        best_state_dict: State dict of the best model.
        best_cluster_weights: Best cluster weights for federated learning.
    """
    
    patience: int = 8
    min_delta: float = 1e-4
    mode: str = "min"  # "min" or "max"
    
    # Internal state
    best_score: Optional[float] = None
    best_epoch: int = 0
    counter: int = 0
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None
    best_cluster_weights: Optional[List[Dict[int, np.ndarray]]] = field(default_factory=list)
    
    def __post_init__(self):
        """Initialize the early stopping mechanism."""
        if self.mode not in ["min", "max"]:
            raise ValueError(f"Mode must be 'min' or 'max', got {self.mode}")
        
        if self.mode == "min":
            self.best_score = float('inf')
        else:
            self.best_score = float('-inf')
    
    def __call__(
        self,
        current_score: float,
        model: nn.Module,
        epoch: int,
        best_cluster_weights: Optional[List[Dict[int, np.ndarray]]] = None
    ) -> bool:
        """Check if training should stop early.
        
        Args:
            current_score: Current metric score (e.g., validation loss or accuracy).
            model: The model being trained.
            epoch: Current training epoch.
            best_cluster_weights: Optional cluster weights for federated learning.
        
        Returns:
            True if training should stop, False otherwise.
        """
        if best_cluster_weights is None:
            best_cluster_weights = []
            
        # Check for improvement
        if self._is_improvement(current_score):
            logger.debug(
                f"EarlyStopping: Score improved from {self.best_score:.4f} "
                f"to {current_score:.4f}"
            )
            
            self.best_score = current_score
            self.best_epoch = epoch
            self.counter = 0
            
            # Save best model state - clean up old state to prevent memory leaks
            if self.best_state_dict is not None:
                del self.best_state_dict
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            # Use deep copy and move to CPU to reduce memory usage
            self.best_state_dict = deep_copy_state_dict(model)
            
            # Save cluster states if provided - clean up old states first
            if self.best_cluster_weights:
                del self.best_cluster_weights
                gc.collect()
            self.best_cluster_weights = best_cluster_weights.copy() if best_cluster_weights else []
            
            return False
        else:
            self.counter += 1
            logger.debug(
                f"EarlyStopping: No improvement for {self.counter} epochs "
                f"(best: {self.best_score:.4f})"
            )
            
            if self.counter >= self.patience:
                logger.info(
                    f"EarlyStopping triggered! Best score: {self.best_score:.4f} "
                    f"at epoch {self.best_epoch}"
                )
                return True
            
            return False
    
    def _is_improvement(self, current_score: float) -> bool:
        """Check if there is an improvement in the score.
        
        Args:
            current_score: Current metric score.
            
        Returns:
            True if there is improvement, False otherwise.
        """
        if self.mode == "min":
            return current_score < self.best_score - self.min_delta
        else:
            return current_score > self.best_score + self.min_delta
    
    def reset(self) -> None:
        """Reset state and clean up memory."""
        # Clean up GPU memory
        if self.best_state_dict:
            del self.best_state_dict
        if self.best_cluster_weights:
            del self.best_cluster_weights
        
        # Force garbage collection
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Reset state
        self.__post_init__()
        self.counter = 0
        self.best_state_dict = None
        self.best_cluster_weights = []
    
    def load_best_model(self, model: nn.Module) -> None:
        """Load the best model state into the provided model.
        
        Args:
            model: Model to load the best state into.
        """
        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)
            logger.info(f"Loaded best model from epoch {self.best_epoch}")
        else:
            logger.warning("No best model state to load")


@dataclass
class LearningRateMonitor:
    """Learning rate monitor for tracking learning rate changes.
    
    Attributes:
        history: List of learning rate records over time.
    """
    
    history: List[Dict[str, float]] = field(default_factory=list)
    
    def update(
        self,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        step: Optional[int] = None
    ) -> None:
        """Record current learning rate.
        
        Args:
            optimizer: The optimizer to monitor.
            epoch: Current epoch number.
            step: Optional step number within the epoch.
        """
        lr_dict = {
            "epoch": epoch,
            "step": step if step is not None else 0,
            "timestamp": time.time()
        }
        
        # Get learning rate for each parameter group
        for i, param_group in enumerate(optimizer.param_groups):
            lr_dict[f"lr_group_{i}"] = param_group['lr']
        
        self.history.append(lr_dict)
    
    def get_current_lr(self, optimizer: torch.optim.Optimizer) -> List[float]:
        """Get current learning rates for all parameter groups.
        
        Args:
            optimizer: The optimizer to get learning rates from.
            
        Returns:
            List of learning rates for each parameter group.
        """
        return [optimizer.param_groups[i]['lr'] for i in range(len(optimizer.param_groups))]
    
    def get_all_lrs(self, optimizer: torch.optim.Optimizer) -> Dict[int, float]:
        """Get learning rates for all parameter groups.
        
        Args:
            optimizer: The optimizer to get learning rates from.
            
        Returns:
            Dictionary mapping parameter group index to learning rate.
        """
        return {
            i: param_group['lr']
            for i, param_group in enumerate(optimizer.param_groups)
        }
    
    def plot_history(self) -> Dict[str, List[float]]:
        """Get history data suitable for plotting.
        
        Returns:
            Dictionary containing epochs and learning rate history.
        """
        if not self.history:
            return {}
        
        plot_data = {"epochs": []}
        
        # Extract data
        for record in self.history:
            plot_data["epochs"].append(record["epoch"])
            
            for key, value in record.items():
                if key.startswith("lr_group_"):
                    if key not in plot_data:
                        plot_data[key] = []
                    plot_data[key].append(value)
        
        return plot_data


class GradientMonitor:
    """Gradient monitor for tracking gradient statistics during training.
    
    Attributes:
        model: The model to monitor gradients for.
        grad_stats: Dictionary storing gradient statistics.
    """
    
    def __init__(self, model: nn.Module):
        """Initialize the gradient monitor.
        
        Args:
            model: The model to monitor.
        """
        self.model = model
        self.grad_stats = {}
    
    def compute_grad_stats(self) -> Dict[str, Dict[str, float]]:
        """Compute gradient statistics for all parameters.
        
        Returns:
            Dictionary mapping parameter names to their gradient statistics.
        """
        self.grad_stats = {}
        
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                grad = param.grad.data
                self.grad_stats[name] = {
                    "mean": grad.mean().item(),
                    "std": grad.std().item(),
                    "max": grad.max().item(),
                    "min": grad.min().item(),
                    "norm": grad.norm().item()
                }
        
        return self.grad_stats
    
    def check_gradient_health(self) -> Dict[str, Any]:
        """Check gradient health and identify potential issues.
        
        Returns:
            Dictionary containing health status, issues, and statistics.
        """
        issues = []
        stats = self.compute_grad_stats()
        
        for name, grad_stat in stats.items():
            # Check for vanishing gradients
            if abs(grad_stat["mean"]) < 1e-7:
                issues.append(f"Vanishing gradient in {name}")
            
            # Check for exploding gradients
            if grad_stat["norm"] > 100:
                issues.append(f"Exploding gradient in {name}")
            
            # Check for NaN gradients
            if np.isnan(grad_stat["mean"]):
                issues.append(f"NaN gradient in {name}")
        
        return {
            "healthy": len(issues) == 0,
            "issues": issues,
            "stats": stats
        }


# Utility functions
def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count model parameters.
    
    Args:
        model: The model to count parameters for.
        
    Returns:
        Dictionary with total, trainable, and non-trainable parameter counts.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        "total": total_params,
        "trainable": trainable_params,
        "non_trainable": total_params - trainable_params
    }


def freeze_layer(model: nn.Module, layer_name: str) -> None:
    """Freeze parameters of layers starting with the specified name.
    
    Args:
        model: The model containing the layers to freeze.
        layer_name: Prefix of layer names to freeze.
    """
    for name, param in model.named_parameters():
        if name.startswith(layer_name):
            param.requires_grad = False
    
    logger.info(f"Frozen layers starting with '{layer_name}'")


def unfreeze_layers(model: nn.Module) -> None:
    """Unfreeze all model parameters.
    
    Args:
        model: The model to unfreeze parameters for.
    """
    for param in model.parameters():
        param.requires_grad = True
    
    logger.info("Unfrozen all parameters")


def deep_copy_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Create a deep copy of model state dict to avoid memory leaks.
    
    Args:
        model: The model to copy state dict from.
        
    Returns:
        Deep copy of the model state dict on CPU.
    """
    return {
        k: v.detach().clone().cpu()
        for k, v in model.state_dict().items()
    } if model else {}


def get_optimizer(
    model: nn.Module,
    config: 'OptimizerConfig',
    params: Optional[Any] = None
) -> torch.optim.Optimizer:
    """Create ADAMW optimizer based on configuration.
    
    Args:
        model: The model to optimize.
        config: Optimizer configuration.
        params: Optional custom parameters to optimize.
        
    Returns:
        Configured AdamW optimizer.
    """
    from .config import OptimizerConfig
    
    params = params or model.parameters()
    
    return torch.optim.AdamW(
        params,
        lr=config.lr,
        weight_decay=config.weight_decay
    )


def get_scheduler(
    optimizer: torch.optim.Optimizer,
    config: 'SchedulerConfig'
) -> torch.optim.lr_scheduler.ReduceLROnPlateau:
    """Create PLATEAU scheduler based on configuration.
    
    Args:
        optimizer: The optimizer to schedule.
        config: Scheduler configuration.
        
    Returns:
        Configured ReduceLROnPlateau scheduler.
    """
    from .config import SchedulerConfig
    
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=config.factor,
        patience=config.patience,
        min_lr=config.min_lr
    )


# Convenience functions
def create_early_stopping(
    patience: int = 5,
    min_delta: float = 1e-4,
    mode: str = "min"
) -> EarlyStopping:
    """Create early stopping instance.
    
    Args:
        patience: Number of epochs to wait for improvement.
        min_delta: Minimum change to qualify as improvement.
        mode: Whether to minimize ('min') or maximize ('max') the metric.
        
    Returns:
        Configured EarlyStopping instance.
    """
    return EarlyStopping(patience=patience, min_delta=min_delta, mode=mode)