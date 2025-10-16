"""Training module for federated learning experiments.

This module provides training infrastructure including:
- Training configuration management
- Metrics tracking and evaluation
- Memory management utilities
- Training utilities
"""

from .trainer import Trainer
from .config import TrainingConfig, OptimizerConfig, SchedulerConfig, create_training_config
from .metrics import Metrics, MetricsTracker, MetricsAggregator, evaluate_model
from .utils import EarlyStopping, LearningRateMonitor, GradientMonitor
from .memory import clear_gpu_memory, print_memory_usage

__all__ = [
    # Core training
    "Trainer",
    # Configuration
    "TrainingConfig",
    "OptimizerConfig", 
    "SchedulerConfig",
    "create_training_config",
    # Metrics
    "Metrics",
    "MetricsTracker", 
    "MetricsAggregator",
    "evaluate_model",
    # Utils
    "EarlyStopping",
    "LearningRateMonitor",
    "GradientMonitor",
    # Memory
    "clear_gpu_memory",
    "print_memory_usage",
]
