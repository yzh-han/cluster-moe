"""Training configuration module for myproj package."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any

from myproj.common import my_config


@dataclass
class OptimizerConfig:
    """Optimizer configuration.
    
    Simplified for ADAMW optimizer only.
    """
    lr: float = my_config["lr"]
    """Learning rate."""
    weight_decay: float = 1e-4
    """Weight decay (L2 regularization)."""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "lr": self.lr,
            "weight_decay": self.weight_decay
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'OptimizerConfig':
        """Create from dictionary."""
        return cls(**data)


@dataclass
class SchedulerConfig:
    """Learning rate scheduler configuration.
    
    Simplified for PLATEAU scheduler only.
    """
    patience: int = my_config["scheduler_patience"]
    """Patience for ReduceLROnPlateau."""
    factor: float = 0.5
    """Factor for ReduceLROnPlateau."""
    min_lr: float = 1e-6
    """Minimum learning rate for ReduceLROnPlateau."""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "patience": self.patience,
            "factor": self.factor,
            "min_lr": self.min_lr
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SchedulerConfig':
        """Create from dictionary."""
        return cls(**data)


@dataclass
class TrainingConfig:
    """Training configuration.
    
    This class contains all parameters needed to configure
    the training process, including optimizer, scheduler,
    regularization, and device settings.
    """
    
    # Training type
    training_type: Optional[str] = None
    """Training type identifier (e.g., 'common', 'cluster')."""
    
    # Basic training parameters
    epochs: int = my_config["epochs"]
    """Number of training epochs."""
    batch_size: int = my_config["batch_size"]
    """Batch size for training."""
    
    # Optimizer configuration
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    """Optimizer configuration."""
    
    # Learning rate scheduler configuration
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    """Scheduler configuration."""
    
    # Regularization
    gradient_clip_val: float = 1.0
    """Gradient clipping value."""
    gradient_clip_norm: str = "inf"
    """Gradient clipping norm type ('inf' or '2')."""
    
    # Early stopping configuration
    early_stopping: bool = True
    """Whether to use early stopping."""
    patience: int = my_config["patience"]
    """Early stopping patience."""
    min_delta: float = 1e-4
    """Minimum change for early stopping."""
    
    # Advanced features
    mixed_precision: bool = True
    """Whether to use mixed precision training."""
    accumulate_grad_batches: int = 1
    """Number of batches to accumulate gradients."""
    val_check_interval: float = 1.0
    """Validation check interval (per epoch)."""
    
    # Device configuration
    device: Optional[str] = None
    """Device for training (e.g., 'cuda', 'cpu')."""

    # MoE specific
    balance_weight: float = 0.05
    """Balance loss weight for MoE models."""
    
    def __post_init__(self) -> None:
        """Post-initialization setup."""
        # Set default device
        if self.device is None:
            self.device = my_config["device"]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary.
        
        Returns:
            Dictionary representation of the training config
        """
        return {
            "training_type": self.training_type,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "optimizer": self.optimizer.to_dict(),
            "scheduler": self.scheduler.to_dict(),
            "gradient_clip_val": self.gradient_clip_val,
            "gradient_clip_norm": self.gradient_clip_norm,
            "early_stopping": self.early_stopping,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "mixed_precision": self.mixed_precision,
            "accumulate_grad_batches": self.accumulate_grad_batches,
            "val_check_interval": self.val_check_interval,
            "device": self.device,
            "balance_weight": self.balance_weight
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TrainingConfig':
        """Create from dictionary.
        
        Args:
            data: Dictionary containing training configuration
            
        Returns:
            TrainingConfig instance
        """
        data = data.copy()
        
        # Handle nested configurations
        if "optimizer" in data:
            data["optimizer"] = OptimizerConfig.from_dict(data["optimizer"])
        
        if "scheduler" in data:
            data["scheduler"] = SchedulerConfig.from_dict(data["scheduler"])
        
        return cls(**data)
    
    def save(self, path: Path) -> None:
        """Save configuration to file.
        
        Args:
            path: Path to save the configuration
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: Path) -> 'TrainingConfig':
        """Load configuration from file.
        
        Args:
            path: Path to load the configuration from
            
        Returns:
            TrainingConfig instance
        """
        path = Path(path)
        
        with open(path, "r") as f:
            data = json.load(f)
        
        return cls.from_dict(data)


def create_training_config(**kwargs) -> TrainingConfig:
    """Create training configuration.
    
    Args:
        **kwargs: Parameters to override default values
        
    Returns:
        TrainingConfig instance
    """
    return TrainingConfig(**kwargs)


# Global default configuration
default_training_config = TrainingConfig()