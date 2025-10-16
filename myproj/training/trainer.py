# myproj/training/trainer.py
"""Trainer module for myproj package."""
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any, Union, Callable
from collections import OrderedDict
import time
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np

from myproj.models.moe import balance_loss
from .config import TrainingConfig, create_training_config
from .metrics import Metrics, MetricsTracker, MetricsAggregator, evaluate_model
from .utils import (
    EarlyStopping,
    LearningRateMonitor,
    GradientMonitor,
    count_parameters,
    get_optimizer,
    get_scheduler,
    create_early_stopping,
)
from myproj.common import setup_logger, my_config

logger = setup_logger(__name__, level=my_config["log_level"])


class Trainer:
    """Unified trainer class.
    
    Supports both standard training and federated learning scenarios.
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Optional[TrainingConfig] = None,
        name: Optional[str] = None
    ):
        """Initialize trainer.
        
        Args:
            model: Model to train
            config: Training configuration
            name: Trainer name (for logging and saving)
        """
        self.model: nn.Module = model
        self.config: TrainingConfig = config or TrainingConfig()
        self.name: str = name or model.__class__.__name__
        
        # Device
        self.device = torch.device(self.config.device)
        self.model.to(self.device)
        
        # Training components
        self.criterion: nn.CrossEntropyLoss = nn.CrossEntropyLoss()
        self.optimizer: torch.optim.Optimizer = None
        self.scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
        self.scaler: Optional[torch.amp.GradScaler] = None
        
        # Monitoring components
        self.metrics_tracker = MetricsTracker()
        self.early_stopping: EarlyStopping = None
        self.lr_monitor = LearningRateMonitor()
        self.grad_monitor = GradientMonitor(self.model)
        
        # State
        self.current_epoch = 0
        self._initialized = False

        # Record
        self.total_epochs = 0       # Record total epochs trained
        self.trainable_params = 0
        
        # Log model information
        param_stats = count_parameters(self.model)
        logger.info(
            f"Trainer '{self.name}' initialized on {self.device}. "
            f"Model parameters: {param_stats}"
        )
    
    def setup(self):
        """Setup training components."""
        if self._initialized:
            return
        
        # for name, p in self.model.named_parameters():
        #     p.requires_grad = True

        # Create optimizer
        if self.optimizer: del self.optimizer
        self.optimizer = get_optimizer(self.model, self.config.optimizer)
        
        # Create learning rate scheduler
        if self.scheduler: del self.scheduler
        self.scheduler = get_scheduler(self.optimizer, self.config.scheduler)
        
        # Mixed precision training
        if self.scaler: del self.scaler
        if self.config.mixed_precision and self.device.type == "cuda":
            self.scaler = torch.amp.GradScaler('cuda')
        
        # Early stopping
        if self.config.early_stopping:
            self.early_stopping = create_early_stopping(
                patience=self.config.patience,
                min_delta=self.config.min_delta,
                mode="min"
            )
        
        self._initialized = True
        logger.info("Training components initialized")
    
    def reset(self, params: Optional[Dict[str, Any]] = None):
        """Reset training state."""
        # Reset optimizer
        if self.optimizer: del self.optimizer
        self.optimizer = get_optimizer(self.model, self.config.optimizer, params)
        
        # Reset scheduler
        if self.scheduler: del self.scheduler
        self.scheduler = get_scheduler(self.optimizer, self.config.scheduler)
        
        # Reset metrics tracker
        if self.metrics_tracker: del self.metrics_tracker
        self.metrics_tracker = MetricsTracker()
        
        # Reset early stopping
        if self.early_stopping:
            self.early_stopping.reset()
        
        self.lr_monitor = LearningRateMonitor()
        
        self.current_epoch = 0
        
        logger.debug("Trainer state reset with memory cleanup")
    
    def set_config(self, config: TrainingConfig) -> None:
        """Update training configuration."""
        if config is None:
            raise ValueError("Config cannot be None")
        
        self.config = config
        
        # Update device
        new_device = torch.device(config.device)
        if new_device != self.device:
            self.device = new_device
            self.model.to(self.device)
            logger.debug(f"Model moved to {self.device}")

        # Mark need to re-initialize
        self._initialized = False
        
        logger.debug(f"Training configuration updated: {self.config}")

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        test_loader: Optional[DataLoader] = None,
        epochs: Optional[int] = None,
        mu_start: float=0.2,
        mu_end: float=0.2,
        global_params: Dict[str, torch.Tensor] = None,
        cid: Optional[int] = None
    ) -> Metrics:
        """Train the model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            epochs: Number of epochs (overrides config)
            mu_start: Starting FedProx regularization parameter
            mu_end: Ending FedProx regularization parameter
            global_params: Global model parameters for FedProx
        
        Returns:
            out(Metrics): Best validation metrics with training information
            - loss
            - accuracy
            - precision
            - recall
            - f1 score
            - num_samples
            - per_class_accuracy
            - top-k accuracy (if y_scores are provided)

            - epoch: training epoch number
            - train_loss: Total training loss for the epoch
            - train_samples: Total number of training samples processed for the epoch
            
        """
        # Setup components
        self.setup()
        self.reset()
        
        epochs = epochs or self.config.epochs

        # Setup mu parameter
        mu_delta = (mu_end - mu_start) / max(1, epochs)
        
        # Handle global_params - use initial model state if not provided
        if global_params is None and (mu_start != 0 or mu_end != 0):
            # Save initial model state as global params for regularization
            global_params = {k: v.clone().detach() for k, v in self.model.state_dict().items()}
            logger.debug("Enable Regularization: Using initial model state")

        logger.debug(f"Starting training for {epochs} epochs")
        
        # Clear GPU memory before training
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self.trainable_params = count_parameters(self.model)["trainable"]
        
        # Training loop
        for epoch in range(epochs):
            self.current_epoch = epoch
            self.total_epochs += 1

            epoch_start_time = time.time()
            mu = mu_start + max(0, epoch) * mu_delta

            # Clear GPU memory at start of each epoch
            if torch.cuda.is_available() and epoch > 0:
                torch.cuda.empty_cache()

            # Train one epoch
            train_metrics = self._train_epoch(train_loader, mu, global_params)
            self.metrics_tracker.update_train(train_metrics, epoch)
            
            # Validation
            val_metrics = None
            if val_loader:
                val_metrics = self.evaluate(val_loader)
                self.metrics_tracker.update_val(val_metrics, epoch)
            
            # Update learning rate
            self._update_learning_rate(val_metrics)
            
            # Record learning rate
            self.lr_monitor.update(self.optimizer, epoch)
            
            # Logging
            self._log_epoch(epoch, train_metrics, val_metrics, time.time() - epoch_start_time, epochs = epochs)
            
            # Memory cleanup after each epoch to prevent accumulation
            import gc
            gc.collect()
            
            # Early stopping check
            if self.early_stopping and val_metrics:
                if self.early_stopping(val_metrics.loss, self.model, epoch):
                    logger.debug(f"Early stopping triggered at epoch {epoch}")
                    break
        
        # Load best model
        if self.early_stopping and self.early_stopping.best_state_dict:
            self.model.load_state_dict(self.early_stopping.best_state_dict)
            logger.debug("Loaded best model")
        
        # 【Optional】Test evaluation
        if test_loader:
            test_metrics = self.evaluate(test_loader)
            self.metrics_tracker.update_test(test_metrics)
            logger.debug(f"Test metrics: {test_metrics}")
        
        # Return best metrics
        best_metrics = self.metrics_tracker.get_best_metrics()
        if best_metrics:
            # Add training information
            best_metrics.epoch = epoch + 1
            best_metrics.train_samples = train_metrics.num_samples
            best_metrics.train_loss = train_metrics.loss
        
        # Reset trainer state
        
        logger.info(f"Training completed - client: {cid} \n{self.metrics_tracker.summary()}")
        
        # Force memory cleanup
        import gc
        
        # Clean up data loader references
        del train_loader
        if val_loader: del val_loader
        if test_loader: del test_loader
        
        # Clean up training variables
        if 'train_metrics' in locals():
            del train_metrics
        if 'val_metrics' in locals():
            del val_metrics
        if 'test_metrics' in locals():
            del test_metrics
        if 'best_metrics' in locals():
            pass  # keep best_metrics for return
        
        self.reset()
        
        # Force garbage collection
        gc.collect()
        
        # Clear GPU memory after training
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return best_metrics or Metrics()
    
    def _train_epoch(
        self,
        train_loader: DataLoader,
        # Parameters for FedProx
        mu: Optional[float] = None,
        global_params: Optional[Dict[str, torch.Tensor]] = None
    ) -> Metrics:
        """Train one epoch.
        
        Args:
            train_loader: DataLoader for training data
            mu: FedProx regularization parameter
            global_params: Global model parameters for FedProx
            
        Returns:
            Metrics: Training metrics for the epoch
            - loss: Average loss for the epoch
            - accuracy: Training accuracy for the epoch
            - num_samples: Total number of samples processed
            - train_loss: Total training loss for the epoch = loss
            - train_samples: Total number of training samples processed = num_samples
        """
        self.model.train()
        
        epoch_loss = 0.0
        total_samples = 0
        correct = 0
        
        # Progress logging interval
        log_interval = 100
        
        # Batch loop
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # Gradient accumulation
            if batch_idx % self.config.accumulate_grad_batches == 0:
                self.optimizer.zero_grad()
            
            # Forward pass
            outputs, gate_list, gate_weights = None, None, None
            if self.scaler:
                # Forward pass with mixed precision
                with torch.amp.autocast('cuda'):
                    out = self.model(inputs)
                    if isinstance(out, tuple):
                        outputs = out[0]
                        gate_list = out[1] if len(out) > 1 else None
                        gate_weights = out[2] if len(out) > 2 else None
                    else:
                        outputs = out
                    loss = self.criterion(outputs, targets)

                # Balance loss - only use gate_weights for MoE load balancing
                if gate_weights is not None:
                    # gate_weights should be used for balance loss
                    if isinstance(gate_weights, torch.Tensor):
                        # Single gate_weights tensor, need to convert to list
                        loss += self.config.balance_weight * balance_loss([gate_weights])
                    else:
                        # Already a list of gate_weights tensors
                        loss += self.config.balance_weight * balance_loss(gate_weights)
                      
                # Add FedProx regularization term
                if mu and global_params:
                    prox_loss = torch.tensor(0.0, device=self.device)
                    for name, param in self.model.named_parameters():
                        if param.requires_grad and name in global_params and name.startswith('common'):
                            global_param = global_params[name].to(self.device)
                            prox_loss += (param - global_param).pow(2).sum()
                    loss += 0.5 * mu * prox_loss

                # Scale loss for gradient accumulation
                loss = loss / self.config.accumulate_grad_batches

                # Backward pass with mixed precision
                self.scaler.scale(loss).backward()

                # Gradient accumulation complete
                if (batch_idx + 1) % self.config.accumulate_grad_batches == 0:
                    # Gradient clipping
                    if self.config.gradient_clip_val > 0:
                        self.scaler.unscale_(self.optimizer)
                        if self.config.gradient_clip_norm == "2":
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(),
                                self.config.gradient_clip_val
                            )
                        else:
                            torch.nn.utils.clip_grad_value_(
                                self.model.parameters(),
                                self.config.gradient_clip_val
                            )
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
            else:
                # Forward pass without mixed precision
                out = self.model(inputs)
                if isinstance(out, tuple):
                    outputs = out[0]
                    gate_list = out[1] if len(out) > 1 else None
                    gate_weights = out[2] if len(out) > 2 else None
                else:
                    outputs = out
                loss = self.criterion(outputs, targets)

                # Balance MoE - only use gate_weights for load balancing
                if gate_weights is not None:
                    # gate_weights should be used for balance loss
                    if isinstance(gate_weights, torch.Tensor):
                        # Single gate_weights tensor, need to convert to list
                        loss += self.config.balance_weight * balance_loss([gate_weights])
                    else:
                        # Already a list of gate_weights tensors
                        loss += self.config.balance_weight * balance_loss(gate_weights)
                
                # Add FedProx regularization term
                if mu is not None and global_params:
                    prox_loss = torch.tensor(0.0, device=self.device)
                    for name, param in self.model.named_parameters():
                        if param.requires_grad and name in global_params and name.startswith('common'):
                            global_param = global_params[name].to(self.device)
                            prox_loss += (param - global_param).pow(2).sum()
                    loss += 0.5 * mu * prox_loss
                
                # Scale loss for gradient accumulation
                loss = loss / self.config.accumulate_grad_batches

                # Backward pass
                loss.backward()
                
                # Gradient accumulation complete
                if (batch_idx + 1) % self.config.accumulate_grad_batches == 0:
                    # Gradient clipping
                    if self.config.gradient_clip_val > 0:
                        if self.config.gradient_clip_norm == "2":
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(),
                                self.config.gradient_clip_val
                            )
                        else:
                            torch.nn.utils.clip_grad_value_(
                                self.model.parameters(),
                                self.config.gradient_clip_val
                            )
                    
                    self.optimizer.step()
            
            # Statistics
            batch_size = inputs.size(0)
            epoch_loss += loss.item() * batch_size * self.config.accumulate_grad_batches
            total_samples += batch_size
            
            # Accuracy
            pred = outputs.argmax(dim=1)
            correct += (pred == targets).sum().item()
            
            # Progress logging
            if (batch_idx + 1) % log_interval == 0:
                current_loss = epoch_loss / total_samples
                current_acc = correct / total_samples
                logger.debug(
                    f"Epoch {self.current_epoch} "
                    f"[{batch_idx + 1}/{len(train_loader)}] "
                    f"Loss: {current_loss:.4f}, Acc: {current_acc:.4f}"
                )
        
        # Create metrics
        metrics = Metrics()
        metrics.loss = epoch_loss / total_samples
        metrics.accuracy = correct / total_samples
        metrics.num_samples = total_samples
        metrics.train_loss = metrics.loss
        metrics.train_samples = total_samples
        
        return metrics
    
    @torch.no_grad()
    def evaluate(self, data_loader: DataLoader) -> Metrics:
        """
        Evaluate the model on the given data loader.
        
        Args:
            data_loader: DataLoader for evaluation data
            
        Returns:
            Metrics: Evaluation metrics including:
                - loss, accuracy, precision, recall, f1 score
                - num_samples, per_class_accuracy
                - top-k accuracy (if y_scores are provided)
        """
        self.model.eval()
        metrics = Metrics()
        
        all_losses = []
        all_y_true = []
        all_y_pred = []
        all_y_scores = []
        
        with torch.no_grad():
            for batch in data_loader:
                inputs, targets = batch
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass
                outputs, gate_list, gate_weights = None, None, None
                out = self.model(inputs)
                if isinstance(out, tuple):
                    outputs = out[0]
                    gate_list = out[1] if len(out) > 1 else None
                    gate_weights = out[2] if len(out) > 2 else None
                    
                    # Debug logging for MoE gates
                    if gate_list is not None:
                        fingerprint = gate_list.mean(dim=0).view(-1)
                        logger.debug(f"Gate all: {fingerprint}")
                    if gate_weights is not None:
                        logger.debug(f"Gate weights: {gate_weights.mean(dim=0)}")
                else:
                    outputs = out
                loss = self.criterion(outputs, targets)
                
                # Collect results - convert to CPU to save GPU memory
                all_losses.append(loss.item())
                all_y_true.extend(targets.cpu().numpy())
                all_y_pred.extend(outputs.argmax(dim=1).cpu().numpy())
                all_y_scores.append(torch.softmax(outputs, dim=1).cpu().numpy())
        
        # Calculate average loss
        avg_loss = np.mean(all_losses)
        all_y_scores = np.vstack(all_y_scores)
        
        metrics.update(avg_loss, all_y_true, all_y_pred, all_y_scores)
        
        # Explicitly delete large arrays to free memory immediately
        del all_losses, all_y_true, all_y_pred, all_y_scores
        
        return metrics
    
    @torch.no_grad()
    def predict_one(self, input: torch.Tensor) -> Tuple[int, Optional[np.ndarray], Optional[np.ndarray]]:
        """Single prediction with MoE gate information.
        
        Args:
            input: Single input tensor (will be unsqueezed)
            
        Returns:
            Tuple of (predicted_class, gate_fingerprint, gate_weights)
        """
        self.model.eval()
        input = input.unsqueeze(0).to(self.device)

        label, fingerprint, weights = None, None, None
        
        out = self.model(input)
        
        # Extract prediction and MoE information
        if isinstance(out, tuple):
            label = out[0].argmax(dim=1).item()
            gate_list = out[1] if len(out) > 1 else None
            gate_weights = out[2] if len(out) > 2 else None
            
            if gate_list is not None:
                gates = gate_list.mean(dim=0)  # Average over batch
                fingerprint_continuous = gates.view(-1)
                
                # Create binary representation (top-2 experts per layer)
                top2_idx = gates.topk(2, dim=1).indices
                binary = torch.zeros_like(gates, dtype=torch.int)
                for layer in range(gates.size(0)):
                    binary[layer, top2_idx[layer]] = 1
                fingerprint_binary = binary.view(-1)
                
                # Combine continuous and binary fingerprints
                fingerprint = torch.cat([fingerprint_continuous, fingerprint_binary], dim=0)
                fingerprint = fingerprint.detach().cpu().numpy()
            
            # Process gate_weights (usually third element)
            if gate_weights is not None:
                weights = gate_weights.mean(dim=0).detach().cpu().numpy()
        else:
            label = out.argmax(dim=1).item()
        
        return label, fingerprint, weights
    
    @torch.no_grad()
    def predict(self, inputs: List[torch.Tensor]) -> Tuple[List[int], List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
        """Batch prediction with MoE gate information.
        
        Args:
            inputs: List of input tensors to predict
            
        Returns:
            Tuple of (label_list, fingerprint_list, weights_list)
        """
        self.model.eval()
        
        if not inputs:
            return [], [], []
        
        # Stack all inputs into a batch tensor
        batch_input = torch.stack(inputs).to(self.device)
        
        # Forward pass on the entire batch
        out = self.model(batch_input)
        
        labels = []
        fingerprints = []
        weights_list = []
        
        # Extract prediction and MoE information
        if isinstance(out, tuple):
            outputs = out[0]
            gate_list = out[1] if len(out) > 1 else None
            gate_weights = out[2] if len(out) > 2 else None
            
            # Get predicted labels for all samples
            labels = outputs.argmax(dim=1).cpu().numpy().tolist()
            
            # Process gate information for each sample
            for i in range(batch_input.size(0)):
                fingerprint = None
                weights = None
                
                if gate_list is not None:
                    # Extract gates for sample i
                    gates = gate_list[i:i+1].mean(dim=0)  # Keep batch dimension for consistency
                    fingerprint_continuous = gates.view(-1)
                    
                    # Create binary representation (top-2 experts per layer)
                    top2_idx = gates.topk(2, dim=1).indices
                    binary = torch.zeros_like(gates, dtype=torch.int)
                    for layer in range(gates.size(0)):
                        binary[layer, top2_idx[layer]] = 1
                    fingerprint_binary = binary.view(-1)
                    
                    # Combine continuous and binary fingerprints
                    fingerprint = torch.cat([fingerprint_continuous, fingerprint_binary], dim=0)
                    fingerprint = fingerprint.detach().cpu().numpy()
                
                # Process gate_weights for sample i
                if gate_weights is not None:
                    weights = gate_weights[i].detach().cpu().numpy()
                
                fingerprints.append(fingerprint)
                weights_list.append(weights)
        else:
            # Simple model without MoE
            labels = out.argmax(dim=1).cpu().numpy().tolist()
            fingerprints = [None] * len(labels)
            weights_list = [None] * len(labels)
        
        return labels, fingerprints, weights_list
    
    def weights_equal(self, weights1: List[np.ndarray], weights2: List[np.ndarray]) -> bool:
        """Compare two weight lists for equality.
        
        Args:
            weights1: First weight list
            weights2: Second weight list
            
        Returns:
            bool: True if weights are equal, False otherwise
        """
        if len(weights1) != len(weights2):
            return False
        
        for w1, w2 in zip(weights1, weights2):
            if not np.array_equal(w1, w2):
                return False
        
        return True
    
    def _update_learning_rate(self, val_metrics: Optional[Metrics]):
        """Update learning rate using PLATEAU scheduler."""
        if not self.scheduler:
            return
        
        # ReduceLROnPlateau needs validation metrics
        if val_metrics:
            self.scheduler.step(val_metrics.loss)
    
    def _log_epoch(
        self,
        epoch: int,
        train_metrics: Metrics,
        val_metrics: Optional[Metrics],
        epoch_time: float,
        epochs: Optional[int] = None
    ):
        """Log epoch information."""
        log_parts = [
            f"Epoch {epoch + 1}/{epochs or self.config.epochs}",
            f"Train Loss: {train_metrics.loss:.4f}",
            f"Train Acc: {train_metrics.accuracy:.4f}"
        ]
        
        if val_metrics:
            log_parts.extend([
                f"Val Loss: {val_metrics.loss:.4f}",
                f"Val Acc: {val_metrics.accuracy:.4f}"
            ])
        
        current_lr = self.lr_monitor.get_current_lr(self.optimizer)
        lr_str = ", ".join(f"{lr:.6f}" for lr in current_lr)
        log_parts.append(f"LR: {lr_str}")
        log_parts.append(f"Time: {epoch_time:.2f}s")

        logger.debug(" | ".join(log_parts))

    # Federated learning methods
    
    def get_weights(self, model: nn.Module = None) -> List[np.ndarray]:
        """Get model weights for federated learning."""
        model = model or self.model
        return [val.cpu().numpy() for _, val in model.state_dict().items()]
    
    def set_weights(self, weights: List[np.ndarray], model: nn.Module = None):
        """Set model weights for federated learning."""
        model = model or self.model
        # 1. add state keys to ndarray weights
        weights_dict = zip(model.state_dict().keys(), weights)
        # 2. convert ndarray to torch tensor
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in weights_dict})
        # 3. load state dict
        model.load_state_dict(state_dict, strict=True)
    
    
    def aggregate_weights(
        self,
        weights_list: List[Tuple[List[np.ndarray], int]]
    ) -> List[np.ndarray]:
        """Aggregate weights using FedAvg algorithm."""
        weights = [w for w, _ in weights_list]
        sample_sizes = [s for _, s in weights_list]
        
        return MetricsAggregator.aggregate_weights(weights, sample_sizes)
    
    def aggregate_evaluations(
        self,
        metrics_list: List[Metrics]
    ) -> Metrics:
        """Aggregate evaluation metrics."""
        return MetricsAggregator.aggregate_metrics(metrics_list)
    
    # Model saving and loading
    
    def save_model(self, filepath: Union[str, Path]):
        """Save model state dict."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save(self.model.state_dict(), filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: Union[str, Path]):
        """Load model state dict."""
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        state_dict = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(state_dict)
        logger.info(f"Model loaded from {filepath}")

    # Analysis methods    
    def analyze_gradients(self) -> Dict[str, Any]:
        """Analyze gradient health."""
        return self.grad_monitor.check_gradient_health()
    
    def get_learning_rate_history(self) -> Dict[str, List[float]]:
        """Get learning rate history."""
        return self.lr_monitor.plot_history()
    
    def get_metrics_history(self) -> Dict[str, List[float]]:
        """Get metrics history."""
        return self.metrics_tracker.get_history()


# Convenience functions
def create_trainer(
    model: nn.Module,
    config: Optional[Union[TrainingConfig, str, Dict[str, Any]]] = None,
    name: Optional[str] = None
) -> Trainer:
    """Create trainer with convenient configuration handling."""
    # Handle configuration
    if isinstance(config, str):
        # Preset configuration
        config = create_training_config(preset=config)
    elif isinstance(config, dict):
        # Dictionary configuration
        config = TrainingConfig.from_dict(config)
    
    return Trainer(model, config, name)