"""Training metrics module for myproj package."""

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union, Any, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from myproj.common import setup_logger, my_config

logger = setup_logger(__name__, level=my_config["log_level"])


@dataclass
class Metrics:
    """Training and evaluation metrics container.
    
    This class stores various metrics for training and evaluation,
    including loss, accuracy, precision, recall, F1 score, and
    additional metrics for specialized use cases.
    """
    
    # Loss metrics
    loss: float = 0.0
    """Primary loss value."""
    
    # Classification metrics
    accuracy: float = 0.0
    """Classification accuracy."""
    precision: float = 0.0
    """Precision score."""
    recall: float = 0.0
    """Recall score."""
    f1: float = 0.0
    """F1 score."""
    
    # Sample counts
    num_samples: int = 0
    """Number of samples."""
    
    # Extended metrics
    top_k_accuracy: Dict[int, float] = field(default_factory=dict)
    """Top-k accuracy for different k values."""
    per_class_accuracy: Dict[int, float] = field(default_factory=dict)
    """Per-class accuracy scores."""
    confusion_matrix: Optional[np.ndarray] = None
    """Confusion matrix."""
    
    # Federated learning metrics
    train_loss: Optional[float] = None
    """Training loss."""
    train_samples: int = 0
    """Number of training samples."""
    val_loss: Optional[float] = None
    """Validation loss."""
    val_samples: int = 0
    """Number of validation samples."""

    # Cluster state (for federated learning)
    cluster_label: int = -1
    """Cluster label identifier."""
    
    # MoE specific metrics
    moe_gate: Optional[np.ndarray] = None
    """MoE gate weights."""
    moe_weight: Optional[np.ndarray] = None
    """MoE expert weights."""
    
    # Training information
    epoch: Optional[int] = None
    """Training epoch number."""
    
    def update(
        self,
        loss: float,
        y_true: Union[List[int], np.ndarray, torch.Tensor],
        y_pred: Union[List[int], np.ndarray, torch.Tensor],
        y_scores: Optional[Union[np.ndarray, torch.Tensor]] = None
    ) -> None:
        """Update metrics with new predictions and ground truth.
        
        Args:
            loss (float): Loss value for the current batch.
            y_true (Union[List[int], np.ndarray, torch.Tensor]): True labels.
            y_pred (Union[List[int], np.ndarray, torch.Tensor]): Predicted labels.
            y_scores (Optional[Union[np.ndarray, torch.Tensor]]): Predicted scores (optional).
        
        Updates:
            - loss, accuracy, precision, recall, f1 score
            - num_samples
            - per_class_accuracy
            - top-k accuracy (if y_scores are provided)
        """
        # Convert to numpy arrays
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.cpu().numpy()
        if isinstance(y_pred, torch.Tensor):
            y_pred = y_pred.cpu().numpy()
        if isinstance(y_scores, torch.Tensor):
            y_scores = y_scores.cpu().numpy()
        
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Update basic metrics
        self.loss = loss
        self.num_samples = len(y_true)
        
        # Calculate classification metrics
        self.accuracy = accuracy_score(y_true, y_pred)
        self.precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        self.recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        self.f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Calculate confusion matrix (commented out for performance)
        # self.confusion_matrix = confusion_matrix(y_true, y_pred)
        
        # Calculate per-class accuracy
        for class_id in np.unique(y_true):
            mask = y_true == class_id
            if mask.sum() > 0:
                self.per_class_accuracy[int(class_id)] = (
                    (y_pred[mask] == y_true[mask]).mean()
                )
        
        # Calculate top-k accuracy if scores are provided
        if y_scores is not None:
            for k in [1, 3, 5]:
                if k <= y_scores.shape[1]:
                    self.top_k_accuracy[k] = self._top_k_accuracy(
                        y_true, y_scores, k
                    )
    
    def _top_k_accuracy(
        self,
        y_true: np.ndarray,
        y_scores: np.ndarray,
        k: int
    ) -> float:
        """Calculate top-k accuracy."""
        top_k_preds = np.argsort(y_scores, axis=1)[:, -k:]
        correct = 0
        for i, true_label in enumerate(y_true):
            if true_label in top_k_preds[i]:
                correct += 1
        return correct / len(y_true)
    
    def merge(self, other: 'Metrics'):
        """Merge another metrics object."""
        if other.num_samples == 0:
            return
        
        # Weighted average
        total_samples = self.num_samples + other.num_samples
        
        if total_samples > 0:
            weight_self = self.num_samples / total_samples
            weight_other = other.num_samples / total_samples
            
            self.loss = self.loss * weight_self + other.loss * weight_other
            self.accuracy = self.accuracy * weight_self + other.accuracy * weight_other
            self.precision = self.precision * weight_self + other.precision * weight_other
            self.recall = self.recall * weight_self + other.recall * weight_other
            self.f1 = self.f1 * weight_self + other.f1 * weight_other
        
        self.num_samples = total_samples
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "loss": self.loss,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "num_samples": self.num_samples,
            "top_k_accuracy": self.top_k_accuracy,
            "per_class_accuracy": self.per_class_accuracy,
            "train_loss": self.train_loss,
            "train_samples": self.train_samples,
            "val_loss": self.val_loss,
            "val_samples": self.val_samples,
            "epoch": self.epoch
        }
    
    def __str__(self) -> str:
        """String representation."""
        parts = [
            f"loss: {self.loss:.4f}",
            f"acc: {self.accuracy:.4f}",
            f"prec: {self.precision:.4f}",
            f"rec: {self.recall:.4f}",
            f"f1: {self.f1:.4f}"
        ]
        
        if self.top_k_accuracy:
            for k, acc in sorted(self.top_k_accuracy.items()):
                parts.append(f"top{k}: {acc:.4f}")
        
        return " | ".join(parts)
    
    @property
    def val_accuracy(self) -> float:
        """Validation accuracy (compatibility property)."""
        return self.accuracy
    
    @property
    def train_sample_size(self) -> int:
        """Training sample size (compatibility property)."""
        return self.train_samples
    
    @property
    def val_sample_size(self) -> int:
        """Validation sample size (compatibility property)."""
        return self.val_samples


@dataclass
class MetricsTracker:
    """Metrics tracker for training progress."""
    train_metrics: List[Metrics] = field(default_factory=list)
    val_metrics: List[Metrics] = field(default_factory=list)
    test_metrics: Optional[Metrics] = None
    
    best_epoch: int = -1
    best_val_loss: float = float('inf')
    best_val_accuracy: float = 0.0
    
    def update_train(self, metrics: Metrics, epoch: int):
        """Update training metrics."""
        metrics.epoch = epoch
        self.train_metrics.append(metrics)
    
    def update_val(self, metrics: Metrics, epoch: int):
        """Update validation metrics."""
        metrics.epoch = epoch
        self.val_metrics.append(metrics)
        
        # Update best metrics
        if metrics.loss < self.best_val_loss:
            self.best_val_loss = metrics.loss
            self.best_val_accuracy = metrics.accuracy
            self.best_epoch = epoch
    
    def update_test(self, metrics: Metrics):
        """Update test metrics."""
        self.test_metrics = metrics
    
    def get_best_metrics(self) -> Optional[Metrics]:
        """Get best validation metrics."""
        if 0 <= self.best_epoch < len(self.val_metrics):
            return self.val_metrics[self.best_epoch]
        return None
    
    def get_latest_metrics(self) -> Tuple[Optional[Metrics], Optional[Metrics]]:
        """Get latest training and validation metrics."""
        train = self.train_metrics[-1] if self.train_metrics else None
        val = self.val_metrics[-1] if self.val_metrics else None
        return train, val
    
    def get_history(self) -> Dict[str, List[float]]:
        """Get metrics history."""
        history = defaultdict(list)
        
        # Training metrics
        for m in self.train_metrics:
            history["train_loss"].append(m.loss)
            history["train_accuracy"].append(m.accuracy)
        
        # Validation metrics
        for m in self.val_metrics:
            history["val_loss"].append(m.loss)
            history["val_accuracy"].append(m.accuracy)
            history["val_f1"].append(m.f1)
        
        return dict(history)
    
    def summary(self) -> str:
        """Generate summary."""
        lines = []
        
        if self.train_metrics:
            latest_train = self.train_metrics[-1]
            lines.append(f"Latest Train: {latest_train}")
        
        if self.val_metrics:
            latest_val = self.val_metrics[-1]
            lines.append(f"Latest Val: {latest_val}")
        
        if self.best_epoch >= 0:
            lines.append(
                f"Best Val: epoch {self.best_epoch}, "
                f"loss {self.best_val_loss:.4f}, "
                f"acc {self.best_val_accuracy:.4f}"
            )
        
        if self.test_metrics:
            lines.append(f"Test: {self.test_metrics}")
        
        return "\n\t - ".join(lines)


class MetricsAggregator:
    """Metrics aggregator for federated learning scenarios.
    
    Provides static methods to aggregate metrics and model weights
    across multiple clients in federated learning.
    """
    
    @staticmethod
    def aggregate_metrics(
        metrics_list: List[Metrics],
        weights: Optional[List[float]] = None
    ) -> Metrics:
        """Aggregate a list of Metrics objects.

        Uses metric.num_samples as weights if no explicit weights are provided.
        
        Aggregates:
            - loss, accuracy, precision, recall, f1 score
            - train_loss, val_loss
            - train_samples, val_samples, num_samples
            - cluster_label, moe_gate, moe_weight
            
        Args:
            metrics_list: List of Metrics objects to aggregate.
            weights: Optional weights for aggregation. If None, uses num_samples.
            
        Returns:
            Aggregated Metrics object.
        """
        if not metrics_list:
            return Metrics()
        
        if len(metrics_list) == 1:
            return metrics_list[0]
        
        # Calculate weights
        if weights is None:
            # Use sample count as weights
            weights = [m.num_samples for m in metrics_list]
        
        total_weight = sum(weights)
        if total_weight == 0:
            return Metrics()
        
        # Normalize weights
        weights = [w / total_weight for w in weights]
        
        # Aggregate metrics
        aggregated = Metrics()
        
        # Weighted average
        for metric, weight in zip(metrics_list, weights):
            aggregated.loss += metric.loss * weight
            aggregated.accuracy += metric.accuracy * weight
            aggregated.precision += metric.precision * weight
            aggregated.recall += metric.recall * weight
            aggregated.f1 += metric.f1 * weight
            aggregated.num_samples += metric.num_samples
            
            # Aggregate training and validation sample counts
            aggregated.train_samples += metric.train_samples
            aggregated.val_samples += metric.val_samples
            
            if metric.train_loss is not None:
                if aggregated.train_loss is None:
                    aggregated.train_loss = 0.0
                aggregated.train_loss += metric.train_loss * weight
            
            if metric.val_loss is not None:
                if aggregated.val_loss is None:
                    aggregated.val_loss = 0.0
                aggregated.val_loss += metric.val_loss * weight

            # Cluster state
            aggregated.cluster_label = metric.cluster_label
            if metric.moe_gate is not None:
                if aggregated.moe_gate is None:
                    aggregated.moe_gate = np.zeros_like(metric.moe_gate)
                aggregated.moe_gate += metric.moe_gate * weight

            if metric.moe_weight is not None:
                if aggregated.moe_weight is None:
                    aggregated.moe_weight = np.zeros_like(metric.moe_weight)
                aggregated.moe_weight += metric.moe_weight * weight
        
        return aggregated
    
    @staticmethod
    def aggregate_weights(
        weights_list: List[List[np.ndarray]],
        sample_sizes: List[int]
    ) -> List[np.ndarray]:
        """Aggregate model weights (FedAvg)."""
        if not weights_list:
            raise ValueError("No weights to aggregate")
        
        if len(weights_list) == 1:
            return weights_list[0]
        
        # Calculate total samples
        total_samples = sum(sample_sizes)
        if total_samples == 0:
            # If no sample info, use average aggregation
            total_samples = len(weights_list)
            sample_sizes = [1] * len(weights_list)
        
        # Initialize aggregated weights
        aggregated_weights = []
        
        # Aggregate each layer
        for layer_idx in range(len(weights_list[0])):
            # Weighted average
            layer_sum = None
            
            for client_weights, sample_size in zip(weights_list, sample_sizes):
                weight = sample_size / total_samples
                layer_weights = client_weights[layer_idx]
                
                if layer_sum is None:
                    layer_sum = layer_weights * weight
                else:
                    layer_sum += layer_weights * weight
            
            aggregated_weights.append(layer_sum)
        
        return aggregated_weights


# Evaluation functions
def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: str = "cuda"
) -> Metrics:
    """Evaluate model performance."""
    model.eval()
    metrics = Metrics()
    
    all_losses = []
    all_y_true = []
    all_y_pred = []
    all_y_scores = []
    
    with torch.no_grad():
        for batch in dataloader:
            inputs, targets = batch
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Collect results
            all_losses.append(loss.item())
            all_y_true.extend(targets.cpu().numpy())
            all_y_pred.extend(outputs.argmax(dim=1).cpu().numpy())
            all_y_scores.append(torch.softmax(outputs, dim=1).cpu().numpy())
    
    # Calculate average loss
    avg_loss = np.mean(all_losses)
    
    # Merge all scores
    all_y_scores = np.vstack(all_y_scores)
    
    # Update metrics
    metrics.update(avg_loss, all_y_true, all_y_pred, all_y_scores)
    
    return metrics


def print_classification_report(
    y_true: Union[List[int], np.ndarray],
    y_pred: Union[List[int], np.ndarray],
    class_names: Optional[List[str]] = None
):
    """Print classification report."""
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    )
    print(report)


# Convenience functions
def create_metrics_tracker() -> MetricsTracker:
    """Create metrics tracker."""
    return MetricsTracker()


def aggregate_client_metrics(
    client_metrics: Dict[int, Metrics]
) -> Metrics:
    """Aggregate client metrics convenience function."""
    metrics_list = list(client_metrics.values())
    return MetricsAggregator.aggregate_metrics(metrics_list)