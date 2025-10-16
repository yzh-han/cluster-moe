"""
Mixture of Experts (MoE) Components

This module provides the core components for implementing Mixture of Experts
in neural networks, including gating mechanisms and balance loss functions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class Gate(nn.Module):
    """
    Gating mechanism for Mixture of Experts.
    
    This gate determines the weights for combining outputs from multiple expert networks
    based on input features. It uses global average pooling followed by fully connected
    layers to compute expert weights.
    
    Args:
        in_channels: Number of input channels
        num_experts: Number of expert networks to gate
        hidden_dim: Hidden dimension for the gating network
    """
    
    def __init__(self, in_channels: int, num_experts: int, hidden_dim: int = 16):
        super().__init__()
        # Gate input: global average pooled features
        self.fc1 = nn.Linear(in_channels, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_experts)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute gating weights for expert selection.
        
        Args:
            x: Input tensor of shape [B, C, H, W]
            
        Returns:
            Gate weights of shape [B, num_experts] with softmax normalization
        """
        # x: [B, C, H, W] -> [B, C]
        pooled = F.adaptive_avg_pool2d(x, 1).squeeze(-1).squeeze(-1)
        logits = self.fc2(self.relu(self.fc1(pooled)))
        weights = torch.softmax(logits, dim=-1)
        return weights  # [B, num_experts]


def balance_loss(gate_list: List[torch.Tensor]) -> torch.Tensor:
    """
    Compute balance loss to encourage uniform expert utilization.
    
    This loss function encourages the gating mechanism to use all experts
    equally by minimizing the KL divergence between the average expert
    usage and a uniform distribution.
    
    Args:
        gate_list: List of gate weight tensors from different layers
        
    Returns:
        Average balance loss across all gate layers
    """
    loss = 0
    for gate_weights in gate_list:
        # Compute average expert utilization across batch
        expert_prob = gate_weights.mean(dim=0)
        # Target uniform distribution
        target = torch.full_like(expert_prob, 1.0 / expert_prob.size(0))
        # KL divergence loss
        loss += F.kl_div((expert_prob + 1e-8).log(), target, reduction='batchmean')
    return loss / len(gate_list)