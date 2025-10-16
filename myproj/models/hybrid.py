"""
Cluster-MoE

This module provides Cluster-MoE: hybrid ResNet architectures that combine traditional ResNet blocks
with Mixture of Experts (MoE) components for federated learning scenarios.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import List, Tuple

from .moe import Gate


def _get_resnet18_base(num_classes: int = 10, pretrain: bool = False) -> nn.Module:
    """
    Internal helper to get base ResNet18 model.
    
    Args:
        num_classes: Number of output classes
        pretrain: Whether to use pre-trained weights
        
    Returns:
        ResNet18 model with modified final layer
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrain else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


class BasicBlock(nn.Module):
    """
    Basic block for ResNet, used in shallow networks like ResNet-8.
    
    This is a simplified version of the standard ResNet BasicBlock with
    batch normalization and ReLU activation.
    """
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super(BasicBlock, self).__init__()
        
        # Main path
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Residual connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class Stem(nn.Module):
    """
    Stem block for ResNet, used to connect input channels to the first block.
    
    Uses ResNet18's initial layers for feature extraction consistency.
    """
    
    def __init__(self, in_channels: int = 3, out_channels: int = 64, pretrain: bool = False):
        super(Stem, self).__init__()
        resnet18 = _get_resnet18_base(num_classes=10, pretrain=pretrain)
        self.conv1 = resnet18.conv1
        self.bn1 = resnet18.bn1
        self.relu = resnet18.relu
        self.maxpool = resnet18.maxpool
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        return x
class Residual(nn.Module):
    """
    Residual block for ResNet, used to connect layers with different channel dimensions.
    
    Creates a sequence of BasicBlock layers with proper channel scaling.
    """
    
    def __init__(self, layers: List[int], inplanes: int = 64):
        super(Residual, self).__init__()
        self.inplanes = inplanes

        self.layer1 = self._make_layer(inplanes, layers[0], stride=1)
        self.layer2 = self._make_layer(inplanes*2, layers[1], stride=2)
        self.layer3 = self._make_layer(inplanes*4, layers[2], stride=2)
    
    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        layers = []
        layers.append(BasicBlock(self.inplanes, planes, stride))
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x

    
class FcHead(nn.Module):
    """
    Fully connected head for ResNet, used to connect the last layer's output to num_classes.
    
    Applies global average pooling followed by a linear classifier.
    """
    
    def __init__(self, in_features: int = 256, num_classes: int = 10):
        super(FcHead, self).__init__()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class ResNet8(nn.Module):
    """
    Lightweight ResNet with 8 layers for federated learning scenarios.
    
    This is a simplified ResNet architecture designed for faster training
    and inference in resource-constrained federated learning environments.
    """
    
    def __init__(self, layers: List[int], num_classes: int = 10, residual_inplanes: int = 64):
        super(ResNet8, self).__init__()

        self.stem = Stem(in_channels=3, out_channels=residual_inplanes)
        self.residual = Residual(layers, residual_inplanes)
        self.fc_head = FcHead(in_features=residual_inplanes*4, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.residual(x)
        x = self.fc_head(x)
        return x

# MoE Related Classes

class ScaledBasicBlock(nn.Module):
    """
    Scaled BasicBlock for MoE experts.
    
    This block supports scaling down the number of channels to reduce
    computational cost while maintaining representational capacity.
    """
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, scale: int = 1):
        super().__init__()
        mid_channels = int(out_channels // scale)
        
        self.conv1 = nn.Conv2d(in_channels, mid_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        # 1x1 convolution to restore dimensions
        self.proj = nn.Conv2d(mid_channels, out_channels, 1, 1, 0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.proj(out)
        return out
    

class MoEBasicBlock(nn.Module):
    """
    MoE-enabled BasicBlock with multiple expert networks.
    
    This block contains multiple scaled expert networks and uses gating
    to select the top-k experts for each input.
    """
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        stride: int = 1, 
        num_experts: int = 4, 
        scale: int = 2, 
        topk: int = 2
    ):
        super().__init__()
        self.topk = topk
        self.num_experts = num_experts

        self.experts = nn.ModuleList([
            ScaledBasicBlock(in_channels, out_channels, stride, scale=scale)
            for _ in range(num_experts)
        ])

        self.gate = Gate(in_channels, num_experts)
        
        # Residual connection (external)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x.size(0)   # batch size

        gate_weights: torch.Tensor = self.gate(x)  # [B, num_experts]

        # Top-k sparse gating
        top_val, top_idx = gate_weights.topk(self.topk, dim=1)   # [B, topk], [B, topk]
        sparse_weights = torch.zeros_like(gate_weights)
        # Only keep top-k experts
        sparse_weights.scatter_(1, top_idx, top_val)
        # Normalize sparse weights
        sparse_weights = sparse_weights / (sparse_weights.sum(dim=1, keepdim=True) + 1e-8)

        expert_outs = []
        for expert in self.experts:
            expert_outs.append(expert(x).unsqueeze(1))  # [B,1,C,H,W]

        expert_outs = torch.cat(expert_outs, dim=1)    # [B,num_experts,C,H,W]

        # [B, num_experts, 1, 1, 1]        
        sparse_weights_view = sparse_weights.view(B, self.num_experts, 1, 1, 1)
        out = (expert_outs * sparse_weights_view).sum(dim=1)  # [B,C,H,W]
        out += self.shortcut(x)
        out = F.relu(out)
        return out, gate_weights

class MoEResidual(nn.Module):
    """
    MoE Residual block for ResNet with expert networks.
    
    This module creates a sequence of MoE-enabled layers where each layer
    contains multiple expert networks that are selected via gating.
    """
    
    def __init__(
        self, 
        layers: List[int], 
        num_experts: int = 4,
        scale: int = 2, 
        topk: int = 2, 
        inplanes: int = 64
    ):
        super(MoEResidual, self).__init__()
        self.inplanes = inplanes

        self.layer1: nn.Sequential = self._make_layer(
            inplanes, layers[0], stride=1, num_experts=num_experts, scale=scale, topk=topk)
        # 64 -> 128
        self.layer2: nn.Sequential = self._make_layer(
            inplanes*2, layers[1], stride=2, num_experts=num_experts, scale=scale, topk=topk)
        # 128 -> 256
        self.layer3: nn.Sequential = self._make_layer(
            inplanes*4, layers[2], stride=2, num_experts=num_experts, scale=scale, topk=topk)

    def _make_layer(
        self, 
        planes: int, 
        blocks: int, 
        stride: int = 1, 
        num_experts: int = 4, 
        scale: int = 2, 
        topk: int = 2
    ) -> nn.Sequential:
        """Create a layer with MoEBasicBlock"""
        layers = []

        # Append the first block [current self.inplanes->planes] [may have different stride]
        layers.append(MoEBasicBlock(self.inplanes, planes, stride, num_experts=num_experts, scale=scale, topk=topk))

        # Set self.inplanes to planes after the first block
        self.inplanes = planes

        # Append the remaining blocks [planes->planes] [stride=1]
        for _ in range(1, blocks):
            layers.append(MoEBasicBlock(self.inplanes, planes, num_experts=num_experts, scale=scale, topk=topk))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        gate_all = []

        # First layer
        for block in self.layer1:
            x, gate_weights = block(x)
            gate_all.append(gate_weights)
        # Second layer
        for block in self.layer2:
            x, gate_weights = block(x)
            gate_all.append(gate_weights)
        # Third layer
        for block in self.layer3:
            x, gate_weights = block(x)
            gate_all.append(gate_weights)
        
        return x, gate_all
    

class MoEResNet8(nn.Module):
    """
    ResNet8 with Mixture of Experts.
    
    This model replaces the standard residual blocks with MoE-enabled blocks
    that can dynamically select expert networks based on input features.
    """
    
    def __init__(
        self, 
        layers: List[int], 
        num_classes: int = 10, 
        num_experts: int = 4,
        scale: int = 2, 
        topk: int = 2, 
        residual_inplanes: int = 64
    ):
        super(MoEResNet8, self).__init__()

        self.stem = Stem(in_channels=3, out_channels=residual_inplanes)
        self.residual = MoEResidual(
            layers, num_experts=num_experts, scale=scale, topk=topk, inplanes=residual_inplanes)
        self.fc_head = FcHead(in_features=residual_inplanes*4, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        x = self.stem(x)
        x, gate_all = self.residual(x)
        x = self.fc_head(x)
        return x, gate_all

# Cluster-MoE (Hybrid Model Components)

class Cluster(nn.Module):
    """
    Cluster-specific component of hybrid ResNet.
    
    This component focuses on learning cluster-specific features using
    traditional ResNet architecture.
    """
    
    def __init__(self, layers: List[int], num_classes: int = 10, residual_inplanes: int = 64):
        super(Cluster, self).__init__()
        self.residual = Residual(layers, residual_inplanes)
        self.fc_head = FcHead(in_features=residual_inplanes*4, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.residual(x)
        x = self.fc_head(x)
        return x
    

class Cluster18(nn.Module):
    """
    ResNet18-based cluster component for hybrid models.
    
    Uses ResNet18 layers for cluster-specific feature learning with
    optional pre-trained weights.
    """
    
    def __init__(self, num_classes: int = 10, pretrain: bool = False):
        super().__init__()
        resnet18 = _get_resnet18_base(num_classes=num_classes, pretrain=pretrain)

        self.layer1 = resnet18.layer1
        self.layer2 = resnet18.layer2
        self.layer3 = resnet18.layer3
        self.layer4 = resnet18.layer4
        self.avgpool = resnet18.avgpool
        self.fc = resnet18.fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class Common(nn.Module):
    """
    Common component of hybrid ResNet with MoE.
    
    This component learns common features across clusters using
    MoE-enabled ResNet blocks.
    """
    
    def __init__(
        self, 
        layers: List[int], 
        num_classes: int = 10, 
        num_experts: int = 4,
        scale: int = 2, 
        topk: int = 2, 
        residual_inplanes: int = 64
    ):
        super(Common, self).__init__()
        self.residual = MoEResidual(
            layers, num_experts=num_experts, scale=scale, topk=topk, inplanes=residual_inplanes)
        self.fc_head = FcHead(in_features=residual_inplanes*4, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        x, gate_all = self.residual(x)
        x = self.fc_head(x)
        return x, gate_all


class HybridResNet(nn.Module):
    """
    Cluster-MoE (Hybrid ResNet) combining cluster-specific and common components.

    This model dynamically combines outputs from a cluster-specific pathway
    and a common MoE pathway using learned gating weights.
    """
    
    def __init__(
        self,
        cluster: Cluster,
        common: Common,
        residual_inplanes: int = 64,
        pretrain: bool = False
    ):
        super(HybridResNet, self).__init__()
        self.common_stem = Stem(in_channels=3, out_channels=residual_inplanes, pretrain=pretrain)
        self.gate = Gate(residual_inplanes, num_experts=2)
        self.cluster = cluster
        self.common = common

    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for the HybridResNet model.

        Args:
            x: Input tensor of shape [B, C, H, W]

        Returns:
            Tuple containing:
                - Final output: Combined predictions [B, num_classes]
                - MoE gates: Stacked gate weights from common pathway
                - Hybrid gate: Weights for combining cluster and common outputs [B, 2]
        """
        # Common stem for both pathways
        x = self.common_stem(x)

        # Cluster-specific pathway
        cluster_x = self.cluster(x)
        
        # Common MoE pathway  
        common_x, moe_gates = self.common(x)  # [B, num_classes], List[gates]
        
        # Hybrid gating between cluster and common
        weights = self.gate(x)  # [B, 2]
        w_cluster = weights[:, 0:1]
        w_common = weights[:, 1:2]

        w_cluster = w_cluster.expand_as(cluster_x)
        w_common = w_common.expand_as(common_x)
        x = w_cluster * cluster_x + w_common * common_x

        return x, torch.stack(moe_gates, dim=1), weights