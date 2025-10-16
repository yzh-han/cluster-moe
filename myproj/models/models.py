"""
Model Factory Functions

This module provides factory functions for creating various neural network architectures
used in federated learning experiments.
"""

import torch
import torch.nn as nn
import torchvision.models as models

from .hybrid import ResNet8, HybridResNet, Cluster, Cluster18, Common


def get_resnet18(num_classes: int = 10, pretrain: bool = True) -> nn.Module:
    """
    Create a ResNet18 model with specified number of classes.
    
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


def get_resnet8(num_classes: int = 10, residual_inplanes: int = 64) -> ResNet8:
    """
    Create a ResNet8 model for lightweight federated learning.
    
    Args:
        num_classes: Number of output classes
        residual_inplanes: Number of input planes for residual blocks
        
    Returns:
        ResNet8 model instance
    """
    return ResNet8([2, 2, 2], num_classes=num_classes, residual_inplanes=residual_inplanes)


def get_hybrid_resnet8(
    num_classes: int = 10, 
    num_experts: int = 4, 
    scale: int = 4, 
    topk: int = 2, 
    residual_inplanes: int = 64
) -> HybridResNet:
    """
    Create a hybrid ResNet8 model with MoE components.
    
    Args:
        num_classes: Number of output classes
        num_experts: Number of experts in MoE layers
        scale: Scaling factor for expert networks
        topk: Number of top experts to select
        residual_inplanes: Number of input planes for residual blocks
        
    Returns:
        HybridResNet model with ResNet8 architecture
    """
    cluster = Cluster([1, 1, 1], num_classes=num_classes, residual_inplanes=residual_inplanes)
    common = Common(
        [1, 1, 1], 
        num_classes=num_classes, 
        num_experts=num_experts,
        scale=scale, 
        topk=topk, 
        residual_inplanes=residual_inplanes
    )
    return HybridResNet(cluster, common, residual_inplanes=residual_inplanes)


def get_hybrid_resnet18(
    num_classes: int = 10, 
    num_experts: int = 4, 
    scale: int = 4, 
    topk: int = 2, 
    residual_inplanes: int = 64, 
    pretrain: bool = True
) -> HybridResNet:
    """
    Create a hybrid ResNet18 model with MoE components.
    
    Args:
        num_classes: Number of output classes
        num_experts: Number of experts in MoE layers
        scale: Scaling factor for expert networks
        topk: Number of top experts to select
        residual_inplanes: Number of input planes for residual blocks
        pretrain: Whether to use pre-trained weights for cluster component
        
    Returns:
        HybridResNet model with ResNet18 architecture
    """
    cluster = Cluster18(num_classes=num_classes, pretrain=pretrain)
    common = Common(
        [1, 1, 1], 
        num_classes=num_classes, 
        num_experts=num_experts,
        scale=scale, 
        topk=topk, 
        residual_inplanes=residual_inplanes
    )
    return HybridResNet(cluster, common, residual_inplanes=residual_inplanes, pretrain=pretrain)