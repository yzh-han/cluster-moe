"""
Models Module

This module provides various neural network architectures for federated learning,
including ResNet variants and hybrid models with Mixture of Experts (MoE).

Available Models:
    - ResNet8: Lightweight ResNet with 8 layers
    - ResNet18: Standard ResNet with 18 layers  
    - HybridResNet8: ResNet8 with MoE components
    - HybridResNet18: ResNet18 with MoE components

Available Components:
    - Gate: MoE gating mechanism
    - BasicBlock: Standard ResNet block
    - MoEBasicBlock: MoE-enabled ResNet block
    - Cluster: Cluster-specific model component
    - Common: Common model component for hybrid architectures
"""

from .models import (
    get_resnet18,
    get_resnet8, 
    get_hybrid_resnet8, 
    get_hybrid_resnet18,
)

from .hybrid import (
    ResNet8,
    MoEResNet8,
    HybridResNet,
    Cluster,
    Cluster18,
    Common,
    BasicBlock,
    MoEBasicBlock,
    Stem,
    Residual,
    FcHead,
)

from .moe import (
    Gate,
    balance_loss,
)

__all__ = [
    # Factory functions
    'get_resnet18',
    'get_resnet8',
    'get_hybrid_resnet8', 
    'get_hybrid_resnet18',
    
    # Model classes
    'ResNet8',
    'MoEResNet8', 
    'HybridResNet',
    'Cluster',
    'Cluster18',
    'Common',
    
    # Building blocks
    'BasicBlock',
    'MoEBasicBlock',
    'Stem',
    'Residual', 
    'FcHead',
    
    # MoE components
    'Gate',
    'balance_loss',
]