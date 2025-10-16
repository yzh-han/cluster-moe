"""Federated learning module for distributed machine learning experiments.

This module provides the core infrastructure for federated learning including:
- Server and client implementations
- Data distribution and drift simulation
- Retraining policies and strategies
- Communication protocols and proxies
"""

from .client import FederatedClient
from .server import FederatedServer
from .data_service import DataService, DataServiceConfig
from .data_drift import DriftController, DriftSet
from .retrain_policy import (
    PolicyType,
    RetrainPolicyManager, 
    RetrainDecision,
    RetrainPolicy
)
from .proxy import DataServiceProxy, ServerProxy

__all__ = [
    # Core components
    "FederatedClient",
    "FederatedServer",
    # Data services
    "DataService",
    "DataServiceConfig",
    # Drift management
    "DriftController", 
    "DriftSet",
    # Policies
    "PolicyType",
    "RetrainPolicyManager",
    "RetrainDecision",
    "RetrainPolicy",
    # Communication
    "DataServiceProxy",
    "ServerProxy",
]
