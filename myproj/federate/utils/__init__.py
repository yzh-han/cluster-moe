"""Utilities for federated learning communication and infrastructure.

This module provides utility functions and decorators for:
- RPC communication between federated components
- Message handling and serialization
- Network utilities
"""

from .rpc import rpc_method, RPCClient

__all__ = [
    "rpc_method",
    "RPCClient"
]