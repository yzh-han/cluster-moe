"""
Drift Generation Module

This module provides utilities for generating data drift events in federated learning
scenarios. It supports both sudden and gradual drift patterns with configurable
magnitudes and distributions.

Key Components:
    - random_drift_events: Generate random drift events for simulation
"""

from .drift_events_generator import random_drift_events

__all__ = [
    'random_drift_events',
]