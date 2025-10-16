"""
Drift Events Generator

This module provides functions for generating data drift events in federated learning
simulations. It supports both sudden (abrupt) and gradual drift patterns with
configurable parameters for magnitude, timing, and distribution.
"""

import numpy as np
from typing import Dict, Tuple, List, Union, Any

from myproj.common import my_config


def random_drift_events(
    n_event: int = 2, 
    n_group: int = 3,
    magnitude_range: Tuple[float, float] = (0.1, 0.5),
    start: float = 0.00,
    group_length: float = 0.3,
    drift_dist_range: Tuple[int, ...] = (1, 2, 3),
    gradual_length_range: Tuple[float, float] = (0.05, 0.15),
    seed: int = my_config["seed"]
) -> Dict[str, Dict[float, Dict[str, Union[float, int, Tuple[float, int]]]]]:
    """
    Generate random drift events for federated learning simulation.
    
    This function creates both sudden and gradual drift events distributed across
    multiple time groups. Each drift event has a magnitude, timing, and distribution
    pattern that can be used to simulate concept drift in federated learning scenarios.
    
    Args:
        n_event: Number of drift events per group and drift type
        n_group: Number of time groups to distribute events across
        magnitude_range: Range for drift magnitude (min, max)
        start: Starting time for the first group
        group_length: Duration of each time group
        drift_dist_range: Drift distance (1, 2, 3, etc.)
        gradual_length_range: Range for gradual drift duration (min, max)
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary containing:
            - 'sudden': Dict mapping time -> {magnitude, drift}
            - 'gradual': Dict mapping time -> {magnitude, drift: (duration, drift_type)}
    """
    rng = np.random.RandomState(seed)
    sudden = {}
    gradual = {}

    # Generate time groups
    groups = [
        (start + g * group_length, start + (g + 1) * group_length) 
        for g in range(n_group)
    ]
    
    for group_start, group_end in groups:
        # Generate sudden drift events
        sudden_times = rng.uniform(group_start, group_end, size=n_event)
        for t in sudden_times:
            t = round(float(t), 2)
            magnitude = round(float(rng.uniform(*magnitude_range)), 2)
            drift_dist = int(rng.choice(drift_dist_range))
            sudden[t] = {"magnitude": magnitude, "drift": drift_dist}

        # Generate gradual drift events
        gradual_times = rng.uniform(group_start, group_end, size=n_event)
        for t in gradual_times:
            t = round(float(t), 2)
            magnitude = round(float(rng.uniform(*magnitude_range)), 2)
            duration = round(float(rng.uniform(*gradual_length_range)), 2)
            drift_dist = int(rng.choice(drift_dist_range))
            gradual[t] = {"magnitude": magnitude, "drift": (duration, drift_dist)}

    return {'sudden': sudden, 'gradual': gradual}

    