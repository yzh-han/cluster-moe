"""
Benchmark Module

This module provides comprehensive analysis and visualization tools for federated learning
experiments. It includes functionality for analyzing accuracy trends, computational costs,
and efficiency metrics across different retraining policies.

Key Components:
    - ExperimentAnalyzer: Main class for experiment analysis and visualization
    - analyze_experiments: Simple function for one-click analysis
    - Legacy functions: Backward-compatible functions for existing code

Features:
    - Accuracy trend analysis with retrain markers
    - Computational cost accumulation tracking
    - Policy efficiency comparison
    - Multi-trail analysis and averaging
    - High-quality chart generation
"""

from .analyze_simple import ExperimentAnalyzer, analyze_experiments
from .analyze import (
    merge_train,
    plot_metrics,
    plot_server_metrics,
    analyze_retrain_summary,
    analyze_policy_efficiency,
)

__all__ = [
    # Main analysis tools
    'ExperimentAnalyzer',
    'analyze_experiments',
    
    # Legacy functions (backward compatibility)
    'merge_train',
    'plot_metrics', 
    'plot_server_metrics',
    'analyze_retrain_summary',
    'analyze_policy_efficiency',
]