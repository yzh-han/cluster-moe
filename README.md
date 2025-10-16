# Cluster-MoE

## Overview

This repository is for Cluster-MoE, it contains the implementation of a FCL system with pluggable retraining policies include Cluster-MoE policy, using Mixture of Experts (MoE) architectures for handling Asynchronous Drift. It is designed to evaluate various FCL retraining strategies under asynchronous concept drift.

### Key Features

- **Multiple Model Architectures**: ResNet8/18 and Cluster-MoE8/18
- **Pluggable Retraining Policies**: 7 different strategies for handling client drift
- **Data Drift Simulation**: Configurable sudden and gradual drift events
- **Multi-Dataset Support**: DG5, PACS, and DomainNet datasets
- **Comprehensive Analysis**: Automated plotting and performance analysis tools
- **Reproducible Experiments**: Multi-trail execution with statistical significance testing

## Architecture Overview

The system implements a client-server federated learning framework with the following components:

``` bash
┌───────────────────┐    ┌─────────────────┐    ┌───────────────────┐
│    Data Service   │    │   FL Clients    │    │     FL Server     │
│                   │    │                 │    │ • Gla. Model Mana.│
│ • Drift Controller│◄──►│ • Local Model   │◄──►│ • Policy Mana.    │
│ • Data Storage    │    │ • Acc. Monitor  │    │ • Coor. Controller│
│ • Stream Manager  │    │ • Training Mana.│    │ • Aggregator      │
└───────────────────┘    └─────────────────┘    └───────────────────┘
```

## Quick Start

### 1. Installation

**Note: This system requires `python3.12`.**

```bash
# Create venv and activate
python3.12 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

### 2. Dataset Preparation

Place datasets in the `datasets/` directory with the following structure:

```bash
datasets/
├── pacs_parquet/               # dataset 1 using for experiment in dissertation
├── drift_domain_net_parquet/   # dataset 2 using for experiment in dissertation
├── dg5_parquet/                # dataset 3 using for experiment in dissertation
└── example_parquet/            # very small dataset to test system
```

As size limited, only `example_parquet` is included for testing system to submit.

### 3. Pretrain Models

Before running federated learning experiments, you need to pretrain models on each dataset:

```bash
# Pretrain all models for all available datasets
python -m myproj.pre_train

# The pre_train.py script will automatically:
# 1. Check which datasets are available in datasets/ directory
# 2. Pretrain appropriate models for each dataset
# 3. Save models to pretrain/ directory with proper structure
```

#### Manual Pretraining Configuration

You can also configure specific pretraining by editing the configurations in `pre_train.py`:

```python
# Predefined configurations for different datasets and models
configs = [
    ("dg5_parquet", get_resnet8(num_classes=10), None),
    ("dg5_parquet", get_hybrid_resnet8(num_classes=10), None),
    ("pacs_parquet", get_resnet18(num_classes=7, pretrain=True), (224, 224)),
    ("pacs_parquet", get_hybrid_resnet18(num_classes=7, pretrain=True), (224, 224)),
    ("drift_domain_net_parquet", get_resnet18(num_classes=7, pretrain=True), (224, 224)),
    ("drift_domain_net_parquet", get_hybrid_resnet18(num_classes=7, pretrain=True), (224, 224)),
    ("example_parquet", get_resnet8(num_classes=10), None),
    ("example_parquet", get_hybrid_resnet8(num_classes=10), None),
]
```

#### Expected Pretrained Model Structure

After pretraining, directory should look like:

```bash
pretrain/
├── dg5_parquet/
│   ├── resnet8.pth           # ResNet8 pretrained on DG5
│   └── hybridresnet.pth      # Hybrid ResNet8 with MoE
├── pacs_parquet/
│   ├── resnet18.pth          # ResNet18 pretrained on PACS
│   └── hybridresnet.pth      # Hybrid ResNet18 with MoE
├── drift_domain_net_parquet/
│   ├── resnet18.pth          # ResNet18 pretrained on DomainNet
│   └── hybridresnet.pth      # Hybrid ResNet18 with MoE
└── example_parquet/
    ├── resnet8.pth           # ResNet8 for testing
    └── hybridresnet.pth      # Hybrid ResNet8 for testing
```

### 4. Run Experiments

**Important**: For experiments to load pretrained models correctly, a `pretrain/` directory must be placed inside **each trail directory**. The system creates trail-specific directories and expects pretrained models to be available in each trail's subdirectory.

#### Required Directory Structure for Experiments

```bash
# Correct structure - pretrain/ directory in each trail folder
./saves/dg5_parquet/1/           # Trail 1
├── pretrain/                    # Required for this trail
│   ├── hybridresnet.pth
│   └── resnet8.pth
├── never/                       # Policy results
├── periodic/
├── client_drop/
├── global_avg/
├── selective_avg/
└── cluster/

./saves/dg5_parquet/2/           # Trail 2
├── pretrain/                    # Required for this trail
│   ├── hybridresnet.pth
│   └── resnet8.pth
└── (policy results...)
```

#### Basic Experiments

```bash
# Run a basic experiment on example dataset
python -m myproj.run --path ./results \
                     --partitions 2 \
                     --dataset example_parquet \
                     --model resnet8 \
                     --classes 10 \
                     --rounds 50 \
                     --policies never,periodic \
                     --trail 1

# Run experiments with clustering example
python -m myproj.run --path ./results \
                        --dataset example_parquet \
                        --model hybrid_resnet8 \
                        --classes 10 \
                        --img-size 28 28 \
                        --rounds 50 \
                        --trail 1 \
                        --policies cluster-moe \
                        --cluster-threshold 0.35

# # Run experiments in dissertation (all policies) need related dataset
# python -m myproj.run_experiment
```

### 5. Analyze Results

```bash
# Generate analysis plots and metrics
python -m myproj.plot_results --results_root results \
                              --output_dir analysis_output \
                              --datasets example_parquet \
                              --trails 1

# # Analyze multiple datasets and trails example
# python -m myproj.plot_results --results_root results \
#                               --output_dir analysis_output \
#                               --datasets dg5_parquet pacs_parquet drift_domain_net_parquet \
#                               --trails 1 2 3 4 5
```

#### Analysis Output Structure

After running the analysis, you'll get the following directory structure:

```bash
analysis_output/
├── overall_summary.csv         # Cross-dataset performance summary
├── dg5_parquet/                    # 1 dataset analysis
│   ├── efficiency.csv                  # Cross-trail efficiency metrics
│   ├── efficiency_trail_1.csv          # Trail 1 specific efficiency
│   ├── accuracy_comparison.png         # Accuracy comparison across policies
│   ├── accuracy_trail_1.png            # Trail 1 accuracy over time
│   ├── computational_cost.png          # Cost comparison across policies
│   └── computational_cost_trail_1.png  # Trail 1 cost accumulation
├── other dataset
```

#### Analysis Files Description

| File Type | Description |
|-----------|-------------|
| `overall_summary.csv` | Performance summary across all datasets and policies |
| `efficiency.csv` | Cross-trail efficiency metrics for each policy |
| `efficiency_trail_*.csv` | Trail-specific efficiency data |
| `accuracy_comparison.png` | Policy performance comparison visualization |
| `accuracy_trail_*.png` | Individual trail accuracy progression |
| `computational_cost.png` | Resource usage comparison across policies |
| `computational_cost_trail_*.png` | Trail-specific computational cost analysis |

## Model Architectures

### Standard Models

- **ResNet8**: Lightweight 8-layer ResNet for efficient training
- **ResNet18**: Standard 18-layer ResNet for higher capacity

### Cluster-MoE (Hybrid Models with MoE)

- **HybridResNet8**: ResNet8 with MoE blocks for specialized learning
- **HybridResNet18**: ResNet18 with MoE blocks for complex scenarios

The hybrid models combine:

- **Common Component**: Shared feature extraction layers
- **Cluster Component**: Specialized MoE blocks with gating mechanisms
- **Dynamic Routing**: Adaptive expert selection based on input patterns

## Retraining Policies

The system implements 7 different retraining policies to handle concept drift:

| Policy | Code | Description | Use Case |
|--------|------|-------------|----------|
| Never | `never` | No retraining performed | Baseline comparison |
| Periodic | `periodic` | Fixed interval retraining | Regular maintenance |
| Global Average | `ga-all` | Retrain all when global accuracy drops | System-wide issues |
| Selective Average | `ga-drop` | Retrain only low-performing clients | Targeted intervention |
| Client Trigger | `ac-drop` | Retrain affected clients when drift detected | Reactive approach |
| Client All | `ac-all` | Retrain all when any client detects drift | Conservative approach |
| Cluster MoE | `cluster-moe` | MoE-based clustering with specialized training | Advanced adaptation |

## Configuration

The system is configured through `pyproject.toml`:

```toml
[tool.myproj.config]
# Logging
log_level = "INFO"

# Runtime Configuration
seed = 42                     # Random seed based

# Training Parameters
device = "cuda"               # Training device
batch_size = 5               # Client batch size
epochs = 20                  # Local epochs per round
lr = 0.001                   # Learning rate
patience = 8                 # Early stopping patience

# Retraining Configuration
retrain_rounds = 12          # Server retraining rounds
retrain_interval = 50        # Periodic policy interval
cooldown = 30                # Cooldown after retraining
threshold = 0.70             # Accuracy threshold
buffer_size = 50             # Client drift detection buffer
temporal_sensitivity = 50    # Temporal drift sensitivity

# MoE Configuration
balance_weight = 0.05        # Expert balancing weight
```

## Usage Examples

### Command Line Interface

#### Running Experiment

```bash
python -m myproj.run --path <path> --dataset <dataset_name> --model <model_name> \
                     --classes <num_classes> --rounds <num_rounds> [OPTIONS]

# Required arguments:
#   --path          Root path, if containing pretrain/<model>.pth, will load pretraiin weights
#   --dataset       Dataset name (e.g., dg5_parquet, pacs_parquet, drift_domain_net_parquet)
#   --model         Model architecture (resnet8, resnet18, hybrid_resnet8, hybrid_resnet18)
#   --classes       Number of classes in the dataset
#   --rounds        Total number of training rounds

# Optional arguments:
#   --partitions    Number of clients (default: 2)
#   --img-size      Resize to img-size
#   --policies      Comma-separated policies (default: never,periodic,ga-all,ga-drop,ac-drop,ac-all)
#   --threshold     Retraining threshold (default: 0.7)
#   --cluster-threshold  Clustering threshold (default: 0.3)
#   --trail         Trail number (default: 1)
```

#### Analysis Command Format

```bash
python -m myproj.plot_results --results_root <results_root> --output_dir <output_dir> \
                              --datasets <dataset1> [dataset2 ...] --trails <trail1> [trail2 ...]

# Required arguments:
#   --results_root  Root directory containing experiment results
#   --output_dir    Directory to save analysis output
#   --datasets      List of dataset names to analyze
#   --trails        List of trail numbers to analyze

# Optional arguments:
#   --single_dataset  Analyze only one specific dataset
```

## Data Drift Configuration

The system supports two approaches for configuring drift events: **manual configuration** and **automatic random generation**.

### Manual Drift Configuration

For controlled experiments, you can manually specify drift events:

```python
# Sudden drift events: timestamp -> {magnitude, drift_target}
sudden_events = {
    0.1: {"magnitude": 0.5, "drift": 1},   # 10% through training
    0.6: {"magnitude": 0.3, "drift": 2},   # 60% through training
}

# Gradual drift events: timestamp -> {magnitude, (duration, target)}
gradual_events = {
    0.3: {"magnitude": 0.4, "drift": (0.2, 1)},  # 20% duration drift
}

drift_set = DriftSet(sudden=sudden_events, gradual=gradual_events)
```

### Automatic Random Drift Generation

The system automatically generates random drift events using `random_drift_events()` with configurable parameters:

```python
from myproj.drift_generating.drift_events_generator import random_drift_events

# Generate random drift events with default parameters
rd_events = random_drift_events(
    n_event=2,                           # Number of events per group per type
    n_group=3,                           # Number of time groups
    magnitude_range=(0.1, 0.5),          # Drift magnitude range
    start=0.00,                          # Starting time
    group_length=0.3,                    # Duration of each time group
    drift_dist_range=(1, 2, 3),          # Available drift distances
    gradual_length_range=(0.05, 0.15),   # Gradual drift duration range
    seed=42                              # Random seed for reproducibility
)

# Example generated events:
# rd_events = {
#     'sudden': {
#         0.11: {'magnitude': 0.39, 'drift': 1},
#         0.29: {'magnitude': 0.34, 'drift': 2},
#         0.67: {'magnitude': 0.21, 'drift': 3}
#     },
#     'gradual': {
#         0.05: {'magnitude': 0.25, 'drift': (0.12, 2)},
#         0.41: {'magnitude': 0.18, 'drift': (0.08, 1)},
#         0.73: {'magnitude': 0.33, 'drift': (0.14, 3)}
#     }
# }
```

### Drift Event Parameters

- **Timestamp**: Relative time during training (0.0 = start, 1.0 = end)
- **Magnitude**: Intensity of the drift (0.0 = no change, 1.0 = complete change)
- **Drift Distance**: Distance to Target domain (1, 2, 3, etc.)
- **Duration** (gradual only): How long the transition takes

## Project Structure

``` bash
myproj/
├── federate/               # Federated learning core
│   ├── server.py               # FL server with aggregation
│   ├── client.py               # FL client with drift detection
│   ├── data_service.py         # Data streaming service
│   ├── data_drift.py           # Drift simulation logic
│   ├── retrain_policy.py       # Retraining strategies
│   └── utils/                  # Utility functions
├── models/                 # Neural network architectures
│   ├── models.py               # All models
│   ├── hybrid.py               # MoE hybrid architectures
│   └── moe.py                  # Mixture of Experts components
├── training/                   # Training utilities
│   ├── trainer.py              # Unified FL trainer
│   ├── metrics.py              # Performance metrics
│   └── config.py               # Training configuration
├── data/                       # Data handling utilities
├── drift_generating/           # Drift event generators
├── benchmark/                  # Benchmarking tools
├── common/                     # Shared utilities
│   # Scripts 
├── run.py                  # Single experiment runner
├── run_experiment.py       # Full experiment suite
├── plot_results.py         # Analysis and plotting
├── pre_train.py            # Model pretraining
└── convert_dataset.py      # Dataset conversion tools

datasets/                       # Experimental datasets
results/                        # Experiment outputs
analysis_output/                # Generated analysis
pretrain/                       # Pretrained models
```

## Performance Metrics

The system tracks comprehensive performance metrics:

- **Accuracy**: Classification accuracy over time
- **Loss**: Training and validation loss curves  
- **Computational Cost**: Training time and resource usage
- **Drift Detection**: True/false positive rates for drift events
- **Retraining Efficiency**: Cost-benefit analysis of different policies
