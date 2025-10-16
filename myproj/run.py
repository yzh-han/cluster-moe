#!/usr/bin/env python3
"""
Experiment Run Script 
"""

import argparse
import threading
import time
import sys
from pathlib import Path
from typing import Optional, Tuple, List

from myproj.common import my_config
from myproj.federate.server import FederatedServer
from myproj.federate.client import FederatedClient
from myproj.federate.retrain_policy import PolicyType, RetrainPolicyManager
from myproj.federate.data_drift import DriftSet, DriftController
from myproj.federate.data_service import DataService, DataServiceConfig
from myproj.models import get_resnet8, get_resnet18, get_hybrid_resnet8, get_hybrid_resnet18
from myproj.drift_generating.drift_events_generator import random_drift_events


def run_dataservice(dataset_name: str, total_rounds: int, num_partitions: int, seed_factor: int = 1):
    """
    Run the DataService with a DriftSet configuration.
    
    Args:
        dataset_name: Name of the dataset to be used
        total_rounds: Total number of training rounds
        num_partitions: Number of client partitions
        seed_factor: Factor to modify the random seed for generating drift events
    """
    print(f"Starting DataService with seed_factor {seed_factor}")
    rd_events = random_drift_events(seed=my_config["seed"] * seed_factor)
    
    drift_set = DriftSet(
        sudden=rd_events['sudden'],
        gradual=rd_events['gradual']
    )

    data_service_config = DataServiceConfig(
        # Service configuration
        host="0.0.0.0",
        port=my_config["data_server_port"],
        # Dataset configuration
        dataset_name=dataset_name,
        buffer_factor=5,
        # Federate configuration
        client_num=num_partitions,
        total_rounds=total_rounds,
        drift_set=drift_set,
    )
    data_service = DataService(data_service_config)
    data_service.start()


def run_server(
    num_partitions: int, 
    model, 
    policy: PolicyType, 
    total_rounds: int, 
    save_root: str, 
    enable_cluster: bool = False
):
    """
    Run the federated learning server.
    
    Args:
        num_partitions: Number of client partitions
        model: Model instance to be used
        policy: Retraining policy type
        total_rounds: Total number of training rounds
        save_root: Root directory for saving results
        enable_cluster: Whether to enable clustering functionality
    """
    policy_manager = RetrainPolicyManager(
        policy_type=policy,
        retrain_rounds=my_config["retrain_rounds"]
    )

    server = FederatedServer(
        num_partitions=num_partitions,
        model=model,
        policy_manager=policy_manager,
        total_rounds=total_rounds,
        save_root=Path(save_root),
        enable_cluster=enable_cluster,
    )

    print("Starting federated learning server...")
    server.start()


def run_client(
    model, 
    client_id: int, 
    save_root: str, 
    img_size: Optional[Tuple[int, int]] = None, 
    enable_cluster: bool = False
):
    """
    Run a federated learning client.
    
    Args:
        model: Model instance for the client
        client_id: Unique identifier for the client
        save_root: Root directory for saving client results
        img_size: Input image size (height, width)
        enable_cluster: Whether to enable clustering functionality
    """
    client = FederatedClient(
        cid=client_id,
        model=model,
        save_root=Path(save_root),
        img_size=img_size,
        enable_cluster=enable_cluster,
    )
    
    print(f"Starting client {client_id}...")
    client.run()


def get_model_factory(model_name: str):
    """
    Get the model factory function by name.
    
    Args:
        model_name: Name of the model architecture
        
    Returns:
        Model factory function
        
    Raises:
        ValueError: If model name is not supported
    """
    model_map = {
        "resnet8": get_resnet8,
        "resnet18": get_resnet18,
        "hybrid_resnet8": get_hybrid_resnet8,
        "hybrid_resnet18": get_hybrid_resnet18,
    }
    
    if model_name not in model_map:
        raise ValueError(f"Unsupported model: {model_name}. Available: {list(model_map.keys())}")
    
    return model_map[model_name]


def parse_policy_list(policy_str: str) -> List[PolicyType]:
    """
    Parse policy string into list of PolicyType enums.
    
    Args:
        policy_str: Comma-separated string of policy names
        
    Returns:
        List of PolicyType enums
    """
    policy_map = {
        "never": PolicyType.NEVER,
        "periodic": PolicyType.PERIODIC,
        "ga-all": PolicyType.GLOBAL_AVG,
        "ga-drop": PolicyType.SELECTIVE_AVG,
        "ac-drop": PolicyType.CLIENT,
        "ac-all": PolicyType.CLIENT_DROP,
        "cluster-moe": PolicyType.CLUSTER,
    }
    
    policies = []
    for policy_name in policy_str.split(","):
        policy_name = policy_name.strip().lower()
        if policy_name not in policy_map:
            raise ValueError(f"Unsupported policy: {policy_name}. Available: {list(policy_map.keys())}")
        policies.append(policy_map[policy_name])
    
    return policies


def run_single_training(
    path: str,
    num_partitions: int,
    dataset_name: str,
    num_classes: int,
    model_name: str,
    img_size: Optional[Tuple[int, int]],
    total_rounds: int,
    policies: List[PolicyType],
    threshold: float,
    cluster_threshold: float,
    trail: int = 1
):
    """
    Execute a single federated learning training session.
    
    Args:
        path: Root path containing pretrain/ directory with weights
        num_partitions: Number of clients in the federated learning setup
        dataset_name: Name of the dataset to be used
        num_classes: Number of classes in the dataset
        model_name: Model architecture name
        img_size: Size of the input images (if applicable)
        total_rounds: Total number of training rounds
        policies: List of retraining policies to be applied
        threshold: Threshold for the retraining policy
        cluster_threshold: Threshold for clustering
        trail: Trail number for this experiment
    """
    # Setup paths and configuration
    path = Path(path)
    save_root = path / dataset_name / f"{trail}"
    
    # Update global configuration
    my_config["seed"] = my_config.get("seed", 42) * trail
    my_config["threshold"] = threshold
    my_config["cluster_threshold"] = cluster_threshold
    
    # Get model factory
    model_factory = get_model_factory(model_name)
    
    print(f"=" * 60)
    print(f"Starting federated learning training session")
    print(f"Dataset: {dataset_name}")
    print(f"Model: {model_name}")
    print(f"Clients: {num_partitions}")
    print(f"Rounds: {total_rounds}")
    print(f"Policies: {[p.value for p in policies]}")
    print(f"Save path: {save_root}")
    print(f"=" * 60)
    
    for policy in policies:
        print(f"\n" + "-" * 40)
        print(f"Running policy: {policy.value}")
        print(f"Threshold: {threshold}")
        print(f"Cluster threshold: {cluster_threshold}")
        print(f"-" * 40)
        
        enable_cluster = (policy == PolicyType.CLUSTER)
        client_save_root = save_root / policy.value
        
        try:
            # 1. Start data service
            data_thread = threading.Thread(
                target=run_dataservice,
                args=(dataset_name, total_rounds, num_partitions, trail),
                daemon=True
            )
            data_thread.start()
            print(f"Data service starting for {dataset_name}...")
            time.sleep(10)  # Wait for data service to be ready
            
            # 2. Start server
            server_thread = threading.Thread(
                target=run_server,
                args=(
                    num_partitions, 
                    model_factory(num_classes=num_classes), 
                    policy, 
                    total_rounds, 
                    save_root, 
                    enable_cluster
                ),
                daemon=True
            )
            server_thread.start()
            time.sleep(5)  # Wait for server to be ready
            
            # 3. Start clients
            client_threads = []
            for cid in range(num_partitions):
                thread = threading.Thread(
                    target=run_client,
                    args=(
                        model_factory(num_classes=num_classes), 
                        cid, 
                        client_save_root, 
                        img_size, 
                        enable_cluster
                    ),
                    daemon=True
                )
                client_threads.append(thread)
                thread.start()
                time.sleep(0.1)  # Stagger client startup
            
            # Wait for training to complete
            print(f"Training in progress with policy {policy.value}...")
            server_thread.join()
            
            # Give some time for cleanup
            time.sleep(10)
            
            print(f"Completed training with policy {policy.value}")
            
        except KeyboardInterrupt:
            print(f"\nTraining interrupted by user for policy {policy.value}")
            break
        except Exception as e:
            print(f"Error during training with policy {policy.value}: {e}")
            continue
    
    print(f"\nAll training sessions completed!")
    print(f"Results saved to: {save_root}")


def main():
    """Main entry point for the script."""
    # set pretrain_sample_size = 0, will not skip any samples
    my_config["pretrain_sample_size"] = 0
    
    parser = argparse.ArgumentParser(
        description="Run a experiment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
            Examples:
            # Basic training run
            python -m myproj.run --path ./results \
                                    --partitions 2 \
                                    --dataset example_parquet \
                                    --model resnet8 \
                                    --classes 10 \
                                    --img-size 28 28 \
                                    --rounds 50 \
                                    --policies never,periodic,ga-all,ga-drop,ac-drop,ac-all

            # Training with clustering
            python -m myproj.run --path ./results \
                                    --dataset example_parquet \
                                    --model hybrid_resnet8 \
                                    --classes 10 \
                                    --img-size 28 28 \
                                    --rounds 50 \
                                    --policies cluster-moe \
                                    --cluster-threshold 0.35
        """
    )
    
    # Required arguments
    parser.add_argument("--path", type=str, required=True,
                       help="Root path containing pretrain/ directory with weights")
    parser.add_argument("--partitions", type=int, default=2,
                       help="Number of clients in federated learning setup")
    parser.add_argument("--dataset", type=str, required=True,
                       help="Name of the dataset (e.g., dg5_parquet, pacs_parquet)")
    parser.add_argument("--classes", type=int, required=True,
                       help="Number of classes in the dataset")
    parser.add_argument("--model", type=str, required=True,
                       choices=["resnet8", "resnet18", "hybrid_resnet8", "hybrid_resnet18"],
                       help="Model architecture to use")
    parser.add_argument("--rounds", type=int, required=True,
                       help="Total number of training rounds")
        
    # Optional arguments
    parser.add_argument("--img-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"),
                       help="Input image size (height width)")
    parser.add_argument("--policies", type=str, 
                       default="never,periodic,ga-all,ga-drop,ac-drop,ac-all",
                       help="Comma-separated list of policies (default: all except 'cluster-moe')")
    parser.add_argument("--threshold", type=float, default=0.7,
                       help="Threshold for retraining policy (default: 0.7)")
    parser.add_argument("--cluster-threshold", type=float, default=0.3,
                       help="Threshold for clustering (default: 0.3)")
    parser.add_argument("--trail", type=int, default=1,
                       help="Trail number for this experiment (default: 1)")
    
    args = parser.parse_args()
    
    # Parse policies
    try:
        policies = parse_policy_list(args.policies)
    except ValueError as e:
        print(f"Error parsing policies: {e}")
        sys.exit(1)
    
    # Convert img_size to tuple if provided
    img_size = tuple(args.img_size) if args.img_size else None
    
    # Run the training
    try:
        run_single_training(
            path=args.path,
            num_partitions=args.partitions,
            dataset_name=args.dataset,
            num_classes=args.classes,
            model_name=args.model,
            img_size=img_size,
            total_rounds=args.rounds,
            policies=policies,
            threshold=args.threshold,
            cluster_threshold=args.cluster_threshold,
            trail=args.trail
        )
    except Exception as e:
        print(f"Training failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
