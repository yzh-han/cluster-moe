"""
Federated Learning Experiment Runner

Execute a all experiments in dissertation

- Multiple datasets (DG5, PACS, DomainNet)
- Various model architectures (ResNet8/18, Cluster-MoE8/18)
- Different retraining policies (Never, Periodic, Global/Selective Average, Client-based, Clustering)
- Configurable data drift events (sudden and gradual)
- Multi-trail experimental runs for statistical significance
"""

from pathlib import Path
import threading
import time
from typing import Tuple, List, Callable

from myproj.common import my_config
from myproj.federate.server import FederatedServer
from myproj.federate.client import FederatedClient
from myproj.federate.retrain_policy import PolicyType, RetrainPolicyManager
from myproj.federate.data_drift import DriftSet, DriftController
from myproj.federate.data_service import DataService, DataServiceConfig
from myproj.models import get_resnet8, get_resnet18, get_hybrid_resnet8, get_hybrid_resnet18
from myproj.drift_generating.drift_events_generator import random_drift_events 


def run_dataservice(dataset_name: str, total_rounds: int, num_partitions: int, seed_factor: int = 1) -> None:
    """
    Initialize and start the data service with drift events configuration.
    
    This function creates random drift events (both sudden and gradual) and configures
    a DataService that manages data distribution to federated clients during training.
    
    Args:
        dataset_name: Name of the dataset to use (e.g., "dg5_parquet", "pacs_parquet")
        total_rounds: Total number of training rounds for the experiment
        num_partitions: Number of client partitions in the federated setup
        seed_factor: Multiplicative factor for random seed to ensure reproducible drift events
    
    Note:
        The function generates random drift events with the following structure:
        - Sudden drift: {timestamp: {'magnitude': float, 'drift': int}}
        - Gradual drift: {timestamp: {'magnitude': float, 'drift': (duration, target)}}
    """
    print(f"Initializing data service with seed_factor: {seed_factor}")
    
    # Generate random drift events using configured seed
    rd_events = random_drift_events(seed=my_config["seed"] * seed_factor)
    
    # Create drift set configuration
    drift_set = DriftSet(
        sudden=rd_events['sudden'],
        gradual=rd_events['gradual']
    )
    
    # Example drift event structures (for reference):
    # Sudden drift events:
    # {0.11: {'magnitude': 0.39, 'drift': 1},
    #  0.29: {'magnitude': 0.34, 'drift': 2},
    #  0.36: {'magnitude': 0.17, 'drift': 2}}
    #
    # Gradual drift events:
    # {0.02: {'magnitude': 0.11, 'drift': (0.15, 2)},
    #  0.05: {'magnitude': 0.45, 'drift': (0.11, 3)},
    #  0.39: {'magnitude': 0.16, 'drift': (0.08, 3)}}

    # Configure data service with drift events
    data_service_config = DataServiceConfig(
        # Service configuration
        host="0.0.0.0",
        port=my_config["data_server_port"],
        # Dataset configuration
        dataset_name=dataset_name,
        buffer_factor=5,
        # Federated learning configuration
        client_num=num_partitions,
        total_rounds=total_rounds,
        # Drift configuration
        drift_set=drift_set,
    )
    
    # Initialize and start data service
    data_service = DataService(data_service_config)
    data_service.start()


def run_server(
    num_partitions: int, 
    model, 
    policy: PolicyType, 
    total_rounds: int, 
    save_root: str, 
    enable_cluster: bool = False
) -> None:
    """
    Initialize and start the federated learning server.
    
    The server coordinates the federated training process, managing model aggregation,
    retraining decisions, and communication with clients.
    
    Args:
        num_partitions: Number of client partitions in the federated setup
        model: Neural network model to be trained federally
        policy: Retraining policy type (e.g., NEVER, PERIODIC, CLIENT, CLUSTER)
        total_rounds: Total number of training rounds to execute
        save_root: Root directory path for saving experiment results
        enable_cluster: Whether to enable clustering functionality for the policy
    """
    # Create retraining policy manager
    policy_manager = RetrainPolicyManager(
        policy_type=policy,
        retrain_rounds=my_config["retrain_rounds"]
    )

    # Initialize federated server with configuration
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
    img_size: Tuple[int, int] = None, 
    enable_cluster: bool = False
) -> None:
    """
    Initialize and run a federated learning client.
    
    Each client participates in the federated training by training the model
    on local data and communicating with the central server.
    
    Args:
        model: Neural network model to be trained locally
        client_id: Unique identifier for this client
        save_root: Root directory path for saving client results
        img_size: Image size as (width, height) tuple for data preprocessing
        enable_cluster: Whether to enable clustering functionality
    """
    # Create federated client instance
    client = FederatedClient(
        cid=client_id,
        model=model,
        save_root=Path(save_root),
        img_size=img_size,
        enable_cluster=enable_cluster,
    )
    
    # Start client training process
    print(f"Starting client {client_id}...")
    client.run()

def run_experiment() -> None:
    """
    Execute comprehensive federated learning experiments across multiple configurations and trails.
    
    This function runs a full experimental suite testing different combinations of:
    - Datasets: DG5, PACS, DomainNet with domain shift
    - Models: ResNet8/18 and Hybrid ResNet with Mixture of Experts
    - Policies: Various retraining strategies and clustering approaches
    - Multiple trails for statistical significance
    
    Experiment configurations include:
    - num_partitions: Number of clients in the federated learning setup
    - dataset_name: Name of the dataset to be used
    - num_classes: Number of classes in the dataset
    - model: Model architecture factory function
    - img_size: Size of input images (None for 32x32, (224,224) for larger images)
    - total_rounds: Total number of training rounds for the experiment
    - policies: List of retraining policies to be applied
    - threshold: Threshold for retraining policy decisions
    - cluster_threshold: Threshold for clustering-based policies
    """
    # Define available retraining policies
    policies = [
        PolicyType.NEVER,           # Never retrain global model
        PolicyType.PERIODIC,        # Retrain periodically
        PolicyType.GLOBAL_AVG,      # Retrain based on global average performance
        PolicyType.SELECTIVE_AVG,   # Retrain based on selective client average
        PolicyType.CLIENT,          # Client-initiated retraining
        PolicyType.CLIENT_DROP,     # Client dropout-based retraining
    ]

    # Experimental configurations: (num_partitions, dataset_name, num_classes, model_func, 
    #                               img_size, total_rounds, policies, threshold, cluster_threshold)
    experiment_config = [
        # DG5 dataset experiments
        (10, "dg5_parquet", 10, get_resnet8, None, 1000, policies, 0.7, 0),
        (10, "dg5_parquet", 10, get_hybrid_resnet8, None, 1000, [PolicyType.CLUSTER], 0.7, 0.3),
        
        # PACS dataset experiments  
        (5, "pacs_parquet", 7, get_resnet18, (224, 224), 400, policies, 0.6, 0),
        (5, "pacs_parquet", 7, get_hybrid_resnet18, (224, 224), 400, [PolicyType.CLUSTER], 0.6, 0.35),
        
        # DomainNet with drift experiments
        (6, "drift_domain_net_parquet", 7, get_resnet18, (224, 224), 500, policies, 0.7, 0),
        (6, "drift_domain_net_parquet", 7, get_hybrid_resnet18, (224, 224), 500, [PolicyType.CLUSTER], 0.7, 0.35),
        
        # Quick test configurations
        (3, "dg5_parquet", 10, get_resnet8, None, 50, [PolicyType.PERIODIC], 0.7, 0),
        (3, "dg5_parquet", 10, get_hybrid_resnet8, None, 50, [PolicyType.CLUSTER], 0.7, 0.3),
    ]
    
    # Execute experiments across multiple trails for statistical significance
    for trail in [1, 2, 3, 4, 5]:
        for experiment_idx in [0, 1, 2, 3, 4, 5]:
            print("*" * 50)
            print(f"Running experiment {experiment_idx} with trail {trail}")
            print("*" * 50)
            
            # Unpack experiment configuration
            (num_partitions, dataset_name, num_classes, model_func, img_size,
             total_rounds, policies, threshold, cluster_threshold) = experiment_config[experiment_idx]
            
            # Setup experiment directory structure
            save_root = Path(my_config["save_root"]) / dataset_name / f"{trail}"
            
            # Configure random seeds for reproducible but varied experiments
            my_config["seed"] = my_config["seed"] * trail * trail * trail
            # Special seed adjustment for specific trail/experiment combinations
            if (trail == 5 or trail == 4) and (experiment_idx == 4 or experiment_idx == 5):
                my_config["seed"] = my_config["seed"] * trail
            
            # Set experiment-specific thresholds
            my_config["threshold"] = threshold
            my_config["cluster_threshold"] = cluster_threshold
            
            # Execute experiment with each specified policy
            for policy in policies:
                print(f"Running experiment {experiment_idx}, trail {trail}, "
                      f"policy {policy.value}, threshold {threshold}")
                
                # Determine if clustering should be enabled for this policy
                enable_cluster = (policy == PolicyType.CLUSTER)
                
                # 1. Start data service in background thread
                data_thread = threading.Thread(
                    target=run_dataservice,
                    args=(dataset_name, total_rounds, num_partitions, trail),
                    daemon=True
                )
                data_thread.start()
                print(f"Preparing data service for {dataset_name}...")
                time.sleep(30)  # Allow data service to initialize
                
                # 2. Start federated server in background thread
                server_thread = threading.Thread(
                    target=run_server, 
                    args=(num_partitions, model_func(num_classes=num_classes), 
                          policy, total_rounds, save_root, enable_cluster), 
                    daemon=True
                )
                server_thread.start()
                time.sleep(5)  # Allow server to initialize
                
                # 3. Start all federated clients
                client_threads = []
                for cid in range(num_partitions):
                    thread = threading.Thread(
                        target=run_client,
                        args=(model_func(num_classes=num_classes), cid, 
                              save_root / policy.value, img_size, enable_cluster),
                        daemon=True
                    )
                    client_threads.append(thread)
                    thread.start()
                    time.sleep(0.1)  # Stagger client startup to avoid resource conflicts
                
                # Wait for experiment completion
                try:
                    server_thread.join()  # Wait for server to complete all rounds
                    time.sleep(60)  # Additional buffer time for cleanup
                except KeyboardInterrupt:
                    print("\nExperiment stopped by user")
                    return

if __name__ == "__main__":
    """
    Main entry point for federated learning experiments.
    
    This script executes a comprehensive experimental suite testing various
    federated learning configurations with data drift scenarios.
    
    To run specific experiments, modify the experiment_idx range in run_experiment()
    or adjust the trail numbers as needed.
    """
    run_experiment()
