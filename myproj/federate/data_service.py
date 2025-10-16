# myproj/federate/data_service.py
"""Data service implementation for federated learning experiments.

This module provides a data distribution service that simulates
data drift and distributes data to federated learning clients.
"""

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xmlrpc.server import SimpleXMLRPCServer
from socketserver import ThreadingMixIn

import numpy as np
import torch
from PIL import Image

from myproj.common import my_config, setup_logger
from myproj.data import (
    ParquetReader, LabelEncoder, create_stream_domain_dataset, StreamDomainDataset
)
from .data_drift import DriftController, DriftSet
from .utils.rpc import rpc_method

logger = setup_logger(__name__, level=my_config["log_level"])


@dataclass
class DataServiceConfig:
    """Configuration for the data service.
    
    Attributes:
        port: Port number for the data service.
        host: Host address for the data service.
        dataset_name: Name of the dataset to serve.
        buffer_factor: Buffer size factor for data streaming.
        client_num: Number of federated clients.
        total_rounds: Total number of federated learning rounds.
        drift_set: Configuration for data drift simulation.
    """
    
    # Service configuration
    port: str = field(default_factory=lambda: my_config["data_server_port"])
    host: str = "0.0.0.0"

    # Dataset configuration
    dataset_name: str = None
    buffer_factor: int = 4

    # Federate configuration
    client_num: int = 10
    total_rounds: int = 100
    drift_set: DriftSet = None

    # Derived properties
    parquet_reader: ParquetReader = None

    # Optional parameters for data skipping
    skip_num: int = 0
    skip_domains: Optional[List[str]] = None

    def __post_init__(self):
        if self.dataset_name is None:
            raise ValueError("dataset_name must be provided in DataServiceConfig")
        if self.drift_set is None:
            self.drift_set = DriftSet(
                sudden={},
                gradual={},
            )

        if self.parquet_reader is None:
            self.parquet_reader = ParquetReader(
               Path(my_config["datasets_root"]) / self.dataset_name,
            )


class DataService:
    def __init__(self, config: DataServiceConfig):
        # create dataset
        logger.info(f"Loading dataset: {config.dataset_name}")

        # configuration
        self.config = config
        self.domains = config.parquet_reader.get_domains()

        # state
        self._running = False

        self.domain_datasets: Dict[str, StreamDomainDataset] = {
            domain: create_stream_domain_dataset(
                domain,
                config.buffer_factor, 
                # data_path= Path(config.parquet_reader.data_path),
                parquet_reader=config.parquet_reader
            ) 
            for domain in self.domains
        }

        self.drift_controller: DriftController = DriftController(
            num_clients=config.client_num,
            num_domains= len(self.domains),
            total_rounds= config.total_rounds,
            drift_set= config.drift_set,
        )
        print(self.drift_controller.drift_events)
        """Drift controller to handle data drift detection and response"""
        
        # lock for thread-safe data access
        self._data_lock = threading.Lock()

        # rpc server
        self.rpc_server = SimpleXMLRPCServer(
            (config.host, config.port),
            logRequests=False,
            allow_none=True
        )
        
        self._register_methods()
        
        logger.info(
            f"Data server initialized with {len(self.domains)} domains: "
            f"{self.domains}"
        )
    
    def _register_methods(self):
        """Register RPC methods"""
        self.rpc_server.register_function(self.stop, "stop")
        self.rpc_server.register_function(self.get_domains)
        self.rpc_server.register_function(self.get_data)

    
    def start(self):
        """Start the server"""
        logger.info(
            f"Data server starting {self.config.total_rounds} rounds"
            f"on {self.config.host}:{self.config.port}"
        )
        self._running = True

        logger.info("jump pretrain data")
        for _ in range(my_config["pretrain_sample_size"]):
            self.domain_datasets[self.domains[0]].get_one()

        try:
            self.rpc_server.serve_forever()
        except KeyboardInterrupt:
            logger.info("Data server stopped by user")

    
    @rpc_method
    def stop(self):
        """Stop the data server."""
        self._running = False

        def _shutdown():
            self.rpc_server.shutdown()
            self.rpc_server.server_close()
            logger.info("Data server stopped")

        threading.Thread(target=_shutdown, daemon=True).start()
        
    
    # RPC methods
    
    @rpc_method
    def get_domains(self) -> Tuple[str]:
        """Get all domains"""
        return tuple(self.domains)
    
    @rpc_method
    def get_data(
        self,
        tuple_in: Tuple[int, int],
    ) -> Optional[Tuple[Image.Image, int]]:
        """
        Get one data for a client in specified round.
        
        Args:
            tuple_in(Tuple[int, int]):
            - cid(int) : Client ID
            - rnd(int) : Current round number
        
        Returns:
            out(Optional[Tuple[Image.Image, int]]):
            - A tuple containing the data (Image.Image, int) if available.
            - None if no data is available.
        """
        with self._data_lock:
            cid, rnd = tuple_in

            # 1. update rnd number if needed
            self.drift_controller.update_round(rnd)

            # 2. sample domain based on curret drift state
            domain_idx = self.drift_controller.sample(cid)
            domain = self.domains[domain_idx]

            # 3. get data from the domain dataset
            data = None
            try:
                data = self.domain_datasets[domain].get_one()
            except StopIteration:
                data = None
                
        return data
    

