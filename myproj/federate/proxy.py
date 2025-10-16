import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from PIL import Image

from myproj.common import my_config
from myproj.training import Metrics, TrainingConfig
from .utils import RPCClient

from typing import Any, Callable, Optional, Tuple, List, Dict


class DataServiceProxy():
    """
    Data service proxy for federated learning clients.
    """
    def __init__(self):
        """Initialize the data service proxy."""
        # Initialize the RPC client with the data service configuration
        self.dataservice_rpc = RPCClient(
            host=my_config["data_server_ip"],
            port=my_config["data_server_port"]
        )

    def get_domains(self) -> Tuple[str]:
        """Get all domains"""
        @self.dataservice_rpc.call
        def get_domains() -> Tuple[str]:
            """Get all domains"""
            # return tuple(self.domains)
            pass
        # return tuple(self.domains)
        return get_domains()
    
    def get_data(
        self,
        tuple_in: Tuple[int, int],
    ) -> Optional[Tuple[Image.Image, int]]:
        """
        Get one data for a client in specified round.
        
        Args:
            tuple_in((cid, rnd)):
            - cid(int) : Client ID
            - rnd(int) : Current round number
        
        Returns:
            out(Optional[Tuple[torch.Tensor, int]]):
            - A tuple containing the data (torch.Tensor, int) if available.
            - None if no data is available.
        """
        @self.dataservice_rpc.call
        def get_data(tuple_in):
            pass
        return get_data(tuple_in)

   
    def stop(self) -> None:
        """
        Stop the data service.
        
        This method is used to gracefully stop the data service.
        """
        @self.dataservice_rpc.call
        def stop() -> None:
            pass
        return stop()

class ServerProxy():
    """Server proxy for federated learning clients."""
    def __init__(self):
        self.server_rpc = RPCClient(
            host=my_config["server_ip"],
            port=my_config["server_port"]
        )

    def get_global_model(self, tuple_in = None) -> Tuple[Dict[str, torch.Tensor]]:
        """
        Get the global model state from the server.

        Returns:
            out((model.state_dict(), Optional[model.state_dict()])): The state dictionary of the global model.
        """
        @self.server_rpc.call
        def get_global_model(tuple_in):
            pass
        return get_global_model(tuple_in)


    def get_token(self, tuple_in: Tuple[int,]) -> Tuple[int,]:
        """
        Get a token for the client.

        Args:
            tuple_in((client_id,)): Client ID

        Returns:
            out(Tuple[cycle,]): A tuple containing the token and the current cycle number.
        """
        @self.server_rpc.call
        def get_token(tuple_in):
            pass
        return get_token(tuple_in)

    def acknowledge_prediction(
        self,
        Tuple_in: Tuple[ Metrics, bool]
    ) -> Optional[Tuple[TrainingConfig, ]]:
        """
        Acknowledge the prediction made by the client.

        Args:
            Tuple_in(Tuple[int, Metrics, bool]):
            - client_id(int): Client ID
            - metrics(Metrics): Evaluation metrics from the client
            - need_retrain(bool): Whether the client needs retraining
        Returns:
            out(Optional[Tuple[TrainingConfig, ]]):
            A tuple containing the next retrain configuration or None.
        """
        @self.server_rpc.call
        def acknowledge_prediction(Tuple_in):
            pass
        return acknowledge_prediction(Tuple_in)


    
    def acknowledge_retrain(
        self,
        Tuple_in: Tuple[int, List[np.ndarray], Metrics]
    ) -> Optional[Tuple[TrainingConfig, ]]:
        """
        Acknowledge the retrain request from the client.

        Args:
            Tuple_in(Tuple[int, List[np.ndarray], Metrics]):
            - client_id(int): Client ID
            - weights(List[np.ndarray]): Model weights from the client
            - metrics(Metrics): Evaluation metrics from the client

        Returns:
            out(Optional[Tuple[TrainingConfig,]]):
            A tuple containing the next retrain configuration or None.
        """
        @self.server_rpc.call
        def acknowledge_retrain(Tuple_in):
            pass
        return acknowledge_retrain(Tuple_in)

    def record(
        self,
        tuple_in: Tuple[int, List, List],
    ) -> None:
        """
        Record metrics to the server.
        """
        @self.server_rpc.call
        def record(tuple_in):
            pass
        return record(tuple_in)