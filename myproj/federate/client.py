from collections import deque
from dataclasses import dataclass, field

from pathlib import Path

from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
import numpy as np
import xmlrpc.client
import gc

from myproj.common import my_config, setup_logger, append_csv
from myproj.training import Trainer, Metrics, TrainingConfig
from myproj.training.utils import freeze_layer, unfreeze_layers, count_parameters
from myproj.training.memory import clear_gpu_memory
from myproj.data import ListDataset, get_train_transform, get_pred_transform
from .proxy import DataServiceProxy, ServerProxy

from typing import Any, Callable, Optional, Tuple, List, Dict, Deque

logger = setup_logger("federated_client", level=my_config["log_level"])



@dataclass
class ClientBuffer:
    """client buffer for storing recent data and predictions"""
    size: int
    temporal_sensitivity: int
    x: deque = field(init=False)
    y: deque = field(init=False)
    pred: deque = field(init=False)

    img_size: Tuple[int, int] = None
    
    def __post_init__(self):
        self.x = deque(maxlen=self.size)
        self.y = deque(maxlen=self.size)
        self.pred = deque(maxlen=self.size)
        self.moe_gates: Deque[np.ndarray] = deque(maxlen=self.size)
        self.moe_weights: Deque[np.ndarray] = deque(maxlen=self.size)
        
        
        self.pred_transform: Optional[Callable] = get_pred_transform(img_size=self.img_size)
        self.train_transform: Optional[Callable] = get_train_transform(img_size=self.img_size)

    def add(
        self, 
        x: Image.Image, 
        y: int, 
        pred: int, 
        moe_gates: Optional[np.ndarray] = None, 
        moe_weights: Optional[np.ndarray] = None
    ):
        """add data to the buffer"""
        self.x.append(x)
        self.y.append(y)
        self.pred.append(pred)
        self.moe_gates.append(moe_gates)
        self.moe_weights.append(moe_weights)
    
    def is_full(self) -> bool:
        """check if the buffer is full"""
        return len(self.x) >= self.size
    
    def get_recent_preds(self, n: int=0) -> List[int]:
        """
        get the recent n ys and predictions

        return:
            out(List[int], List[int]):
            - List of recent ys
            - List of recent predictions
        """
        if n == 0: n = self.temporal_sensitivity

        n = min(n, len(self.pred))
        return list(self.y)[-n:], list(self.pred)[-n:]
    
    def get_recent_data(self, n: int=0) -> Tuple[List[torch.Tensor], List[int]]:
        """get the recent n data points"""
        if n == 0:
            n = self.temporal_sensitivity

        n = min(n, len(self.x))
        return list(self.x)[-n:], list(self.y)[-n:]
    
    def to_dataloader(self, batch_size: int, split_ratio: float = 0.8) -> Tuple[DataLoader, DataLoader]:
        """Convert the buffer to DataLoaders for training and validation."""
        if not self.x:
            raise ValueError("Buffer is empty")
        # convert to tensors
        # X = torch.stack(list(self.x))
        # y = torch.tensor(list(self.y), dtype=torch.long)
        
        # split the dataset
        dataset = [(x, y) for x, y in zip(self.x, self.y)]
        train_size = int(len(dataset) * split_ratio)
        val_size = len(dataset) - train_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )
        train_dataset = ListDataset(train_dataset, transform=self.train_transform)
        val_dataset = ListDataset(val_dataset, transform=self.pred_transform)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader

class FederatedClient:
    """client"""
    
    def __init__(
        self,
        cid: int,
        model: nn.Module,
        save_root: Path = "./tmp",
        img_size: Optional[Tuple[int, int]] = None,
        enable_cluster = False
    ):
        self.model = model
        # config
        self.cid = cid
        self.trainer = Trainer(model)
        self.buffer = ClientBuffer(
            my_config["buffer_size"], my_config["temporal_sensitivity"], img_size)
        self.threshold = my_config["threshold"]

        self.dataservice_proxy = DataServiceProxy()
        self.server_proxy = ServerProxy()

        self.enable_cluster = enable_cluster
        
        # state
        self.cycle = 0
        self.cluster_label = -1
        self._running = False

        # saves
        self.save_root:Path = Path(save_root)
        
        logger.info(f"Client {self.cid} initialized")
    
    def initialize(self):
        """initialize the client"""
        try:
            # get global model from server
            self._update_model()
            logger.info(f"Client {self.cid} loaded global model")

            # fill buffer
            while self.buffer.is_full() is False:
                self._recive(self.cycle)

            # initialize record
            record_acc, record_train = self.record(initial=True)
            logger.debug(f"Client {self.cid} initial accuracy: {record_acc["accuracy"]}")
            
        except Exception as e:
            logger.error(f"Client {self.cid} initialization failed: {e}")
            raise
    
    def run(self):
        """run the lifecycle of the client"""
        self.initialize()
        self._running = True
        
        while self._running:
            try:
                self._client_round()
            except KeyboardInterrupt:
                logger.info(f"Client {self.cid} stopped by user")
                break
            except (ConnectionRefusedError,
                    xmlrpc.client.ProtocolError,
                    xmlrpc.client.Fault,
                    OSError) as e:
                logger.info(f"Client {self.cid}: server finished ({e!r}), exiting.")
                break
            # except Exception as e:
            #     logger.error(f"Client {self.cid} error: {e}")
            #     break
    
    
    
    def stop(self):
        """stop the client"""
        self._running = False
    
    def _client_round(self):
        """perform one round of client operations"""        
        if self.cycle != 0: 
            self.record_metrics()  # record metrics at the end of each cycle
            self.server_proxy.record(
                tuple([self.cid, self.buffer.y, self.buffer.pred])
            )
        
        # 1. get token from server, get data from data service
        self.cycle, = cycle, = self.server_proxy.get_token(tuple([self.cid,]))
        self._recive(cycle)  # receive data and predict
        
        # 2. check if need to retrain
        metrics = self._evaluate_recent_performance()
        need_retrain = self._should_request_retrain(metrics)
        
        # 3. acknowledge prediction to server
        result: Tuple[TrainingConfig] = self.server_proxy.acknowledge_prediction(
            tuple([self.cid, metrics, need_retrain]),
        )
        
        if result is None:
            logger.debug(f"Client {self.cid}: No retrain requested")
            return
        
        # 5. [Optional] if retrain is requested, handle it
        else:
            logger.debug(f"Client {self.cid}: Starting retrain process")
            # retrain_round: int
            initial_config: TrainingConfig = result[0]
            self._retrain_process(initial_config)
    
    def _recive(self, cycle: int):
        """receive data and predict from data service"""
        data = self.dataservice_proxy.get_data(tuple([self.cid, cycle]))
        if data is None:
            logger.warning(f"Client {self.cid}: No data available")
            raise ValueError("No data available from data service")
        
        x, y = data
        pred = self.trainer.predict_one(self.buffer.pred_transform(x))
        self.buffer.add(x, y, *pred)

        logger.debug(f"Client {self.cid} cycle {cycle} buffer data: y={y}, pred={pred[0]}")
        logger.debug(f"fingerprint: {pred[1]}, weights: {pred[2]}")

    def _evaluate_recent_performance(self) -> Metrics:
        """evaluate the recent performance of the model"""
        metrics: Metrics = Metrics()
        
        if len(self.buffer.x) == 0:
            return metrics
        
        ys, preds = self.buffer.get_recent_preds()
        corrects = sum(
            1 for y, pred in 
            zip(ys, preds) if y == pred
        )

        metrics.num_samples = len(ys)
        metrics.accuracy = corrects / len(ys) if len(ys) > 0 else 0
        metrics.f1 = f1_score(ys, preds, average="weighted", zero_division=0)

        if self.enable_cluster:
            metrics.cluster_label = self.cluster_label
            metrics.moe_gate = np.stack(list(self.buffer.moe_gates)[-15:]).mean(axis=0)
            metrics.moe_weight = np.stack(list(self.buffer.moe_weights)[-15:]).mean(axis=0)
            logger.debug(f"Client {self.cid} cycle {self.cycle}: evaluated metrics:"
                         f"  - moe_gate: {metrics.moe_gate}"
                         f"  - moe_weight: {metrics.moe_weight}")
        return metrics
        #  ----- old code for evaluating recent performance -----
        # # get recent data from buffer
        # recent_x, recent_y = self.buffer.get_recent_data()
        
        # if not recent_x:
        #     return Metrics()
        
        # # create DataLoader for the recent data
        # X = torch.stack(recent_x)
        # y = torch.tensor(recent_y, dtype=torch.long)
        # dataset = TensorDataset(X, y)
        # loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
        
        # # evaluate
        # return self.trainer.evaluate(loader)
    
    def _should_request_retrain(self, metrics: Metrics) -> bool:
        """check if the client should request retrain"""
        return (
            self.buffer.is_full() and
            metrics.accuracy < self.threshold
        )
    
    def _retrain_process(self, initial_config: Tuple):
        """perform the retraining process"""
        retrain_round = 0
        next_config: Optional[TrainingConfig] = initial_config
        
        if initial_config.training_type == "cluster":
            freeze_layer(self.trainer.model, "common")
            logger.debug(f"Client {self.cid}: Freezing common layers for cluster training")
        elif initial_config.training_type == "common":
            freeze_layer(self.trainer.model, "cluster")
            logger.debug(f"Client {self.cid}: Freezing cluster layers for common training")
        
        while True:
            retrain_round += 1
            train_config: TrainingConfig = next_config

            logger.debug(
                f"Client {self.cid}: Starting retrain round {retrain_round}"
            )
            
            self._update_model()
            # prepare dataloaders
            try:
                train_loader, val_loader = self.buffer.to_dataloader(
                    train_config.batch_size
                )
            except ValueError as e:
                logger.error(f"Client {self.cid}: Failed to create dataloaders: {e}")
                break
            
            # train the model
            self.trainer.set_config(train_config)
            metrics = self.trainer.fit(
                train_loader, 
                val_loader, 
                epochs=train_config.epochs,
                cid=self.cid,
            )
            
            # get the updated weights
            weights = self.trainer.get_weights()
            
            if self.enable_cluster:
                metrics.cluster_label = self.cluster_label
                metrics.moe_gate = np.stack(list(self.buffer.moe_gates)[-15:]).mean(axis=0)
                metrics.moe_weight = np.stack(list(self.buffer.moe_weights)[-15:]).mean(axis=0)
                # print(self.cid, ": ",metrics.moe_gate)
            
            # acknowledge retrain to server
            result: Optional[Tuple[TrainingConfig,]] = self.server_proxy.acknowledge_retrain(
                tuple([self.cid, weights, metrics])
            )
            
            if result is None:
                logger.debug(f"Client {self.cid}: Retrain completed")
                break
            
            next_config = result[0]
        
        # update the global model with the final weights
        if initial_config.training_type == "cluster":
            self.trainer.trainable_params = \
                self.trainer.trainable_params - round(count_parameters(self.trainer.model.cluster)["trainable"] / 2)
        self.record_train()
        unfreeze_layers(self.trainer.model)
        self._update_model(train_gate=True)

    def _update_model(self, train_gate: bool = False):
        # update from global model
        tuple_in = (self.cid,)
        res = self.server_proxy.get_global_model(tuple_in)
        # del res
        gc.collect()
        # nomal model
        if len(res) == 1:
            model_weights = res[0]
            self.trainer.set_weights(model_weights)
            logger.debug(f"Client {self.cid}: Updated global model weights from server")
        # cluster model
        else:
            common_weights = res[0]
            cluste_weights = res[1] if len(res) > 1 else None
            if len(res) > 2:
                # Update cluster_label
                self.cluster_label = res[2]
                logger.debug(f"Client {self.cid}: Updated cluster_label to {self.cluster_label}")
            if len(res) > 3:
                # Update common_stem model weights
                common_stem_weights = res[3]
                self.trainer.set_weights(common_stem_weights, self.trainer.model.common_stem)
                logger.debug(f"Client {self.cid}: Updated common stem model weights from server")
            
            # Check if common model weights need to be updated
            current_common_weights = self.trainer.get_weights(self.trainer.model.common)
            logger.debug(f"Client {self.cid}: Current common weights change?: "
                         f"{not self.trainer.weights_equal(current_common_weights, common_weights)}")
            if not self.trainer.weights_equal(current_common_weights, common_weights):
                self.trainer.set_weights(common_weights, self.trainer.model.common)
                logger.debug(f"Client {self.cid}: Updated common model weights from server")
                
                # Update self.buffer.moe_gates - need to re-predict all buffer data
                # Convert PIL images to tensor list
                tensor_inputs = [self.buffer.pred_transform(img) for img in self.buffer.x]
                _, fingerprints, _ = self.trainer.predict(tensor_inputs)
                
                # Update buffer MoE information
                self.buffer.moe_gates.clear()
                self.buffer.moe_gates.extend(fingerprints)
                
                logger.debug(f"Client {self.cid}: Updated {len(fingerprints)} MoE gates in buffer")
            
            # cluster may be None, if fisrt create
            if cluste_weights is not None:
                self.trainer.set_weights(cluste_weights, self.trainer.model.cluster)
            logger.debug(f"Client {self.cid}: Updated cluster model weights from server")
            
            if train_gate:
                logger.debug(f"Client {self.cid}: Training local gates")
                
                freeze_layer(self.trainer.model, "common")
                freeze_layer(self.trainer.model, "cluster")
                train_loader, val_loader = self.buffer.to_dataloader(
                        my_config["batch_size"]
                    )
                self.trainer.fit(train_loader, val_loader, epochs=10, cid=self.cid)
                self.record_train()
                unfreeze_layers(self.trainer.model)
        pass
    
    def record(self, initial = False):
        """
        Calculate metrics record for the predictions.
        --------------
        Args:
            initial: bool = whether to reset the trainer's state
        --------------
        Records:
            
            Common
                - cid: int = client ID
                - cycle: int = the current cycle of the client
            Quanlity
                - accuracy: float = the accuracy of the predictions
                - f1: float = the F1 score of the predictions
            Cost
                - epochs: int = the number of epochs trained
                - parameters: int = the number of trainable parameters
        --------------
        """
        name = f"{self.cid}"

        path = self.save_root / "metrics"
        corrects = sum(
            1 for y, pred in 
            zip(self.buffer.y, self.buffer.pred) if y == pred
        )        
        record_acc = {
            "cid": self.cid,
            "cycle": self.cycle,
            "accuracy": corrects / len(self.buffer.y) if len(self.buffer.y) > 0 else 0,
            "f1": f1_score(list(self.buffer.y), list(self.buffer.pred),
                           average="weighted", zero_division=0),
        }
        append_csv(record_acc, path, name, initial=initial)

        path = self.save_root / "train"
        record_train = {
            "cid": self.cid,
            "cycle": self.cycle,
            "epochs": self.trainer.total_epochs,
            "parameters": self.trainer.trainable_params,
        }
        self.trainer.total_epochs = 0
        self.trainer.trainable_params = 0
        append_csv(record_train, path, name, initial=initial)

        return record_acc, record_train
    
    def record_metrics(self, initial = False):
        name = f"{self.cid}"

        path = self.save_root / "metrics"
        corrects = sum(
            1 for y, pred in 
            zip(self.buffer.y, self.buffer.pred) if y == pred
        )        
        record_acc = {
            "cid": self.cid,
            "cycle": self.cycle,
            "accuracy": corrects / len(self.buffer.y) if len(self.buffer.y) > 0 else 0,
            "f1": f1_score(list(self.buffer.y), list(self.buffer.pred),
                           average="weighted", zero_division=0),
        }
        append_csv(record_acc, path, name, initial=initial)

        return record_acc
    
    def record_train(self, initial = False):
        name = f"{self.cid}"
        path = self.save_root / "train"
        record_train = {
            "cid": self.cid,
            "cycle": self.cycle,
            "epochs": self.trainer.total_epochs,
            "parameters": self.trainer.trainable_params,
        }
        self.trainer.total_epochs = 0
        self.trainer.trainable_params = 0
        append_csv(record_train, path, name, initial=initial)

        return record_train
