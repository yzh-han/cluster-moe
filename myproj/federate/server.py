# myproj/core/server.py
"""Federated Learning Server Implementation"""
import threading
from dataclasses import dataclass, field
from typing import Dict, Set, Optional, Tuple, List, Any
from xmlrpc.server import SimpleXMLRPCServer
from socketserver import ThreadingMixIn
from pathlib import Path
import time
import gc

from sklearn.cluster import DBSCAN
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import numpy as np

from myproj.common import my_config, setup_logger, append_csv
from myproj.training import Trainer, Metrics, TrainingConfig
from myproj.training.memory import clear_gpu_memory
from .utils.rpc import rpc_method
from .proxy import DataServiceProxy
from .retrain_policy import RetrainPolicyManager, RetrainDecision

logger = setup_logger(__name__, level=my_config["log_level"])


@dataclass
class ClusterState:
    """State of cluster models on server"""
    initial_model: Optional[nn.Module] = None
    """initial model for cluster"""
    client_labels: List[int] = field(default_factory=list)
    """list of cluster ids"""
    client_labels_2bits: List[int] = field(default_factory=list)
    """list of cluster ids"""
    centers: List[np.ndarray] = field(default_factory=list)
    """list of center list"""
    weights: List[Dict[str, np.ndarray]] = field(default_factory=list)
    """list of state_dict for each cluster"""
    threshold: float = None
    """distance threshold for cluster matching"""
    clusters_last_retrain_cycle: List[int] = field(default_factory=list)
    """cool down """

    def __post_init__(self):
        """Initialize cluster state with initial model if provided"""
        if self.initial_model is None:
            raise ValueError("Initial model must be provided for ClusterState")
        if self.threshold is None:
            self.threshold = my_config["cluster_threshold"]
            logger.info(f"Cluster threshold: {self.threshold}")
            

    def add(self, center: List[np.ndarray], cycle: int = 0):
        """Add a new cluster state with weights"""
        self.centers.append(center)
        self.weights.append(None)
        self.clusters_last_retrain_cycle.append(cycle - round(my_config["cooldown"] * 0.5))

    def update(self, moe_gates_list: np.ndarray, cycle: int = 0, after_retrain = False) -> List[int]:
        """
        Update the clusters with new data.
        
        Args:
            X (np.ndarray): New data points to update clusters.
        
        Returns:
            labels(List[int]): Updated cluster labels for each data point in X.
        """
        # for l in moe_gates_list:
        #     logger.info(f"moe_gate: {l}, shape: {l.shape}")
        
        gates_np = moe_gates_list
        
        dbscan = DBSCAN(eps=self.threshold, min_samples=1).fit(gates_np)
        new_labels = dbscan.labels_
        # logger.info(f"DBSCAN direct labels: {new_labels}")
        
        
        
        def get_cluster_centers(moe_gates_list: np.ndarray, labels) -> Tuple[np.ndarray, List[int]]:
            centers = []
            valid_labels = []
            for l in set(labels):
                if l == -1: continue  # Skip noise points
                idx = np.where(labels == l)[0]
                center = moe_gates_list[idx].mean(axis=0)
                centers.append(center)
                valid_labels.append(l)
            centers = np.stack(centers, axis=0)
            return centers, valid_labels
        new_centers, _ = get_cluster_centers(gates_np, new_labels)

        labels: List[int] = []
        # If just finished training, don't change labels, only update centers
        if after_retrain:
            labels = self.client_labels
            label_set = set(self.client_labels)
            gates = []
            for label in label_set:
                gates = [gates_np[i] for i in range(len(gates_np)) if self.client_labels[i] == label]
                if not gates: continue
                gates = np.stack(gates, axis=0)
                self.centers[label] = 0 * self.centers[label] + 1 * gates.mean(axis=0)
                
            self.client_labels_2bits = [-1 for _ in range(len(self.client_labels))]
                
            logger.debug(f"After retrain, updated {label_set} clusters with new centers")
        # If no existing clusters, directly add new clusters
        elif not self.centers:
            logger.debug(f"{not self.centers} existing clusters, adding new centers")
            # if no existing clusters, just add new centers
            logger.debug(f"Adding {len(new_centers)} new clusters")
            for center in new_centers:
                self.add(center, cycle)
            
            # return new_labels
            labels = new_labels
        # If there are existing clusters, perform matching
        else:
            logger.info(f"Performing cluster matching")
            dist = np.linalg.norm(np.array(self.centers)[:, None] - new_centers[None, :], axis=-1)

            new2old, used_old, used_new = {}, set(), set()
            flat_idx = np.argsort(dist, axis=None)  # Sort all distances from small to large
            n_old, n_new = dist.shape

            for idx in flat_idx:
                i64, j64 = np.unravel_index(idx, dist.shape)
                i, j = int(i64), int(j64)
                if i in used_old or j in used_new:
                    continue
                if dist[i, j] > self.threshold:
                    continue
                new2old[j] = i  # New cluster j corresponds to old cluster i
                used_old.add(i)
                used_new.add(j)
                # update the center of old cluster i with new cluster j
                self.centers[i] = 0 * self.centers[i] + 1 * new_centers[j]

            # remaining old clusters that are not used
            disappeared = set(range(n_old)) - used_old
            # remaining new clusters that are not used
            newborn = set(range(n_new)) - used_new

            for label in newborn:
                new2old[label] = len(self.centers)  # New cluster corresponds to new index
                self.add(new_centers[label], cycle)

            labels = [new2old[label] for label in new_labels]
            for i in range(len(labels)):
                if labels[i] == self.client_labels_2bits[i]:
                    # If new label is same as old label, keep unchanged
                    continue
                else:
                    # If new label is different from old label, update label
                    old = self.client_labels[i]
                    self.client_labels_2bits[i] = labels[i]
                    labels[i] = old
                    
            # return labels
        self.client_labels = labels
        if not self.client_labels_2bits: 
            self.client_labels_2bits = [label for label in self.client_labels] 
        logger.info(f"TOTAL CLUSTERS: {len(self.centers)}, client labels: {self.client_labels}, 2b{self.client_labels_2bits}")


    def get_client_cluster(self, client_id: int) -> Tuple[int, Optional[List[np.ndarray]]]:
        """ Get the cluster label and weights for a given client index"""
        cluster_id = self.client_labels[client_id]
        cluster_weights = self.weights[cluster_id]
        return cluster_id, cluster_weights
    
    def get_cluster_clients(self, cluster_id: int) -> List[int]:
        """Get all clients in a given cluster"""
        return [cid for cid, label in enumerate(self.client_labels) if label == cluster_id]
    

    # def cal_cluster(self, moe_gates: np.ndarray) -> int:
    #     """Get the cluster index for a given data point"""
    #     if not self.centers:
    #         return -1
    #     # Calculate distances to all centers
    #     dists = np.linalg.norm(np.array(self.centers) - X, axis=1)
    #     min_dist_idx = np.argmin(dists)
    #     min_dist = dists[min_dist_idx]

    #     if min_dist < self.threshold: cluster_id = min_dist_idx
    #     else: cluster_id = -1  # if no close cluster found
    #     return int(cluster_id)
            

@dataclass
class ServerState:
    """Server state for federated learning coordination."""
    # server cycle state
    cycle: int = 0
    last_retrain_cycle: int = 0

    # retraining state in training cycle
    retrain_round: int = 0
    retrain_decision: Optional[RetrainDecision] = None
    retrain_config: Optional[TrainingConfig] = None
    
    # client tracking in each cycle
    token_acks: Set[int] = field(default_factory=set)
    
    # client-specific retrain tracking
    client_last_retrain_cycle: List[int] = field(default_factory=list)

    client_metrics: Dict[int, Metrics] = field(default_factory=dict)
    client_requests: Set[int] = field(default_factory=set)
    prediction_acks: Set[int] = field(default_factory=set)

    retrain_acks: Dict[int, Tuple[List[np.ndarray], Metrics]] = field(default_factory=dict)
    
    # record ack
    record_acks: Dict[int, Any] = field(default_factory=dict)

    def reset_cycle(self):
        """Reset cycle state for next round."""
        self.token_acks.clear()
        self.client_metrics.clear()
        self.client_requests.clear()
        self.prediction_acks.clear()

        self.retrain_round = 0
        self.retrain_config = None
        self.retrain_decision = None

        self.record_acks.clear()
    
    def reset_retrain(self):
        """Reset retraining state."""
        self.retrain_acks.clear()
    
    def reset_retrain_decision(self):
        """Reset retraining decision."""
        self.retrain_decision = None
        self.retrain_round = 0
        self.retrain_config = None


class ThreadedXMLRPCServer(ThreadingMixIn, SimpleXMLRPCServer):
    """Multi-threaded XML-RPC server for federated learning coordination."""
    daemon_threads = True
    allow_reuse_address = True


class FederatedServer:
    """Federated learning server for coordinating distributed training."""
    
    def __init__(
        self,
        num_partitions: int,
        model: nn.Module,
        # model: HybridResNet,
        policy_manager: Optional[RetrainPolicyManager] = None,
        total_rounds: int = 0,
        save_root: Path = "./tmp",
        enable_cluster: bool = False
    ):
        # model and trainer
        self.trainer = Trainer(model)
        
        # policy manager
        self.policy_manager: RetrainPolicyManager = policy_manager or RetrainPolicyManager()
        
        # server config
        self.total_clients = num_partitions
        self.total_rounds = total_rounds

        # server state
        self.state: ServerState= ServerState()
        self.cluster_state: Optional[ClusterState] = \
            ClusterState(initial_model= model.cluster) if enable_cluster else None
        
        # Track current retraining cluster ID
        self.current_retrain_cluster: Optional[int] = None

        # Synchronization locks
        self.cycle_lock = threading.Lock()
        self.cycle_cv = threading.Condition(self.cycle_lock)
        
        self.pred_lock = threading.Lock()
        self.pred_cv = threading.Condition(self.pred_lock)
        
        self.retrain_lock = threading.Lock()
        self.retrain_cv = threading.Condition(self.retrain_lock)

        self.record_lock = threading.Lock()
        self.record_cv = threading.Condition(self.record_lock)
        
        # XML-RPC server
        self.rpc_server = ThreadedXMLRPCServer(
            ("0.0.0.0", my_config["server_port"]),
            logRequests=False,
            allow_none=True
        )
        
        self.after_retrain = False
        
        self._register_methods()
        self._running = False
        self.save_root:Path = Path(save_root)
        
        logger.info("Federated server initialized")
    
    def _register_methods(self):
        """Register RPC methods for client communication."""
        self.rpc_server.register_function(self.get_global_model)
        self.rpc_server.register_function(self.get_token)
        self.rpc_server.register_function(self.acknowledge_prediction)
        self.rpc_server.register_function(self.acknowledge_retrain)
        self.rpc_server.register_function(self.record)
    
    def start(self):
        """启动服务器"""
        self._running = True
        self._initialize()
        
        logger.info(f"Server started on port {my_config["server_port"]}, total clients: {self.total_clients}")
        logger.info(f"Total rounds: {self.total_rounds if self.total_rounds > 0 else 'unlimited'}")
        
        # initialize record
        self.initialize_record()
        try:
            self.rpc_server.serve_forever()
        except KeyboardInterrupt:
            logger.info("Server stopped by user")
        # finally:
        #     self.stop()
    
    def stop(self):
        """停止服务器"""
        self._running = False

        logger.info("Stopping server...")
        try:
            DataServiceProxy().stop()  # 停止数据服务代理
            time.sleep(1)  # 等待数据服务停止
        except Exception as e:
            logger.info(f"Data service unreachable, assuming stopped: {e!r}")

        self.rpc_server.shutdown()
        self.rpc_server.server_close()
        logger.info("Server shutdown complete")
        logger.info("Server stopped")
    
    def _initialize(self):
        """初始化服务器"""
        # 加载预训练模型（如果存在）
        model_dir = Path(self.save_root) / my_config["pretrain_dir"]
        model_path = model_dir / f"{self.trainer.model.__class__.__name__.lower()}.pth"
        
        logger.info(f"Try to load pretrained model from {model_path}")
        if model_path.exists():
            self.trainer.load_model(model_path)
            logger.info(f"Loaded pretrained model from {model_path}")

        self.state.client_last_retrain_cycle = [0] * self.total_clients
        # 开始第一轮
        # self._next_round()
    
    def _next_round(self):
        """进入下一轮"""
        self.state.cycle += 1
        
        # 检查是否达到总轮数
        if self.total_rounds > 0 and self.state.cycle > self.total_rounds:
            logger.info(f"Reached total cycle limit ({self.total_rounds})")
            self.stop()
            return
        
        logger.info(f"Starting cycle {self.state.cycle}")
        
        # 重置状态
        self.state.reset_cycle()
        self.trainer.reset()
        gc.collect()
    
    # RPC 方法实现
    @rpc_method
    def get_global_model(self, tuple_in = None) -> Tuple:
        """
        get_global_model - 返回模型权重以避免内存泄漏
        """
        logger.debug(f"Client requesting global model, tuple_in: {tuple_in}, self.cluster_state: {self.cluster_state is not None}")
        if self.cluster_state and self.state.cycle  > 1 and tuple_in != None:
            # 如果启用了集群状态，返回集群状态和cluster_label
            cid = tuple_in[0]
            cluster_label, cluster_weights = self.cluster_state.get_client_cluster(cid)
            
            logger.debug(f"Return Client {cid} cluster {cluster_label} weights")
            # 返回common模型的权重
            return (self.trainer.get_weights(self.trainer.model.common), cluster_weights, cluster_label, self.trainer.get_weights(self.trainer.model.common_stem))
        
        logger.debug("Return global model weights")
        # 返回完整模型权重
        return (self.trainer.get_weights(),)
    
    @rpc_method
    def get_token(self, tuple_in: Tuple[int]) -> Tuple[int]:
        """
        Generate a token for the client to proceed with the current cycle.
        Args:
            tuple_in (Tuple[client_id]): A tuple containing the client ID.
        Returns:
            Tuple[int]: A tuple containing the current cycle number.
        """
        client_id, = tuple_in
        logger.debug(f"Client {client_id} requesting token for cycle {self.state.cycle}")
        with self.cycle_lock:
            self.state.token_acks.add(client_id)

            # if not all clients have acknowledged the token
            if len(self.state.token_acks) < self.total_clients:
                self.cycle_cv.wait()
            else:
                # last client, reset cycle include token acks
                self._next_round()

                # signal all waiting threads
                self.cycle_cv.notify_all()

            logger.debug(f"send Client {client_id} token for cycle {self.state.cycle}")
            return (self.state.cycle, )
    
    @rpc_method
    def acknowledge_prediction(
        self,
        tuple_in: Tuple[int, Metrics, bool]
    ) -> Optional[Tuple[int, TrainingConfig]]:
        """
        Handle client prediction acknowledgment.
        Args:
            tuple_in (Tuple[int, Metrics, bool]):
            - client_id (int): 客户端ID
            - metrics (Metrics): 客户端评估指标
            - need_retrain (bool): 是否需要重训练
        Returns:
            Optional[Tuple[retrain_round, TrainingConfig]]: 如果需要重训练，返回重训练轮
        """
        client_id, metrics, need_retrain = tuple_in
        
        with self.pred_lock:
            # 记录客户端信息
            self.state.client_metrics[client_id] = metrics
            if need_retrain: self.state.client_requests.add(client_id)
            self.state.prediction_acks.add(client_id)
            
            logger.debug(
                f"Client {client_id} ack: accuracy={metrics.accuracy:.2%}, "
                f"retrain={need_retrain}"
            )
            
            # 检查是否所有客户端都已确认
            if len(self.state.prediction_acks) < self.total_clients:
                self.pred_cv.wait()
            else:
                # 最后一个客户端，做决策
                self._make_retrain_decision()
                self.pred_cv.notify_all()
                        
            # 返回重训练配置
            if (self.state.retrain_decision and 
                self.state.retrain_decision.should_retrain and
                client_id in self.state.retrain_decision.clients):
                # 重训练决策已做出, prepare retrain config
                self.trainer.setup()
                self.trainer.reset()
                return (self.state.retrain_config, )
            
            return None
    
    @rpc_method
    def acknowledge_retrain(
        self,
        tuple_in: Tuple[int, List[np.ndarray], Metrics]
    ) -> Optional[Tuple]:
        """
        Handle client retrain acknowledgment.
        Args:
            tuple_in (Tuple[int, List[np.ndarray], Metrics]):
            - client_id (int): 客户端ID
            - weights (List[np.ndarray]): 客户端模型权重
            - metrics (Metrics): 客户端评估指标
        Returns:
            Optional[Tuple[TrainingConfig]]: 如果需要继续重训练，返回重训练配置
        """
        self.after_retrain = True
        
        client_id, weights, metrics = tuple_in
        
        with self.retrain_lock:
            # 记录训练结果
            self.state.retrain_acks[client_id] = (weights, metrics)
            
            logger.debug(
                f"Client {client_id} retrain ack: "
                f"{len(self.state.retrain_acks)}/{len(self.state.retrain_decision.clients)}"
            )
            
            # 检查是否所有参与客户端都已完成
            if set(self.state.retrain_acks.keys()) < self.state.retrain_decision.clients:
                self.retrain_cv.wait()
            else:
                # 最后一个客户端，执行聚合
                self._aggregate_and_update()
                self.retrain_cv.notify_all()
            
            # 检查是否继续训练
            if (self.state.retrain_decision and 
                self.state.retrain_decision.should_retrain and
                client_id in self.state.retrain_decision.clients):
                return (self.state.retrain_config, )
            
            return None
    
    def _make_retrain_decision(self):
        """做出重训练决策"""
        # 聚合客户端指标
        metrics_list = list(self.state.client_metrics.values())
        aggregated_metrics = self.trainer.aggregate_evaluations(metrics_list)

        # 更新集群状态
        clusters_metrics = []
        if self.cluster_state:
            # 更新集群状态
            moe_gates_list = np.stack(
                [metrics.moe_gate for metrics in metrics_list]
            )
            self.cluster_state.update(moe_gates_list, cycle=self.state.cycle, after_retrain=self.after_retrain)
            self.after_retrain = False
            logger.info(f"Cluster state updated with {len(self.cluster_state.centers)} clusters")

            # 更新客户端metrics的cluster_label
            for cid, label in enumerate(self.cluster_state.client_labels):
                if cid in self.state.client_metrics:
                    self.state.client_metrics[cid].cluster_label = label

            # 聚合集群指标
            for cluster in set(self.cluster_state.client_labels):
                clients = self.cluster_state.get_cluster_clients(cluster)
                cluster_metrics = self.trainer.aggregate_evaluations(
                    [self.state.client_metrics[cid] for cid in clients]
                )
                # add cluster label to metrics
                cluster_metrics.cluster_label = cluster  
                clusters_metrics.append(cluster_metrics)
                
            logger.info(
                f"Cycle {self.state.cycle} aggregated cluster metrics: "
                f"{[f'\n - cluster {m.cluster_label}: accuracy={m.accuracy:.2%}, loss={m.loss:.4f}, moe_weight={m.moe_weight}' 
                    for m in clusters_metrics]}"
            )
        
        logger.info(
            f"Cycle {self.state.cycle} aggregated metrics: "
            f"accuracy={aggregated_metrics.accuracy:.2%}, "
            f"loss={aggregated_metrics.loss:.4f}"
        )
        
        # 做出决策
        self.state.retrain_decision = self.policy_manager.make_decision(
            client_metrics=self.state.client_metrics,
            client_requests=self.state.client_requests,
            global_metrics=aggregated_metrics,
            cycle=self.state.cycle,
            last_retrain_cycle=self.state.last_retrain_cycle,
            clusters_metrics=clusters_metrics if self.cluster_state else [],
            clusters_last_retrain_cycle= self.cluster_state.clusters_last_retrain_cycle if self.cluster_state else [],
            client_last_retrain_cycle=self.state.client_last_retrain_cycle,
        )
        
        if self.state.retrain_decision.should_retrain:
            logger.info(
                f"Retrain decision: {len(self.state.retrain_decision.clients)} clients, "
                f"{self.state.retrain_decision.rounds} rounds,"
                f" training type: {self.state.retrain_decision.training_type}"
            )
            
            # 初始化重训练
            self.state.retrain_round = 1
            self.state.retrain_config = TrainingConfig(
                training_type=self.state.retrain_decision.training_type)
        else:
            logger.info("No retrain needed")
            # self._next_round()
    
    def _aggregate_and_update(self):
        """聚合模型并更新"""
        logger.info(
            f"Aggregating models from {len(self.state.retrain_acks)} clients "
            f"(round {self.state.retrain_round}/{self.state.retrain_decision.rounds})"
        )
        
        # 1. sort retrain acks by client ID
        self.state.retrain_acks = {
            k: v for k, v in sorted(self.state.retrain_acks.items(), key=lambda item: item[0])
        }
        # 2. prepare weights and sizes for aggregation
        weights_and_sizes = [
            (weights, metrics.train_sample_size)
            for weights, metrics in self.state.retrain_acks.values()
        ]
        # 3. aggregate weights from all clients
        aggregated_weights = self.trainer.aggregate_weights(weights_and_sizes)
                
        # [Optional: when cluster is enabled] aggregate cluster weights
        # - - when training_type is None or "cluster", Update cluster state
        self.current_retrain_cluster = None
        if self.cluster_state \
            and (self.state.retrain_decision.training_type is None \
                 or self.state.retrain_decision.training_type == "cluster"):
            for cluster in set(self.cluster_state.get_client_cluster(cid)[0] \
                               for cid in self.state.retrain_acks):
                cluster_clients = [cid for cid in self.cluster_state.get_cluster_clients(cluster)\
                                   if cid in self.state.retrain_acks]
                # only aggregate weights from ack client in the cluster
                cluster_weights_and_sizes = [
                    (weights, metrics.train_sample_size)
                    for cid, (weights, metrics) in self.state.retrain_acks.items()
                    if cid in cluster_clients
                ]

                # aggregate cluster weights
                cluster_aggregated_weights = self.trainer.aggregate_weights(cluster_weights_and_sizes)

                # update cluster state
                self.trainer.set_weights(cluster_aggregated_weights)
                self.cluster_state.weights[cluster] = self.trainer.get_weights(self.trainer.model.cluster)
                
                logger.info(f"Updated cluster {cluster} weights after aggregation")
                
                if self.state.retrain_decision.training_type == "cluster":
                    self.current_retrain_cluster = cluster
                    logger.info(f"Training type: 'cluster', current cluster: {cluster}")

        # 4. 更新全局模型
        self.trainer.set_weights(aggregated_weights)
        logger.info(
            f"Aggregated model weights from {len(self.state.retrain_acks)} clients"
        )
        

        # 5. 聚合评估指标
        metrics_list = [metrics for _, metrics in self.state.retrain_acks.values()]
        aggregated_metrics = self.trainer.aggregate_evaluations(metrics_list)
        logger.info(
            f"Retrain round {self.state.retrain_round} metrics: "
            f"loss={aggregated_metrics.loss:.4f}, "
            f"accuracy={aggregated_metrics.accuracy:.2%}"
        )
        
        # 6. 清空 retrain ack, 准备下一轮
        self.state.reset_retrain()
        self.state.retrain_round += 1
        
        
        # 是否继续or 结束重训
        # check early stopping condition
        should_stop = self.trainer.early_stopping(
            aggregated_metrics.loss,
            self.trainer.model,
            self.state.retrain_round - 1,
            self.cluster_state.weights if self.cluster_state else []
        )
        
        # check if we should stop training
        if should_stop or self.state.retrain_round > self.state.retrain_decision.rounds:
            if should_stop:
                logger.info("Early stopping triggered")
            
            # load best model if available
            if self.trainer.early_stopping.best_state_dict:
                self.trainer.model.load_state_dict(
                    self.trainer.early_stopping.best_state_dict
                )
                logger.info("Loaded best model")

            # [Optional: when cluster is enabled] load best cluster weights
            if self.trainer.early_stopping.best_cluster_weights and self.cluster_state:
                self.cluster_state.weights = \
                    self.trainer.early_stopping.best_cluster_weights.copy()
            
            # Update cooldown - last retrain cycle
            if self.state.retrain_decision.training_type == "client":
                # 客户端重训，更新最后重训时间
                for cid in self.state.retrain_decision.clients:
                    self.state.client_last_retrain_cycle[cid] = self.state.cycle
                logger.info(f"Updated client last retrain cycle {self.state.cycle}" 
                             f"to {self.state.retrain_decision.clients}")
                
            elif self.state.retrain_decision.training_type == "common":
                # 通用重训，更新最后重训时间
                self.state.last_retrain_cycle = self.state.cycle - round(my_config["cooldown"] * 0.5)
                logger.info(f"Updated common last retrain cycle to {self.state.last_retrain_cycle}")
                
            elif self.state.retrain_decision.training_type == "cluster" :
                if self.current_retrain_cluster is not None:
                    # 如果启用了集群状态，更新所有集群的最后重训时间
                    for i in range(len(self.cluster_state.clusters_last_retrain_cycle)):
                        self.cluster_state.clusters_last_retrain_cycle[i] = self.state.cycle - round(my_config["cooldown"] * 0.5)
                    logger.info(f"Updated all clusters last retrain cycle to {self.state.cycle - round(my_config["cooldown"] * 0.5)}")
                    
                    # 集群重训，更新当前集群的最后重训时间
                    self.cluster_state.clusters_last_retrain_cycle[self.current_retrain_cluster] = self.state.cycle
                    logger.info(f"Updated cluster {self.current_retrain_cluster} last retrain cycle to {self.state.cycle}")
                    self.current_retrain_cluster = None
            else:
                self.state.last_retrain_cycle = self.state.cycle
                if self.cluster_state:
                    # 如果启用了集群状态，更新所有集群的最后重训时间
                    for i in range(len(self.cluster_state.clusters_last_retrain_cycle)):
                        self.cluster_state.clusters_last_retrain_cycle[i] = self.state.cycle - round(my_config["cooldown"] * 0.5)
                    logger.info(f"Updated all clusters last retrain cycle to {self.state.cycle - round(my_config["cooldown"] * 0.5)}")
                logger.info(f"Updated last retrain cycle to {self.state.last_retrain_cycle}")
            
            # retrain decision completed, reset decision
            self.state.reset_retrain_decision()

            clear_gpu_memory(aggressive=True)

    @rpc_method
    def record(self, tuple_in: Tuple[int, List, List]) -> None:
        """
        Record.
        Args:
            tuple_in (Tuple[cid, y, pred]): A tuple containing two lists:
        """
        cid, y, pred = tuple_in
        with self.record_lock:
            self.state.record_acks[cid] = (y, pred)
            logger.debug(f"Client {cid} recorded {len(y)} predictions")
            
            # check if all clients have recorded
            if len(self.state.record_acks) < self.total_clients:
                self.record_cv.wait()
            else:
                # last client, reset cycle and notify all
                y = []
                pred = []
                for client_y, client_pred in self.state.record_acks.values():
                    y.extend(client_y)
                    pred.extend(client_pred)
                corrects = sum(
                    1 for _y, _pred in 
                    zip(y, pred) if _y == _pred
                )
                record = {
                    "cid": -1,
                    "cycle": self.state.cycle,
                    "accuracy": corrects / len(y) if len(y) > 0 else 0,
                    "f1": f1_score(list(y), list(pred),
                                average="weighted", zero_division=0),
                }
                name = "server"
                path = self.save_root / self.policy_manager.policy_type.value / "metrics"
                append_csv(record, path, name)

                self.record_cv.notify_all()
                logger.info(f"All clients have recorded predictions for cycle {self.state.cycle}")
    
    def initialize_record(self) -> None:
        """
        Record.
        """

        record = {
            "cid": -1,
            "cycle": self.state.cycle,
            "accuracy": 0,
            "f1": 0,
        }
        name = "server"
        path = self.save_root / self.policy_manager.policy_type.value / "metrics"
        append_csv(record, path, name, initial=True)