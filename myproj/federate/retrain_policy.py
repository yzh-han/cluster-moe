from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from enum import Enum

from myproj.training import Metrics
from myproj.common import my_config, setup_logger

from typing import List, Dict, Optional, Any, Tuple, Union, Callable, Set

logger = setup_logger(__name__, level=my_config.get("log_level", "INFO"))

@dataclass
class RetrainDecision:
    """
    Information about which client, retrain round decisions.

    Attributes:
        clients (set[int]): Set of client IDs that are requesting retraining.
        total_round (int): The total number of rounds for which retraining is requested.
    """

    clients: set[int] = field(default_factory=set)  # List of client IDs requesting retrain
    rounds: int = 0
    training_type: Optional[str] = None  # Type of training, e.g., "common", "cluster", etc.

    @property
    def should_retrain(self) -> bool:
        """Whether retraining should be performed."""
        return len(self.clients) > 0 and self.rounds > 0
    
class PolicyType(Enum):
    """Policy type enumeration for retraining strategies."""
    # THRESHOLD = "threshold"          # Threshold-based
    NEVER = "never"                     # Never retrain
    PERIODIC = "periodic"               # Periodic retrain
    CLIENT = "client"                   # when 1 client requests, retrain on low accuracy clients
    CLIENT_DROP = "client_drop"         # when 1 client requests, retrain on all clients
    SELECTIVE_AVG = "selective_avg"     # selective average drop
    GLOBAL_AVG = "global_avg"           # global average
    # ADAPTIVE = "adaptive"             # Adaptive strategy
    CLUSTER = "cluster"                 # cluster retrain policy

class RetrainPolicy(ABC):
    """Abstract base class for retraining strategies."""
    
    def __init__(self, **kwargs):
        self.config = kwargs
    
    @abstractmethod
    def evaluate(
        self,
        client_metrics: Dict[int, Metrics],
        client_requests: Set[int],
        global_metrics: Metrics,
        cycle: int,
        last_retrain_cycle: int,
        clusters_metrics: Optional[List[Metrics]] = None,
        clusters_last_retrain_cycle: Optional[List[int]] = None,
        client_last_retrain_cycle: Optional[List[int]] = None,
    ) -> Tuple[bool, Set[int], Optional[str]]:
        """Evaluate whether retraining is needed.
        
        Returns:
            (should_retrain, selected_clients)
        """
        pass
    
    def check_cooldown(self, cycle: int, last_retrain_cycle: int) -> bool:
        """Check cooldown period."""
        cooldown = my_config.get('cooldown', 5)
        result = cycle - last_retrain_cycle >= cooldown
        if not result:
            logger.debug(f"Cooldown check failed: cycle={cycle}, last_retrain={last_retrain_cycle}, cooldown={cooldown}, diff={cycle - last_retrain_cycle}")
        return result
    

class NoRetrainPolicy(RetrainPolicy):
    """No retrain policy, always return empty retrain decision."""
    
    def evaluate(
        self,
        client_metrics: Dict[int, Metrics],
        client_requests: Set[int],
        global_metrics: Metrics,
        cycle: int,
        last_retrain_cycle: int,
        clusters_metrics: Optional[List[Metrics]] = None,
        clusters_last_retrain_cycle: Optional[List[int]] = None,
        client_last_retrain_cycle: Optional[List[int]] = None,
    ) -> Tuple[bool, Set[int], Optional[str]]:
        """Always return empty retrain decision."""
        return False, set(), None

@dataclass
class PeriodicRetrainPolicy(RetrainPolicy):
    """Fixed retrain policy, always return retrain decision with all clients."""

    def evaluate(
        self,
        client_metrics: Dict[int, Metrics],
        client_requests: Set[int],
        global_metrics: Metrics,
        cycle: int,
        last_retrain_cycle: int,
        clusters_metrics: Optional[List[Metrics]] = None,
        clusters_last_retrain_cycle: Optional[List[int]] = None,
        client_last_retrain_cycle: Optional[List[int]] = None,
    ) -> Tuple[bool, Set[int], Optional[str]]:
        
        """Always return retrain decision with all clients."""
        
        interval = my_config.get('retrain_interval', 100)

        # retrain_decision = RetrainDecision()

        if cycle % interval == 0:
            return True, set(client_metrics.keys()), None

        return False, set(), None

@dataclass
class ClientPolicy(RetrainPolicy):
    """ when 1 client's request retrain, retrain on low accuracy clients with per-client cooldown"""
    def evaluate(
        self,
        client_metrics: Dict[int, Metrics],
        client_requests: Set[int],
        global_metrics: Metrics,
        cycle: int,
        last_retrain_cycle: int,
        clusters_metrics: Optional[List[Metrics]] = None,
        clusters_last_retrain_cycle: Optional[List[int]] = None,
        client_last_retrain_cycle: Optional[List[int]] = None,
    ) -> Tuple[bool, Set[int], Optional[str]]:
        """Check if any client has requested retrain with per-client cooldown."""
        
        # If no clients requested retraining, return directly
        if not client_requests:
            return False, set(), None
            
        # Check per-client cooldown period
        eligible_clients = set()
        
        for cid in client_requests:
            if client_last_retrain_cycle is None:
                # If no client retrain history, allow retraining
                eligible_clients.add(cid)
            elif cid >= len(client_last_retrain_cycle):
                # If client ID exceeds range, allow retraining
                eligible_clients.add(cid)
            else:
                # Check client-specific cooldown period
                if self.check_cooldown(cycle, client_last_retrain_cycle[cid]):
                    eligible_clients.add(cid)
                    logger.debug(f"Client {cid} eligible for retrain: cycle={cycle}, last_retrain={client_last_retrain_cycle}")
        
        # If there are eligible clients, trigger retraining
        if eligible_clients:
            logger.debug(f"ClientPolicy triggered retrain for clients: {eligible_clients}")
            return True, eligible_clients, "client"
        
        return False, set(), None
    
@dataclass
class ClientDropTriggerPolicy(RetrainPolicy):
    """ when 1 client's request retrain, retrain on all clients"""
    def evaluate(
        self,
        client_metrics: Dict[int, Metrics],
        client_requests: Set[int],
        global_metrics: Metrics,
        cycle: int,
        last_retrain_cycle: int,
        clusters_metrics: Optional[List[Metrics]] = None,
        clusters_last_retrain_cycle: Optional[List[int]] = None,
        client_last_retrain_cycle: Optional[List[int]] = None,
    ) -> Tuple[bool, Set[int], Optional[str]]:
        """Check if any client has dropped below the accuracy threshold."""
        if not self.check_cooldown(cycle, last_retrain_cycle):
            return False, set(), None # In cooldown period, no retrain
        
        # trigger retrain if any client has requested retrain
        if client_requests:
            return True, set(client_metrics.keys()), None  # All clients participate
        
        return False, set(), None

@dataclass
class SelectiveAvgDropPolicy(RetrainPolicy):
    """Trigger when average accuracy drops, retrain on request clients."""
    
    def evaluate(
        self,
        client_metrics: Dict[int, Metrics],
        client_requests: Set[int],
        global_metrics: Metrics,
        cycle: int,
        last_retrain_cycle: int,
        clusters_metrics: Optional[List[Metrics]] = None,
        clusters_last_retrain_cycle: Optional[List[int]] = None,
        client_last_retrain_cycle: Optional[List[int]] = None,
    ) -> Tuple[bool, Set[int], Optional[str]]:
        """Check if any client's accuracy is below the threshold."""
        if not self.check_cooldown(cycle, last_retrain_cycle):
            return False, set(), None # In cooldown period
        
        threshold = my_config.get('threshold', 0.70)
        
        # Check global accuracy
        if global_metrics.accuracy < threshold and client_requests:
            return True, client_requests, None  # Only requesting clients participate
        
        return False, set(), None
    
    
@dataclass
class GlobalAvgDropPolicy(RetrainPolicy):
    """Trigger when global average accuracy drops, retrain on all clients."""
    
    def evaluate(
        self,
        client_metrics: Dict[int, Metrics],
        client_requests: Set[int],
        global_metrics: Metrics,
        cycle: int,
        last_retrain_cycle: int,
        clusters_metrics: Optional[List[Metrics]] = None,
        clusters_last_retrain_cycle: Optional[List[int]] = None,
        client_last_retrain_cycle: Optional[List[int]] = None,
    ) -> Tuple[bool, Set[int], Optional[str]]:
        """Check if global average accuracy is below the threshold."""
        if not self.check_cooldown(cycle, last_retrain_cycle):
            return False, set(), None # In cooldown period
        
        threshold = my_config.get('threshold', 0.70)

        if global_metrics.accuracy < threshold:
            return True, set(client_metrics.keys()), None  # 所有客户端参与
        
        return False, set(), None
    
@dataclass
class ClusterPolicy(RetrainPolicy):
    """Trigger when global average accuracy drops, retrain on all clients."""
    
    def evaluate(
        self,
        client_metrics: Dict[int, Metrics],
        client_requests: Set[int],
        global_metrics: Metrics,
        cycle: int,
        last_retrain_cycle: int,
        clusters_metrics: Optional[List[Metrics]] = None,
        clusters_last_retrain_cycle: Optional[List[int]] = None,
        client_last_retrain_cycle: Optional[List[int]] = None,
    ) -> Tuple[bool, Set[int], Optional[str]]:
        """Check if global average accuracy is below the threshold."""
        
        threshold = my_config.get('threshold', 0.70)

        # 1. retrain common model on all clients
        if (global_metrics.moe_weight[1] < 0.1
            and self.check_cooldown(cycle, last_retrain_cycle)):
            logger.debug(f"--- Cycle {cycle} --- ClusterPolicy: Common model retrain triggered - moe_weight[1] {global_metrics.moe_weight[1]:.3f} < 0.1")
            return True, set(client_metrics.keys()), "common"  # all users participate if common weight is low
        
        # 2. retrain all model on all clients 
        if (global_metrics.accuracy < threshold 
            and self.check_cooldown(cycle, last_retrain_cycle)):
            logger.debug(f"--- Cycle {cycle} --- ClusterPolicy: Global retrain triggered - accuracy {global_metrics.accuracy:.3f} < {threshold}")
            return True, set(client_metrics.keys()), None  # all users participate
        
        # * Check if clusters_metrics and clusters_last_retrain_cycle are available
        if clusters_metrics is None or clusters_last_retrain_cycle is None:
            return False, set(), None
        
        # Make a copy to avoid modifying the original list
        clusters_metrics_copy = clusters_metrics.copy()
        
        # 3. retrain cluster model on lowest acc cluser 
        clusters_metrics_copy.sort(key=lambda m: m.accuracy)
        for lowest_acc_cluster in clusters_metrics_copy:
            # lowest_acc_cluster = clusters_metrics_copy[0]
            clients = set(cid for cid, m in client_metrics.items() if m.cluster_label == lowest_acc_cluster.cluster_label)
            
            if len(clients) < 2: continue  # 至少需要两个客户端参与重训练
            
            if lowest_acc_cluster.accuracy >= threshold:
                break  # 如果集群的平均准确率高于阈值，则不需要重训练
            
            if lowest_acc_cluster.cluster_label >= len(clusters_last_retrain_cycle):
                raise ValueError(
                    f"Cluster label {lowest_acc_cluster.cluster_label} exceeds last retrain cycle length {len(clusters_last_retrain_cycle)}"
                )
            if (lowest_acc_cluster.accuracy < threshold
                and self.check_cooldown(
                    cycle, clusters_last_retrain_cycle[lowest_acc_cluster.cluster_label])):
                
                logger.debug(f"--- Cycle {cycle} --- ClusterPolicy:"
                            f" Cluster {lowest_acc_cluster.cluster_label} retrain triggered"
                            f" - clients: {set(cid for cid, m in client_metrics.items() if m.cluster_label == lowest_acc_cluster.cluster_label),}"
                            f" - accuracy {lowest_acc_cluster.accuracy:.3f} < {threshold}, last_retrain: {clusters_last_retrain_cycle[lowest_acc_cluster.cluster_label]}")
                # 如果集群的平均准确率低于阈值，则重训练
                # 选择集群客户端参与重训练
                return (
                    True, 
                    clients,
                    "cluster"
                )
        
        # 4. retrain cluster model on low cluster weight cluser
        clusters_metrics_copy.sort(key=lambda m: m.moe_weight[0])
        lowest_weight_cluster = clusters_metrics_copy[0]
        if lowest_weight_cluster.cluster_label >= len(clusters_last_retrain_cycle):
            raise ValueError(
                f"Cluster label {lowest_weight_cluster.cluster_label} exceeds last retrain cycle length {len(clusters_last_retrain_cycle)}"
            )
        if (lowest_weight_cluster.moe_weight[0] < 0.2
            and self.check_cooldown(
                cycle, clusters_last_retrain_cycle[lowest_weight_cluster.cluster_label])):
            logger.debug(f"--- Cycle {cycle} --- ClusterPolicy:"
                         f" Cluster {lowest_weight_cluster.cluster_label} retrain triggered"
                         f" - clients: {set(cid for cid, m in client_metrics.items() if m.cluster_label == lowest_weight_cluster.cluster_label),}"
                         f" - moe_weight[0] {lowest_weight_cluster.moe_weight[0]:.3f} < 0.4, last_retrain: {clusters_last_retrain_cycle[lowest_weight_cluster.cluster_label]}")
            # 如果集群的 moe_weight 低于阈值，则重训练
            # 选择集群客户端参与重训练
            return (
                True, 
                set(cid for cid, m in client_metrics.items() 
                    if m.cluster_label == lowest_weight_cluster.cluster_label),
                "cluster"
            )
        return False, set(), None

# 策略工厂
STRATEGY_REGISTRY = {
    # PolicyType.THRESHOLD: ThresholdStrategy,
    PolicyType.NEVER: NoRetrainPolicy,
    PolicyType.PERIODIC: PeriodicRetrainPolicy,
    PolicyType.CLIENT: ClientPolicy,
    PolicyType.CLIENT_DROP: ClientDropTriggerPolicy,
    PolicyType.SELECTIVE_AVG: SelectiveAvgDropPolicy,
    PolicyType.GLOBAL_AVG: GlobalAvgDropPolicy,
    # PolicyType.ADAPTIVE: AdaptiveStrategy,
    PolicyType.CLUSTER: ClusterPolicy,
}

class RetrainPolicyManager:
    """重训练策略管理器"""
    
    def __init__(
        self,
        policy_type: PolicyType,
        retrain_rounds: int = 12,
    ):
        self.policy_type = policy_type
        self.retrain_rounds = retrain_rounds
        
        # 创建策略实例
        policy_cls: RetrainPolicy = STRATEGY_REGISTRY.get(policy_type)
        if not policy_cls:
            raise ValueError(f"Unknown policy type: {policy_type}")
        self.policy: RetrainPolicy = policy_cls()
    
    def make_decision(
        self,
        client_metrics: Dict[int, Metrics],
        client_requests: Set[int],
        global_metrics: Metrics,
        cycle: int,
        last_retrain_cycle: int,
        clusters_metrics: Optional[List[Metrics]] = None,
        clusters_last_retrain_cycle: Optional[List[int]] = None,
        client_last_retrain_cycle: Optional[List[int]] = None,
    ) -> RetrainDecision:
        """做出重训练决策"""
    
        # 评估策略
        res = self.policy.evaluate(
            client_metrics,
            client_requests,
            global_metrics,
            cycle,
            last_retrain_cycle,
            clusters_metrics,
            clusters_last_retrain_cycle,
            client_last_retrain_cycle,
        )

        should_retrain = res[0]
        selected_clients = res[1]
        training_type = res[2] if len(res) > 2 else None
        
        # 创建决策
        decision = RetrainDecision(
            clients=selected_clients if should_retrain else set(),
            rounds=self.retrain_rounds if should_retrain else 0,
            training_type=training_type if should_retrain else None
        )
                
        return decision
    