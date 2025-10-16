# myproj/federate/data_drift.py
"""Data drift control module for federated learning experiments.

This module provides functionality to simulate and control data drift
patterns in federated learning scenarios, including sudden and gradual
drift events across different time periods.
"""

import logging
import random
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional, Set, Tuple

from myproj.common import my_config, setup_logger


logger = setup_logger(__name__, level=my_config["log_level"])

class DriftType(Enum):
    """Types of data drift that can occur in federated learning."""
    SUDDEN = "sudden"    # Sudden drift
    GRADUAL = "gradual"  # Gradual drift


@dataclass
class Token:
    """Data access token for federated learning clients."""
    distribution: List[float]
    
    def __post_init__(self):
        """
        Validate the token distribution.
        - Must not be empty.
        - Must sum to 1.0 (within a small tolerance).
        - Must have non-negative weights.
        """
        if not self.distribution:
            raise ValueError("Distribution cannot be empty")
        if abs(sum(self.distribution) - 1.0) > 1e-6:
            raise ValueError(f"Distribution must sum to 1.0, got {sum(self.distribution)}")
        if any(w < 0 for w in self.distribution):
            raise ValueError("Distribution weights must be non-negative")
    
    def at(self, domain_idx: int) -> float:
        """
        Get the weight at a specific domain index.
        Args:
            domain_idx (int): The index of the domain to access.
        Returns:
            out (float): The weight for the specified domain.
        """
        if 0 <= domain_idx < len(self.distribution):
            return self.distribution[domain_idx]
        raise IndexError(f"Domain index {domain_idx} out of range")


@dataclass
class DriftEvent:
    """
    Drift event configuration
    """
    drift_round: int
    """dirft occurs at this round"""
    drift_type: DriftType
    """Type of drift: SUDDEN or GRADUAL"""
    magnitude: float
    """client proportion affected by the drift"""
    distance: int
    """Distance of the drift, positive or negative"""
    duration: Optional[int] = None
    """Duration for gradual drift, None for sudden drift"""
    
    def __post_init__(self):
        """ 
        Validate the drift event configuration.
        - magnitude must be in [0, 1].
        - For gradual drift, duration must be specified.
        """
        if not 0 <= self.magnitude <= 1:
            raise ValueError(f"Magnitude must be in [0, 1], got {self.magnitude}")
        if self.drift_type == DriftType.GRADUAL and not self.duration:
            raise ValueError("Gradual drift requires duration")


@dataclass
class DriftSet:
    """
    Drift configuration set

    Attributes:
        sudden (Dict[int, Dict]): sudden drift configuration
        gradual (Dict[int, Dict]): gradual drift configuration

    Methods:
    ```python
        to_events(total_rounds: int = 100) -> Deque[DriftEvent]:
        # Convert the drift configuration to a list of DriftEvent objects.
    ```
    Example:
        ```
        sudden = {10: {"magnitude": 0.1, "drift": 1}}
        gradual = {10: {"magnitude": 0.1, "drift": (5, 1)}}
        drift_set = DriftSet(sudden=sudden, gradual=gradual)
        events = drift_set.to_events(total_rounds=100)
        ```
    """
    sudden: Dict[int, Dict] = field(default_factory=dict)
    gradual: Dict[int, Dict] = field(default_factory=dict)
    
    def to_events(self, total_rounds: int) -> Deque[DriftEvent]:
        """
        Convert the drift configuration to a list of DriftEvent objects.

        Args:
            total_rounds (int): Total number of rounds in the simulation.
        
        Returns:
            out (Deque[DriftEvent]): List of drift events based on the configuration.
        """
        events: List[DriftEvent] = []
        
        # convert sudden drift
        for round_pct, config in self.sudden.items():
            events.append(DriftEvent(
                drift_round=round(round_pct * total_rounds),
                drift_type=DriftType.SUDDEN,
                magnitude=config["magnitude"],
                distance=config["drift"]
            ))
        
        # convert gradual drift
        for round_pct, config in self.gradual.items():
            duration, distance = config["drift"]
            events.append(DriftEvent(
                drift_round=round(round_pct * total_rounds),
                drift_type=DriftType.GRADUAL,
                magnitude=config["magnitude"],
                distance=distance,
                duration=round(duration * total_rounds)
            ))
        
        return deque(sorted(events, key=lambda e: e.drift_round))


@dataclass
class ClientDomainState:
    """
    Client domain state for data drift management.

    Methods:
        apply_sudden_drift(distance: int): Apply a sudden drift to the current domain.
        start_gradual_drift(distance: int, duration: int): Start a gradual drift.
        update_gradual_drift(): Update the gradual drift state.
    """
    # general state
    current: int
    """Current domain index of the client"""
    distribution: List[float]
    """Distribution of the client's data across domains"""
    
    # gradual drift state
    drift_speed: float = 0.0
    """Trigger to start gradual drift, and speed of drift (0.0 means no drift)"""
    drift_target: Optional[int] = None
    """Target domain index for gradual drift"""
    drift_source: Optional[int] = None
    """Source domain index for gradual drift"""
    
    
    def apply_sudden_drift(self, distance: int):
        """
        Apply a sudden drift to the current domain.
        - 1. Update distribution to reflect the sudden drift.
        - 2. Reset gradual drift state.
        """
        num_domains = len(self.distribution)
        self.current = (self.current + distance) % num_domains
        
        # reset distribution
        self.distribution = [0.0] * num_domains
        self.distribution[self.current] = 1.0
        
        # clear gradual drift state
        self._clear_drift_state()
    
    def start_gradual_drift(self, distance: int, duration: int):
        """
        start gradual drift

        - 1. set drift speed to trigger gradual drift
        - 2. set drift source and target domains
        
        Args:
            distance (int): The distance to drift, positive or negative.
            duration (int): The duration of the drift in rounds.
        """
        num_domains = len(self.distribution)

        # set drift state
        self.drift_speed = 1.0 / duration * self.distribution[self.current]
        self.drift_source = self.current
        self.drift_target = self.current = (self.current + distance) % num_domains
        
        
    def update_gradual_drift(self):
        """
        Update the gradual drift state.
        - 1. Check if gradual drift is active, by checking drift_speed.
        - 2. Calculate the transfer amount based on drift speed.
        - 3. Update the distribution:
        - 4. Check if completed, clear drift state.
        """
        # trigger gradual drift if speed is set
        if not self.drift_speed:
            return
        
        # calculate transfer amount
        transfer = min(
            self.drift_speed,
            self.distribution[self.drift_source]
        )
        
        # update distribution
        self.distribution[self.drift_source] -= transfer
        self.distribution[self.drift_target] += transfer
        
        # check whether completed
        if self.distribution[self.drift_source] < 1e-6:
            self.distribution[self.drift_source] = 0.0
            self._clear_drift_state()
    
    def _clear_drift_state(self):
        """
        clear the drift state
        - reset drift speed to 0.0
        - reset drift target and source to None
        """
        self.drift_speed = 0.0
        self.drift_target = None
        self.drift_source = None
    
    # def to_token(self) -> Token:
    #     """Generate access token"""
    #     return Token(distribution=self.distribution.copy())


class DriftController:
    """
    DriftController manages data drift across multiple clients and domains.
    
    Args:
        num_clients (int): Number of clients in the system.
        num_domains (int): Number of domains available for data distribution.
        total_rounds (int): Total number of rounds in the simulation.
        drift_set (DriftSet, optional): Configuration for drift events. If None, no drift events are applied.
    
    Methods:
        sample(client_id: int) -> int:
            Sample a domain for the client at the current round, return a domain index.
        update_round(round: int):
            Update the current round and apply drift events.
        get_client_distribution(client_id: int) -> List[float]:
            Get the current distribution of a client.
        get_drift_summary() -> Dict[str, any]:
            Get a summary of the current drift state, including domain distribution and drifting clients.
    Example:
        ```
        drift_set = DriftSet(
            sudden={10: {"magnitude": 0.1, "drift": 1}},
            gradual={20: {"magnitude": 0.2, "drift": (5, 1)}}
        )
        controller = DriftController(
            num_clients=4,
            num_domains=3,
            total_rounds=10,
            drift_set=drift_set
        )

        controller.update_round(1)
        ```
    """
    
    def __init__(
        self,
        num_clients: int,
        num_domains: int,
        total_rounds: int,
        drift_set: DriftSet = None,
        seed: int = 0
    ):
        # configurations
        self.num_clients: int = num_clients
        """Number of clients in the system"""
        self.num_domains: int = num_domains
        """Number of domains available for data distribution"""
        self.total_rounds: int = total_rounds
        """Total number of rounds in the simulation"""
        self.drift_events: Deque[DriftEvent] = drift_set.to_events(total_rounds) if drift_set else deque()
        """List of drift events to apply during the simulation"""

        # state
        self.current_round = seed
        
        self.seed = seed
        
        # initialize client domains
        self.client_states: Dict[int, ClientDomainState] = self._initialize_clients()
        """
        Dictionary mapping client IDs to their domain states.
        Format: `{client_id: ClientDomainState}`
        """
        
        logger.info(
            f"DriftController initialized: "
            f"{num_clients} clients, {num_domains} domains, "
            f"{len(self.drift_events)} drift events"
        )
        
        self.__post_init__()
    
    def __post_init__(self):
        # Create separate random generators for drift events and sampling
        if self.seed == 0:
            self.seed = my_config["seed"]

        seed = self.seed
        self.drift_rng = random.Random(seed * seed)  # For drift event application
        self.sample_rng = random.Random(seed)  # For domain sampling
        logger.info(f"DriftController initialized with seed: {self.seed}")

    def _initialize_clients(self) -> Dict[int, ClientDomainState]:
        """
        Initialize client domain states
        
        - Each client starts with a distribution of 1.0 in the first domain.
        - All other domains have a distribution of 0.0.
        """
        clients = {}
        
        for cid in range(self.num_clients):
            # All clients start with a distribution of 1.0 in the first domain
            distribution = [0.0] * self.num_domains
            distribution[0] = 1.0
            
            clients[cid] = ClientDomainState(
                current=0,
                distribution=distribution
            )
        
        return clients
    
    def sample(self, client_id: int) -> int:
        """
        Sample a domain for the client at a specific round, return a domain index.
        """
        # Get the client domain state
        if client_id not in self.client_states:
            raise ValueError(f"Invalid client ID: {client_id}")
        state = self.client_states[client_id]

        logger.debug(f"Sampling domain for client {client_id} at round {self.current_round}, "
                     f"current distribution: {state.distribution}")
        
        idx = self.sample_rng.choices(
			range(self.num_domains),
			weights=state.distribution,
			k=1
		)[0]
        
        return idx
    
    def update_round(self, round: int):
        """update the current round and apply drift events"""

        # if current round is already updated, do nothing
        if self.current_round >= round:
            return

        self.current_round = round

        # update gradual drifts for all clients
        self._update_gradual_drifts()
        
        # apply drift events for the current round
        self._apply_drift_events(round)

        distributions = [f"{cid}: {[f'{dist:.2f}' for dist in state.distribution]}" for cid, state in self.client_states.items()]
        logger.info(f"Updated to round {round}: ")
        for dist in distributions:
            logger.info(f"  {dist}")
    
    def _apply_drift_events(self, drift_round: int):
        """apply drift events for the current round"""
        while True:
            # if no drift event or the first event is after current round, break
            if not any(self.drift_events) or self.drift_events[0].drift_round > drift_round:
                break
            # if no more drift event, break
            if self.drift_events[0].drift_round < drift_round:
                raise ValueError(
                    f"Drift event {self.drift_events[0]} is before current round {drift_round}"
                )
            

            # 1. pop the first event
            event = self.drift_events.popleft()
            
            # sample clients based on magnitude
            num_affected = round(self.num_clients * event.magnitude)
            affected_clients = self.drift_rng.sample(
                range(self.num_clients),
                k=num_affected
            )
            
            logger.info(
                f"Round {drift_round}: Applying {event.drift_type.value} drift to "
                f"{num_affected} clients (distance={event.distance})"
            )
            
            # apply the drift to affected clients
            for cid in affected_clients:
                state = self.client_states[cid]
                
                if event.drift_type == DriftType.SUDDEN:
                    state.apply_sudden_drift(event.distance)
                elif event.drift_type == DriftType.GRADUAL:
                    state.start_gradual_drift(event.distance, event.duration)
    
    def _update_gradual_drifts(self):
        """ Update all clients that are in gradual drift state. """

        for client in self.client_states.values():
            if client.drift_speed:
                client.update_gradual_drift()
    
    
    def get_client_distribution(self, client_id: int) -> List[float]:
        """get the current distribution of a client"""
        if client_id not in self.client_states:
            raise ValueError(f"Invalid client ID: {client_id}")
        
        return self.client_states[client_id].distribution.copy()
    
    def get_drift_summary(self) -> Dict[str, any]:
        """get a summary of the current drift state"""
        domain_counts = [0] * self.num_domains
        drifting_clients = 0
        
        for state in self.client_states.values():
            # Count primary domains
            domain_counts[state.current] += 1
            
            # Count drifting clients
            if state.drift_speed:
                drifting_clients += 1
        
        return {
            "round": self.current_round,
            "domain_distribution": domain_counts,
            "drifting_clients": drifting_clients,
            "total_clients": self.num_clients
        }


# Convenience functions
def create_drift_controller(
    num_clients: int,
    num_domains: int,
    drift_config: Optional[DriftSet] = None,
    total_rounds: int = 100
) -> DriftController:
    """Create a drift controller with the specified configuration."""
    if drift_config:
        events = drift_config.to_events(total_rounds)
    else:
        events = []
    
    return DriftController(
        num_clients=num_clients,
        num_domains=num_domains,
        drift_events=events
    )