"""Self-play state, PFSP sampling, and robust AEG utilities."""

from __future__ import annotations

import copy
import random
from collections import OrderedDict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


class APFImitationPolicy(nn.Module):
    """Small bootstrap controller trained to imitate APF velocity directions."""

    def __init__(self, observation_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(int(observation_dim)),
            nn.Linear(int(observation_dim), int(hidden_dim)),
            nn.ELU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ELU(),
            nn.Linear(int(hidden_dim), 3),
            nn.Tanh(),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        action = self.network(observation)
        return action / action.norm(dim=-1, keepdim=True).clamp_min(1e-5)


def pfsp_probabilities(
    win_rates: Sequence[float], temperature: float = 1.0, epsilon: float = 1e-3
) -> np.ndarray:
    """Prioritize opponents whose empirical matchup is closest to 50 percent."""
    rates = np.asarray(win_rates, dtype=np.float64)
    if rates.ndim != 1 or rates.size == 0:
        raise ValueError("win_rates must be a non-empty 1-D sequence")
    rates = np.nan_to_num(rates, nan=0.5, posinf=1.0, neginf=0.0)
    closeness = np.maximum(1.0 - 2.0 * np.abs(np.clip(rates, 0.0, 1.0) - 0.5), 0.0)
    weights = np.power(closeness + float(epsilon), float(temperature))
    return weights / weights.sum()


class PayoffTable:
    def __init__(self) -> None:
        self._wins: Dict[Tuple[str, str], float] = {}
        self._games: Dict[Tuple[str, str], int] = {}

    def update(self, pursuer_id: str, evader_id: str, capture_rate: float, games: int = 1) -> None:
        key = (str(pursuer_id), str(evader_id))
        games = int(games)
        if games <= 0:
            return
        self._wins[key] = self._wins.get(key, 0.0) + float(capture_rate) * games
        self._games[key] = self._games.get(key, 0) + games

    def capture_rate(self, pursuer_id: str, evader_id: str, default: float = 0.5) -> float:
        key = (str(pursuer_id), str(evader_id))
        games = self._games.get(key, 0)
        return self._wins.get(key, float(default) * games) / games if games else float(default)

    def state_dict(self) -> Dict[str, object]:
        return {"wins": dict(self._wins), "games": dict(self._games)}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self._wins = dict(state.get("wins", {}))
        self._games = dict(state.get("games", {}))


def _cpu_clone(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if hasattr(value, "to_tensordict"):
        return value.to_tensordict().detach().cpu().clone()
    if isinstance(value, Mapping):
        return {key: _cpu_clone(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_clone(item) for item in value)
    if isinstance(value, list):
        return [_cpu_clone(item) for item in value]
    try:
        return copy.deepcopy(value)
    except TypeError:
        return value


def clone_policy_state(state: Mapping[str, object]) -> Dict[str, object]:
    """Detach a policy checkpoint so opponent loading cannot mutate the backup."""
    return _cpu_clone(state)


class HistoricalPolicyPool:
    """Bounded in-checkpoint policy pool with stable snapshot identifiers."""

    def __init__(self, role: str, max_size: int = 20, snapshot_interval: int = 20) -> None:
        self.role = str(role)
        self.max_size = int(max_size)
        self.snapshot_interval = int(snapshot_interval)
        self.role_updates = 0
        self.snapshots: "OrderedDict[str, Dict[str, object]]" = OrderedDict()

    def step(self, policy_state: Mapping[str, object]) -> Optional[str]:
        self.role_updates += 1
        if self.snapshot_interval <= 0 or self.role_updates % self.snapshot_interval:
            return None
        snapshot_id = "{}_{:08d}".format(self.role, self.role_updates)
        self.snapshots[snapshot_id] = _cpu_clone(policy_state)
        while len(self.snapshots) > self.max_size:
            self.snapshots.popitem(last=False)
        return snapshot_id

    def add_initial(self, policy_state: Mapping[str, object]) -> str:
        snapshot_id = "{}_initial".format(self.role)
        self.snapshots[snapshot_id] = _cpu_clone(policy_state)
        while len(self.snapshots) > self.max_size:
            self.snapshots.popitem(last=False)
        return snapshot_id

    def sample_id(
        self,
        payoff: PayoffTable,
        current_opponent_id: str,
        learner_role: str,
    ) -> Optional[str]:
        identifiers = list(self.snapshots.keys())
        if not identifiers:
            return None
        if learner_role == "pursuer":
            rates = [payoff.capture_rate(current_opponent_id, item) for item in identifiers]
        elif learner_role == "evader":
            rates = [payoff.capture_rate(item, current_opponent_id) for item in identifiers]
        else:
            raise ValueError("learner_role must be pursuer or evader")
        probabilities = pfsp_probabilities(rates)
        return str(np.random.choice(identifiers, p=probabilities))

    def get(self, snapshot_id: str) -> Dict[str, object]:
        return _cpu_clone(self.snapshots[snapshot_id])

    def state_dict(self) -> Dict[str, object]:
        return {
            "role": self.role,
            "max_size": self.max_size,
            "snapshot_interval": self.snapshot_interval,
            "role_updates": self.role_updates,
            "snapshots": _cpu_clone(self.snapshots),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self.role = str(state["role"])
        self.max_size = int(state["max_size"])
        self.snapshot_interval = int(state["snapshot_interval"])
        self.role_updates = int(state["role_updates"])
        self.snapshots = OrderedDict(
            (key, _cpu_clone(value)) for key, value in state["snapshots"].items()
        )


def robust_capture_score(capture_rates: Sequence[float]) -> float:
    rates = np.asarray(capture_rates, dtype=np.float64)
    if rates.ndim != 1 or rates.size == 0:
        raise ValueError("capture_rates must be a non-empty 1-D sequence")
    return float(0.5 * rates.mean() + 0.5 * rates.min())


def completed_episode_capture_rate(
    success: torch.Tensor, done: torch.Tensor
) -> Tuple[float, int]:
    """Compute payoff statistics only from episodes completed in this matchup."""
    success = success.squeeze(-1)
    done = done.squeeze(-1).bool()
    if success.shape != done.shape:
        raise ValueError("success and done tensors must have matching shapes")
    completed = success[done]
    if completed.numel() == 0:
        return 0.0, 0
    return float(completed.float().mean().item()), int(completed.numel())


class RobustAEGArchive:
    """Admission logic evaluated only against a frozen opponent reference set."""

    def __init__(
        self,
        lower: float = 0.2,
        upper: float = 0.8,
        local_ratio: float = 0.7,
        global_ratio: float = 0.3,
        max_size: int = 5000,
    ) -> None:
        self.lower = float(lower)
        self.upper = float(upper)
        self.local_ratio = float(local_ratio)
        self.global_ratio = float(global_ratio)
        if not np.isclose(self.local_ratio + self.global_ratio, 1.0):
            raise ValueError("robust AEG local and global ratios must sum to one")
        self.max_size = int(max_size)
        self.tasks: List[np.ndarray] = []
        self.scores: List[float] = []
        self.reference_ids: Tuple[str, ...] = tuple()
        self.evaluation_index = 0

    def begin_evaluation(self, reference_ids: Iterable[str]) -> None:
        reference_ids = tuple(str(item) for item in reference_ids)
        if len(reference_ids) < 2:
            raise ValueError("robust AEG requires a cross-opponent reference set")
        self.reference_ids = reference_ids

    def admit(self, tasks: np.ndarray, capture_matrix: np.ndarray) -> np.ndarray:
        tasks = np.asarray(tasks)
        rates = np.asarray(capture_matrix, dtype=np.float64)
        if rates.shape != (len(tasks), len(self.reference_ids)):
            raise ValueError("capture matrix does not match tasks/reference opponents")
        scores = 0.5 * rates.mean(axis=1) + 0.5 * rates.min(axis=1)
        active = (scores >= self.lower) & (scores <= self.upper)
        for task, score in zip(tasks[active], scores[active]):
            self.tasks.append(np.array(task, copy=True))
            self.scores.append(float(score))
        if len(self.tasks) > self.max_size:
            overflow = len(self.tasks) - self.max_size
            del self.tasks[:overflow]
            del self.scores[:overflow]
        self.evaluation_index += 1
        return active

    def state_dict(self) -> Dict[str, object]:
        return {
            "lower": self.lower,
            "upper": self.upper,
            "local_ratio": self.local_ratio,
            "global_ratio": self.global_ratio,
            "max_size": self.max_size,
            "tasks": np.asarray(self.tasks),
            "scores": np.asarray(self.scores),
            "reference_ids": self.reference_ids,
            "evaluation_index": self.evaluation_index,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self.lower = float(state["lower"])
        self.upper = float(state["upper"])
        self.local_ratio = float(state["local_ratio"])
        self.global_ratio = float(state["global_ratio"])
        self.max_size = int(state["max_size"])
        self.tasks = [np.array(item, copy=True) for item in state["tasks"]]
        self.scores = [float(item) for item in state["scores"]]
        self.reference_ids = tuple(state["reference_ids"])
        self.evaluation_index = int(state["evaluation_index"])


def rng_state_dict() -> Dict[str, object]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def load_rng_state_dict(state: Mapping[str, object]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class SelfPlayCheckpoint:
    """Single-file checkpoint including both roles, belief, curricula, and RNG."""

    VERSION = 1

    @classmethod
    def build(
        cls,
        pursuer_state: Mapping[str, object],
        evader_state: Mapping[str, object],
        belief_state: Mapping[str, object],
        belief_optimizer_state: Mapping[str, object],
        pursuer_pool: HistoricalPolicyPool,
        evader_pool: HistoricalPolicyPool,
        payoff: PayoffTable,
        aeg: RobustAEGArchive,
        replay_state: Optional[Mapping[str, object]] = None,
        counters: Optional[Mapping[str, int]] = None,
        extra: Optional[Mapping[str, object]] = None,
    ) -> Dict[str, object]:
        return {
            "version": cls.VERSION,
            "pursuer": _cpu_clone(pursuer_state),
            "evader": _cpu_clone(evader_state),
            "belief": _cpu_clone(belief_state),
            "belief_optimizer": _cpu_clone(belief_optimizer_state),
            "pursuer_pool": pursuer_pool.state_dict(),
            "evader_pool": evader_pool.state_dict(),
            "payoff": payoff.state_dict(),
            "aeg": aeg.state_dict(),
            "replay": _cpu_clone(replay_state) if replay_state is not None else None,
            "counters": dict(counters or {}),
            "extra": _cpu_clone(extra or {}),
            "rng": rng_state_dict(),
        }
