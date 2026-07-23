"""Probabilistic state-and-intent belief for partially observed pursuit.

The model deliberately predicts the evader's *current* hidden state and action.
It is not a future-trajectory predictor and has no dependency on OPEN's TP_net.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Deque, Dict, Iterable, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CVAEBelief(nn.Module):
    """Shared GRU-CVAE used independently by every homogeneous pursuer."""

    def __init__(
        self,
        history_input_dim: int,
        target_dim: int = 9,
        hidden_dim: int = 64,
        latent_dim: int = 16,
        num_particles: int = 8,
        min_logvar: float = -8.0,
        max_logvar: float = 4.0,
        particle_seed: int = 723,
        deterministic: bool = False,
    ) -> None:
        super().__init__()
        self.history_input_dim = int(history_input_dim)
        self.target_dim = int(target_dim)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.num_particles = int(num_particles)
        self.min_logvar = float(min_logvar)
        self.max_logvar = float(max_logvar)
        self.deterministic = bool(deterministic)

        self.history_encoder = nn.GRU(
            self.history_input_dim, self.hidden_dim, batch_first=True
        )
        self.posterior = nn.Sequential(
            nn.Linear(self.hidden_dim + self.target_dim, self.hidden_dim),
            nn.ELU(),
            nn.Linear(self.hidden_dim, 2 * self.latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.hidden_dim + self.latent_dim, self.hidden_dim),
            nn.ELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ELU(),
            nn.Linear(self.hidden_dim, 2 * self.target_dim),
        )

        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(particle_seed))
        particles = torch.randn(self.num_particles, self.latent_dim, generator=generator)
        self.register_buffer("fixed_particles", particles)

    @property
    def token_dim(self) -> int:
        return 2 * self.target_dim

    def encode_history(self, history: torch.Tensor) -> torch.Tensor:
        if history.shape[-2] <= 0:
            raise ValueError("belief history must contain at least one step")
        if history.shape[-1] != self.history_input_dim:
            raise ValueError(
                "expected history input dimension {}, got {}".format(
                    self.history_input_dim, history.shape[-1]
                )
            )
        leading_shape = history.shape[:-2]
        flat_history = history.reshape(-1, history.shape[-2], history.shape[-1])
        _, hidden = self.history_encoder(flat_history)
        return hidden[-1].reshape(*leading_shape, self.hidden_dim)

    def encode_posterior(
        self, encoded_history: torch.Tensor, target: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        posterior = self.posterior(torch.cat([encoded_history, target], dim=-1))
        mean, logvar = posterior.chunk(2, dim=-1)
        return mean, logvar.clamp(self.min_logvar, self.max_logvar)

    def decode(
        self, encoded_history: torch.Tensor, latent: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        decoded = self.decoder(torch.cat([encoded_history, latent], dim=-1))
        mean, logvar = decoded.chunk(2, dim=-1)
        return mean, logvar.clamp(self.min_logvar, self.max_logvar)

    def forward(
        self, history: torch.Tensor, target: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        encoded = self.encode_history(history)
        posterior_mean = None
        posterior_logvar = None
        if target is None:
            latent = torch.zeros(
                *encoded.shape[:-1], self.latent_dim,
                dtype=encoded.dtype,
                device=encoded.device,
            )
        else:
            posterior_mean, posterior_logvar = self.encode_posterior(encoded, target)
            std = torch.exp(0.5 * posterior_logvar)
            latent = posterior_mean + std * torch.randn_like(std)
        mean, logvar = self.decode(encoded, latent)
        return mean, logvar, posterior_mean, posterior_logvar

    def loss(
        self,
        history: torch.Tensor,
        target: torch.Tensor,
        update_step: int,
        kl_warmup_steps: int = 10_000,
        free_bits: float = 0.02,
        kl_weight: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        if self.deterministic:
            encoded = self.encode_history(history)
            latent = torch.zeros(
                *encoded.shape[:-1], self.latent_dim,
                dtype=encoded.dtype,
                device=encoded.device,
            )
            mean, _ = self.decode(encoded, latent)
            squared_error = (target - mean).square()
            mse = squared_error.sum(dim=-1).mean()
            zero = mse.new_zeros(())
            return {
                "loss": mse,
                "nll": 0.5 * (math.log(2.0 * math.pi) + squared_error).sum(dim=-1).mean(),
                "kl": zero,
                "kl_free": zero,
                "kl_weight": zero,
                "rmse": squared_error.mean().sqrt(),
            }

        mean, logvar, posterior_mean, posterior_logvar = self(history, target)
        inverse_variance = torch.exp(-logvar)
        nll_per_dim = 0.5 * (
            math.log(2.0 * math.pi) + logvar + (target - mean).square() * inverse_variance
        )
        nll = nll_per_dim.sum(dim=-1).mean()

        kl_per_dim = -0.5 * (
            1.0 + posterior_logvar - posterior_mean.square() - posterior_logvar.exp()
        )
        kl_raw = kl_per_dim.sum(dim=-1).mean()
        kl_free = kl_per_dim.clamp_min(float(free_bits)).sum(dim=-1).mean()
        if kl_warmup_steps <= 0:
            warmup = 1.0
        else:
            warmup = min(max(float(update_step) / float(kl_warmup_steps), 0.0), 1.0)
        total = nll + float(kl_weight) * warmup * kl_free
        return {
            "loss": total,
            "nll": nll,
            "kl": kl_raw,
            "kl_free": kl_free,
            "kl_weight": total.new_tensor(float(kl_weight) * warmup),
            "rmse": (target - mean).square().mean().sqrt(),
        }

    @torch.no_grad()
    def belief_tokens(self, history: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode the persisted latent bank without stochastic resampling."""
        encoded = self.encode_history(history)
        leading_shape = encoded.shape[:-1]
        if self.deterministic:
            latent = torch.zeros(
                *leading_shape,
                self.latent_dim,
                dtype=encoded.dtype,
                device=encoded.device,
            )
            mean, _ = self.decode(encoded, latent)
            summary = torch.cat([mean, torch.zeros_like(mean)], dim=-1).unsqueeze(-2)
            particles = summary.expand(
                *leading_shape, self.num_particles, self.token_dim
            )
            return particles, summary

        encoded_particles = encoded.unsqueeze(-2).expand(
            *leading_shape, self.num_particles, self.hidden_dim
        )
        latent = self.fixed_particles.to(encoded).expand(
            *leading_shape, self.num_particles, self.latent_dim
        )
        means, logvars = self.decode(encoded_particles, latent)
        particles = torch.cat([means, logvars], dim=-1)

        predictive_mean = means.mean(dim=-2)
        total_variance = (
            logvars.exp().mean(dim=-2)
            + means.var(dim=-2, unbiased=False)
        ).clamp_min(1e-8)
        summary = torch.cat([predictive_mean, total_variance.log()], dim=-1).unsqueeze(-2)
        return particles, summary


class BeliefHistory:
    """Vectorized fixed-length history with explicit per-environment reset."""

    def __init__(
        self,
        num_envs: int,
        num_agents: int,
        history_length: int,
        input_dim: int,
        device: torch.device,
    ) -> None:
        self.num_envs = int(num_envs)
        self.num_agents = int(num_agents)
        self.history_length = int(history_length)
        self.input_dim = int(input_dim)
        self.device = torch.device(device)
        self.data = torch.zeros(
            self.num_envs,
            self.num_agents,
            self.history_length,
            self.input_dim,
            device=self.device,
        )
        self.lengths = torch.zeros(
            self.num_envs, self.num_agents, dtype=torch.long, device=self.device
        )

    def reset(self, reset_mask: torch.Tensor) -> None:
        mask = reset_mask.to(device=self.device, dtype=torch.bool).reshape(self.num_envs)
        self.data[mask] = 0.0
        self.lengths[mask] = 0

    def append(self, feature: torch.Tensor, reset_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if reset_mask is not None:
            self.reset(reset_mask)
        expected = (self.num_envs, self.num_agents, self.input_dim)
        if tuple(feature.shape) != expected:
            raise ValueError("expected history feature {}, got {}".format(expected, tuple(feature.shape)))
        self.data = torch.roll(self.data, shifts=-1, dims=-2)
        self.data[..., -1, :] = feature.to(self.data)
        self.lengths.add_(1).clamp_(max=self.history_length)
        return self.data

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {"data": self.data.clone(), "lengths": self.lengths.clone()}

    def load_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        self.data.copy_(state["data"].to(self.data))
        self.lengths.copy_(state["lengths"].to(self.lengths))


class StratifiedBeliefReplay:
    """Replay balanced by opponent source and visibility, never model inputs."""

    SOURCES = ("apf", "random", "imitation", "current", "historical")

    def __init__(self, capacity_per_stratum: int = 25_000) -> None:
        self.capacity_per_stratum = int(capacity_per_stratum)
        self._storage: Dict[Tuple[str, bool], Deque[Tuple[torch.Tensor, torch.Tensor]]] = defaultdict(
            lambda: deque(maxlen=self.capacity_per_stratum)
        )

    def add(
        self,
        history: torch.Tensor,
        target: torch.Tensor,
        source: str,
        visible: torch.Tensor,
    ) -> None:
        source = str(source).lower()
        if source not in self.SOURCES:
            raise ValueError("unknown belief replay source: {}".format(source))
        flat_history = history.detach().cpu().reshape(-1, history.shape[-2], history.shape[-1])
        flat_target = target.detach().cpu().reshape(-1, target.shape[-1])
        flat_visible = visible.detach().cpu().reshape(-1).bool()
        if not (len(flat_history) == len(flat_target) == len(flat_visible)):
            raise ValueError("history, target, and visibility batch sizes differ")
        # A full Isaac rollout can contain millions of agent steps. Retain a
        # uniformly sampled, bounded contribution for each visibility stratum
        # instead of iterating over samples that the deque would immediately drop.
        for is_visible in (False, True):
            indices = (flat_visible == is_visible).nonzero().squeeze(-1)
            if len(indices) > self.capacity_per_stratum:
                permutation = torch.randperm(len(indices))[: self.capacity_per_stratum]
                indices = indices[permutation]
            values = self._storage[(source, is_visible)]
            for index in indices.tolist():
                values.append((flat_history[index].clone(), flat_target[index].clone()))

    def sample(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        strata = [key for key, values in self._storage.items() if len(values)]
        if not strata:
            raise RuntimeError("cannot sample an empty belief replay")
        samples = []
        offset = int(torch.randint(len(strata), (1,)).item())
        for sample_index in range(int(batch_size)):
            key = strata[(sample_index + offset) % len(strata)]
            values = self._storage[key]
            item_index = int(torch.randint(len(values), (1,)).item())
            samples.append(values[item_index])
        histories, targets = zip(*samples)
        return torch.stack(histories).to(device), torch.stack(targets).to(device)

    def __len__(self) -> int:
        return sum(len(values) for values in self._storage.values())

    def state_dict(self) -> Dict[str, object]:
        return {
            "capacity_per_stratum": self.capacity_per_stratum,
            "storage": {key: list(values) for key, values in self._storage.items()},
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self.capacity_per_stratum = int(state["capacity_per_stratum"])
        self._storage.clear()
        for key, values in state["storage"].items():
            self._storage[key] = deque(values, maxlen=self.capacity_per_stratum)


def local_observation_feature(observation, previous_action: torch.Tensor) -> torch.Tensor:
    """Flatten only deployable local fields and append detect flag/last action."""
    fields = []
    feature_prefix = tuple(previous_action.shape[:-1])
    for key in ("state_self", "state_others", "cylinders"):
        if key in observation.keys():
            value = observation[key]
            if tuple(value.shape[: len(feature_prefix)]) != feature_prefix:
                raise ValueError(
                    "observation field {} does not match action prefix {}".format(
                        key, feature_prefix
                    )
                )
            fields.append(value.reshape(*feature_prefix, -1))
    if not fields:
        raise KeyError("no local pursuer observation fields found")
    state_self = observation["state_self"]
    detected = (state_self[..., :3] > -4.5).all(dim=-1).float()
    return torch.cat(fields + [detected, previous_action], dim=-1)


def history_input_dim(observation_spec, action_dim: int) -> int:
    """Infer the GRU input size while excluding generated belief tokens."""
    dimension = int(action_dim) + 1
    batch_dims = len(observation_spec.shape)
    for key in ("state_self", "state_others", "cylinders"):
        if key in observation_spec.keys():
            local_shape = observation_spec[key].shape[batch_dims:]
            dimension += int(local_shape.numel())
    return dimension


@torch.no_grad()
def belief_diagnostics(
    summary: torch.Tensor,
    target: torch.Tensor,
    coverage_levels: Tuple[float, ...] = (0.5, 0.9, 0.95),
) -> Dict[str, torch.Tensor]:
    """State/intent accuracy and diagonal-Gaussian calibration metrics."""
    summary = summary.squeeze(-2)
    target_dim = target.shape[-1]
    mean = summary[..., :target_dim]
    logvar = summary[..., target_dim:]
    variance = logvar.exp().clamp_min(1e-8)
    error = target - mean
    metrics = {
        "position_rmse": error[..., :3].square().mean().sqrt(),
        "velocity_rmse": error[..., 3:6].square().mean().sqrt(),
        "nll": (0.5 * (
            math.log(2.0 * math.pi) + logvar + error.square() / variance
        )).sum(dim=-1).mean(),
    }
    if target_dim >= 9:
        predicted_action = mean[..., 6:9]
        target_action = target[..., 6:9]
        cosine = F.cosine_similarity(predicted_action, target_action, dim=-1, eps=1e-6)
        cosine = torch.where(cosine > 1.0 - 1e-6, torch.ones_like(cosine), cosine)
        valid_action = target_action.norm(dim=-1) > 1e-5
    else:
        valid_action = target.new_zeros(target.shape[:-1], dtype=torch.bool)
        cosine = target.new_zeros(target.shape[:-1])
    if valid_action.any():
        metrics["action_angle_deg"] = torch.rad2deg(
            cosine[valid_action].clamp(-1.0, 1.0).acos()
        ).mean()
    else:
        metrics["action_angle_deg"] = target.new_tensor(0.0)

    standard_error = error.abs() / variance.sqrt()
    calibration_errors = []
    normal = torch.distributions.Normal(target.new_tensor(0.0), target.new_tensor(1.0))
    for level in coverage_levels:
        quantile = normal.icdf(target.new_tensor((1.0 + float(level)) / 2.0))
        empirical = (standard_error <= quantile).float().mean()
        metrics["coverage_{:02d}".format(int(round(100 * level)))] = empirical
        calibration_errors.append((empirical - float(level)).abs())
    metrics["calibration_error"] = torch.stack(calibration_errors).mean()
    return metrics


class BeliefAugmentedPolicy:
    """Freeze belief within rollouts and materialize tokens before MAPPO acts."""

    def __init__(
        self,
        belief: CVAEBelief,
        pursuer_policy,
        num_envs: int,
        num_agents: int,
        action_dim: int,
        history_length: int = 10,
        evader_policy=None,
        imitation_policy=None,
        representation: str = "particles",
        policy_input: bool = True,
        device: torch.device = "cuda",
    ) -> None:
        self.belief = belief
        self.pursuer_policy = pursuer_policy
        self.evader_policy = evader_policy
        self.imitation_policy = imitation_policy
        self.representation = str(representation).lower()
        self.policy_input = bool(policy_input)
        if self.representation not in ("particles", "moments"):
            raise ValueError("belief representation must be particles or moments")
        self.num_envs = int(num_envs)
        self.num_agents = int(num_agents)
        self.action_dim = int(action_dim)
        self.device = torch.device(device)
        self.history = BeliefHistory(
            num_envs=self.num_envs,
            num_agents=self.num_agents,
            history_length=history_length,
            input_dim=self.belief.history_input_dim,
            device=self.device,
        )
        self.previous_action = torch.zeros(
            self.num_envs, self.num_agents, self.action_dim, device=self.device
        )
        self.evader_mode = "mappo"

    def _policy_tokens(
        self, particles: torch.Tensor, summary: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return only the belief entities enabled by the selected ablation."""
        if not self.policy_input:
            return None, None
        if self.representation == "moments":
            return None, summary
        return particles, summary

    def _write_policy_tokens(self, observation, state, particles, summary) -> None:
        """Write tokens that are physically present in the actor/critic interface."""
        policy_particles, policy_summary = self._policy_tokens(particles, summary)
        if policy_particles is not None:
            observation["belief_particles"] = policy_particles
            if state is not None:
                state["belief_particles"] = policy_particles.reshape(
                    *policy_particles.shape[:-3],
                    policy_particles.shape[-3] * policy_particles.shape[-2],
                    policy_particles.shape[-1],
                )
        if policy_summary is not None:
            observation["belief_summary"] = policy_summary
            if state is not None:
                state["belief_summary"] = policy_summary.squeeze(-2)

    @torch.no_grad()
    def materialize_next_tokens(self, tensordict) -> None:
        """Freeze the belief input used to bootstrap PPO at every transition.

        The environment owns the raw next observation and therefore cannot know
        the policy's history.  Before updating the CVAE, this method derives
        ``h_{t+1}`` from the stored ``h_t``, observation and executed pursuer
        action, then writes the matching fixed-particle tokens into ``next``.
        Thus the final non-terminal GAE bootstrap uses exactly the feature
        interface on which the policy acted during collection.
        """
        history = tensordict.get(("belief", "history"), None)
        next_observation = tensordict.get(("next", "agents", "observation"), None)
        action = tensordict.get(("agents", "action"), None)
        if history is None or next_observation is None or action is None:
            raise KeyError("rollout lacks belief history, next observation, or pursuer action")

        next_feature = local_observation_feature(next_observation, action)
        if tuple(next_feature.shape) != tuple(history.shape[:-2]) + (history.shape[-1],):
            raise ValueError("next belief feature and stored history are incompatible")
        next_history = torch.roll(history, shifts=-1, dims=-2).clone()
        next_history[..., -1, :] = next_feature

        done = tensordict.get(("next", "done"), None)
        if done is not None:
            done_mask = done.squeeze(-1).bool()
            if tuple(done_mask.shape) != tuple(next_history.shape[:-3]):
                raise ValueError("next done mask and stored belief history are incompatible")
            # Bootstrap values are masked at terminals.  Zeroing terminal
            # histories makes their stored diagnostics unambiguously non-policy
            # data and prevents accidental reuse in a future update.
            next_history[done_mask] = 0.0

        self.belief.eval()
        particles, summary = self.belief.belief_tokens(next_history)
        next_state = tensordict.get(("next", "agents", "state"), None)
        self._write_policy_tokens(next_observation, next_state, particles, summary)
        tensordict.set(("next", "belief", "history"), next_history)
        tensordict.set(("next", "belief", "particles"), particles)
        tensordict.set(("next", "belief", "summary"), summary)

    @torch.no_grad()
    def __call__(self, tensordict, deterministic: bool = False):
        is_init = tensordict.get("is_init", None)
        if is_init is None:
            reset = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            reset = is_init.reshape(self.num_envs, -1).any(dim=-1)
            self.previous_action[reset] = 0.0

        observation = tensordict[("agents", "observation")]
        feature = local_observation_feature(observation, self.previous_action)
        history = self.history.append(feature, reset_mask=reset)
        self.belief.eval()
        particles, summary = self.belief.belief_tokens(history)
        state = tensordict.get(("agents", "state"), None)
        self._write_policy_tokens(observation, state, particles, summary)

        # Stored once at collection time. PPO subsequently reuses these exact
        # tokens and never calls the CVAE while computing policy ratios.
        tensordict.set(("belief", "history"), history.clone())
        tensordict.set(("belief", "particles"), particles.clone())
        tensordict.set(("belief", "summary"), summary.clone())

        tensordict = self.pursuer_policy(tensordict, deterministic=deterministic)
        self.previous_action.copy_(tensordict[("agents", "action")].detach())
        if self.evader_policy is not None:
            if self.evader_mode == "apf":
                action_spec = self.evader_policy.agent_spec.action_spec
                tensordict[("evader", "action")] = action_spec.zero()
            elif self.evader_mode == "random":
                action_spec = self.evader_policy.agent_spec.action_spec
                tensordict[("evader", "action")] = torch.empty_like(
                    action_spec.zero()
                ).uniform_(-1.0, 1.0)
            elif self.evader_mode == "imitation":
                if self.imitation_policy is None:
                    raise RuntimeError("imitation mode requested without an imitation policy")
                evader_observation = tensordict[("evader", "observation")]
                tensordict[("evader", "action")] = self.imitation_policy(
                    evader_observation
                )
            else:
                tensordict = self.evader_policy(tensordict, deterministic=deterministic)
        return tensordict

    def state_dict(self) -> Dict[str, object]:
        return {
            "history": self.history.state_dict(),
            "previous_action": self.previous_action.clone(),
            "evader_mode": self.evader_mode,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self.history.load_state_dict(state["history"])
        self.previous_action.copy_(state["previous_action"].to(self.previous_action))
        self.evader_mode = str(state.get("evader_mode", "mappo"))
