"""Shared learned-evader utilities for the pursuit-evasion environments.

The original OPEN task only exposes an APF-controlled target.  This module
keeps that path intact while giving the two HideAndSeek variants the same
learned-evader, belief-supervision, and zero-sum bookkeeping semantics.
"""

from __future__ import annotations

from typing import Tuple

import torch


def configure_extensions(env, cfg) -> None:
    """Populate extension settings before ``IsaacEnv.__init__`` builds specs."""
    evader_cfg = cfg.get("evader", {})
    self_play_cfg = cfg.get("self_play", {})
    belief_cfg = cfg.get("belief", {})

    env._evader_policy = str(evader_cfg.get("policy", "apf")).lower()
    env._learned_evader = env._evader_policy == "mappo"
    env._self_play_enabled = bool(self_play_cfg.get("enabled", False)) and env._learned_evader
    env._terminate_on_capture = bool(evader_cfg.get("terminate_on_capture", True))
    env._evader_action_dim = int(evader_cfg.get("action_dim", 3))
    env._evader_action_clip = float(evader_cfg.get("action_clip", 1.0))
    env._invalid_evader_terminal_reward = float(
        evader_cfg.get(
            "invalid_terminal_reward", cfg.task.get("catch_reward_coef", 1.0)
        )
    )
    env._evader_speed_cfg = evader_cfg.get("speed", None)
    env._rollout_evader_policy = env._evader_policy
    env._defer_aeg_updates = bool(self_play_cfg.get("robust_aeg", False))
    env._evaluation_tasks = None
    env._current_tasks = None
    default_evader_obs_dim = (
        6
        + 3 * int(cfg.task.num_agents)
        + 3 * int(cfg.task.cylinder.obs_max_cylinder)
        + 2
    )
    env._evader_obs_dim = int(evader_cfg.get("observation_dim", default_evader_obs_dim))

    env._belief_enabled = bool(belief_cfg.get("enabled", False))
    env._belief_policy_input = bool(belief_cfg.get("policy_input", True))
    env._belief_representation = str(belief_cfg.get("representation", "particles")).lower()
    env._belief_num_particles = int(belief_cfg.get("num_particles", 8))
    env._belief_target_dim = int(belief_cfg.get("target_dim", 9))
    env._belief_token_dim = 2 * env._belief_target_dim
    algo_cfg = cfg.get("algo", cfg.get("pursuer_algo", {}))
    env._use_tp_net_cfg = bool(algo_cfg.get("use_TP_net", False))
    if env._belief_enabled and env._belief_target_dim not in (6, 9):
        raise ValueError("belief_target must contain state (6-D) or state and intent (9-D)")
    if env._belief_representation not in ("particles", "moments"):
        raise ValueError("belief.representation must be particles or moments")
    if env._learned_evader and env._evader_action_dim != 3:
        raise ValueError("the learned evader action must be a 3-D velocity direction")
    if env._invalid_evader_terminal_reward < 0.0:
        raise ValueError("invalid_terminal_reward must be non-negative")

    # These flags control the *network interface*, not belief supervision.
    # A no-belief or moments ablation must remove the corresponding entities
    # from the attention encoder rather than feed learned constant zero tokens.
    env._belief_uses_summary = env._belief_enabled and env._belief_policy_input
    env._belief_uses_particles = (
        env._belief_uses_summary and env._belief_representation == "particles"
    )


def action_to_direction(env, action: torch.Tensor) -> torch.Tensor:
    """Clip a learned evader action and project it onto a 3-D unit direction."""
    action = torch.nan_to_num(action.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if env._evader_action_clip > 0:
        action = action.clamp(-env._evader_action_clip, env._evader_action_clip)
    direction = torch.zeros(
        env.num_envs,
        1,
        3,
        dtype=action.dtype,
        device=action.device,
    )
    width = min(action.shape[-1], direction.shape[-1])
    direction[..., :width] = action[..., :width]
    norm = direction.norm(dim=-1, keepdim=True)
    return torch.where(norm > 1e-5, direction / norm.clamp_min(1e-5), torch.zeros_like(direction))


def zero_sum_team_rewards(open_reward: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean OPEN's individual rewards and broadcast an exact zero-sum payoff."""
    team_reward = open_reward.mean(dim=-1, keepdim=True)
    pursuer_reward = team_reward.expand_as(open_reward)
    evader_reward = -team_reward.unsqueeze(-1)
    return pursuer_reward, evader_reward


def apply_invalid_evader_terminal_reward(
    pursuer_reward: torch.Tensor,
    invalid: torch.Tensor,
    terminal_reward: float,
) -> torch.Tensor:
    """Give an illegal evader exit a symmetric terminal game payoff.

    The returned team reward is subsequently transformed by
    :func:`zero_sum_team_rewards`, so every pursuer receives the same positive
    terminal payoff and the evader receives its exact negative.
    """
    if float(terminal_reward) < 0.0:
        raise ValueError("terminal_reward must be non-negative")
    invalid = invalid.to(device=pursuer_reward.device, dtype=pursuer_reward.dtype)
    while invalid.ndim < pursuer_reward.ndim:
        invalid = invalid.unsqueeze(-1)
    return pursuer_reward + invalid * float(terminal_reward)


def selfplay_done(
    timeout: torch.Tensor,
    capture: torch.Tensor,
    invalid: torch.Tensor,
    terminate_on_capture: bool = True,
) -> torch.Tensor:
    capture_done = capture if terminate_on_capture else torch.zeros_like(timeout)
    return timeout.bool() | capture_done.bool() | invalid.bool()


def build_evader_observation(
    env,
    drone_pos: torch.Tensor,
    target_pos: torch.Tensor,
    target_vel: torch.Tensor,
    cylinders_pos: torch.Tensor,
    blocked: torch.Tensor,
) -> torch.Tensor:
    """Build a partial observation matching the target's APF visibility model."""
    target_to_drone = drone_pos - target_pos
    visible = (
        target_to_drone.norm(dim=-1) < env.target_detect_radius
    ) & (~blocked)
    masked_drones = target_to_drone.clone()
    masked_drones.masked_fill_(~visible.unsqueeze(-1), env.mask_value)

    target_to_cylinders = cylinders_pos - target_pos
    active_cylinders = cylinders_pos[..., 2] >= 0.0
    cylinder_distance = target_to_cylinders.norm(dim=-1)
    cylinder_distance = cylinder_distance.masked_fill(~active_cylinders, float("inf"))
    count = min(env.obs_max_cylinder, target_to_cylinders.shape[1])
    nearest = cylinder_distance.topk(count, largest=False).indices
    nearest_cylinders = target_to_cylinders.gather(
        1, nearest.unsqueeze(-1).expand(-1, -1, target_to_cylinders.shape[-1])
    )
    nearest_active = active_cylinders.gather(1, nearest)
    nearest_cylinders.masked_fill_(~nearest_active.unsqueeze(-1), env.mask_value)

    time_progress = (env.progress_buf / env.max_episode_length).unsqueeze(-1)
    boundary_margin = 1.0 - target_pos[..., :2].norm(dim=-1, keepdim=True) / max(
        float(env.arena_size), 1e-5
    )
    max_speed = max(float(env.v_prey), float(env.cfg.task.v_drone), 1e-5)
    feature = torch.cat(
        [
            target_pos.squeeze(1) / torch.tensor(
                [env.arena_size, env.arena_size, env.max_height],
                dtype=target_pos.dtype,
                device=target_pos.device,
            ),
            target_vel[..., :3].squeeze(1) / max_speed,
            masked_drones.reshape(env.num_envs, -1) / env.arena_size,
            nearest_cylinders.reshape(env.num_envs, -1) / env.arena_size,
            time_progress,
            boundary_margin,
        ],
        dim=-1,
    )
    if env._evader_obs_dim <= 0:
        env._evader_obs_dim = feature.shape[-1]
    if feature.shape[-1] < env._evader_obs_dim:
        feature = torch.nn.functional.pad(feature, (0, env._evader_obs_dim - feature.shape[-1]))
    elif feature.shape[-1] > env._evader_obs_dim:
        feature = feature[..., : env._evader_obs_dim]
    return feature.unsqueeze(1)


def belief_target(
    env,
    drone_pos: torch.Tensor,
    drone_vel: torch.Tensor,
    target_pos: torch.Tensor,
    target_vel: torch.Tensor,
    evader_action: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return normalized state-and-intent labels and the per-pursuer visibility."""
    position_scale = torch.tensor(
        [env.arena_size, env.arena_size, env.max_height],
        dtype=drone_pos.dtype,
        device=drone_pos.device,
    )
    max_speed = max(float(env.v_prey), float(env.cfg.task.v_drone), 1e-5)
    target_relative_position = (target_pos - drone_pos) / position_scale
    target_relative_velocity = (target_vel[..., :3] - drone_vel[..., :3]) / max_speed
    action = evader_action.expand(-1, env.num_agents, -1)
    target = torch.cat([target_relative_position, target_relative_velocity, action], dim=-1)
    target = target[..., : env._belief_target_dim]
    if hasattr(env, "broadcast_detect"):
        visible = env.broadcast_detect.expand(-1, env.num_agents)
    else:
        visible = (
            (target_pos - drone_pos).norm(dim=-1) < env.drone_detect_radius
        ) & (~env.blocked)
    visible = visible.unsqueeze(-1).float()
    return target, visible


def evader_invalid(
    env,
    target_pos: torch.Tensor,
    cylinders_pos: torch.Tensor,
    target_vel: torch.Tensor = None,
) -> torch.Tensor:
    """Detect escapes from the valid arena or target-obstacle penetration."""
    radial_outside = target_pos[..., :2].square().sum(dim=-1).sqrt() > env.arena_size
    height_invalid = (target_pos[..., 2] < 0.0) | (target_pos[..., 2] > env.max_height)
    target_to_cylinders = (target_pos[..., :2] - cylinders_pos[..., :2]).norm(dim=-1)
    active = cylinders_pos[..., 2] >= 0.0
    within_height = (target_pos[..., 2] >= 0.0) & (target_pos[..., 2] <= env.cylinder_height)
    obstacle_overlap = (
        (target_to_cylinders < (env.cylinder_size + env.collision_radius))
        & active
        & within_height
    ).any(dim=-1)
    nonfinite = ~torch.isfinite(target_pos).reshape(target_pos.shape[0], -1).all(dim=-1)
    if target_vel is not None:
        nonfinite = nonfinite | (
            ~torch.isfinite(target_vel).reshape(target_vel.shape[0], -1).all(dim=-1)
        )
    return nonfinite | (
        radial_outside.squeeze(-1)
        | height_invalid.squeeze(-1)
        | obstacle_overlap
    )
