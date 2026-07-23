"""Alternating MAPPO self-play with CVAE belief and robust AEG."""

import logging
import os
import random
from typing import Dict, Optional, Tuple

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from omni_drones import CONFIG_PATH, init_simulation_app


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_env(cfg, base_env):
    transforms = [InitTracker()]
    action_transform = cfg.task.get("action_transform", None)
    if action_transform and action_transform.startswith("multidiscrete"):
        transforms.append(FromMultiDiscreteAction(int(action_transform.split(":")[1])))
    elif action_transform and action_transform.startswith("discrete"):
        transforms.append(FromDiscreteAction(int(action_transform.split(":")[1])))
    elif action_transform == "PIDrate":
        from omni_drones.controllers import PIDRateController as Controller

        controller = Controller(cfg.sim.dt, 9.81, base_env.drone.params).to(base_env.device)
        transforms.append(PIDRateController(controller))
    elif action_transform not in (None, "none", "None"):
        raise NotImplementedError(
            "self-play currently supports PIDrate, discrete, or native actions; got {}".format(
                action_transform
            )
        )
    return TransformedEnv(base_env, Compose(*transforms)).train()


def rollout_capture_stats(data) -> Tuple[float, int]:
    success = data.get(("next", "stats", "success"), None)
    done = data.get(("next", "done"), None)
    if success is None or done is None:
        return 0.0, 0
    return completed_episode_capture_rate(success, done)


def reset_collector_state(collector, env, base_env) -> None:
    """Start each sampled opponent matchup from fresh episodes."""
    collector._tensordict = env.reset()
    collector._tensordict.set(
        ("collector", "traj_ids"),
        torch.arange(base_env.num_envs, device=base_env.device),
    )


def prepare_rollout(
    rollout,
    cfg,
    bootstrap_end,
    evader_br_end,
    joint_policy,
    base_env,
    pursuer,
    evader,
    pursuer_pool,
    evader_pool,
    payoff,
):
    match = {
        "learner": "pursuer",
        "source": "current",
        "opponent_id": "evader_current",
        "restore_state": None,
    }
    if rollout < bootstrap_end:
        modes = [str(mode).lower() for mode in cfg.self_play.bootstrap_modes]
        if not modes or any(mode not in ("apf", "random", "imitation") for mode in modes):
            raise ValueError("bootstrap_modes must contain apf, random, or imitation")
        mode = modes[rollout % len(modes)]
        joint_policy.evader_mode = mode
        base_env._rollout_evader_policy = "apf" if mode == "apf" else "mappo"
        match["source"] = mode
        return match
    if rollout < evader_br_end:
        joint_policy.evader_mode = "mappo"
        base_env._rollout_evader_policy = "mappo"
        match["learner"] = "evader"
        match["opponent_id"] = "pursuer_current"
        return match

    learner = "pursuer" if (rollout - evader_br_end) % 2 == 0 else "evader"
    match["learner"] = learner
    joint_policy.evader_mode = "mappo"
    base_env._rollout_evader_policy = "mappo"
    if learner == "pursuer" and np.random.rand() < float(cfg.self_play.apf_mixture):
        joint_policy.evader_mode = "apf"
        base_env._rollout_evader_policy = "apf"
        match["opponent_id"] = "apf"
        match["source"] = "apf"
    elif learner == "pursuer" and np.random.rand() < float(
        cfg.self_play.historical_opponent_probability
    ):
        snapshot_id = evader_pool.sample_id(payoff, "pursuer_current", "pursuer")
        if snapshot_id is not None:
            match["restore_state"] = clone_policy_state(evader.state_dict())
            evader.load_state_dict(evader_pool.get(snapshot_id))
            match["opponent_id"] = snapshot_id
            match["source"] = "historical"
    elif learner == "evader" and np.random.rand() < float(
        cfg.self_play.historical_opponent_probability
    ):
        snapshot_id = pursuer_pool.sample_id(payoff, "evader_current", "evader")
        if snapshot_id is not None:
            match["restore_state"] = clone_policy_state(pursuer.state_dict())
            pursuer.load_state_dict(pursuer_pool.get(snapshot_id))
            match["opponent_id"] = snapshot_id
    return match


def add_belief_rollout(replay, data, source: str) -> int:
    history = data.get(("belief", "history"), None)
    target = data.get(("info", "belief_target"), None)
    visible = data.get(("info", "belief_visible"), None)
    if history is None or target is None or visible is None:
        history = data.get(("next", "belief", "history"), None)
        target = data.get(("next", "info", "belief_target"), None)
        visible = data.get(("next", "info", "belief_visible"), None)
    if history is None or target is None or visible is None:
        raise KeyError("rollout does not contain belief history/targets")
    replay.add(history, target, source=source, visible=visible)
    return int(history.shape[0] * history.shape[1] * history.shape[2])


def train_belief(belief, optimizer, replay, cfg, update_step: int) -> Tuple[Dict[str, float], int]:
    metrics = []
    if len(replay) < int(cfg.batch_size):
        return {}, update_step
    belief.train()
    for _ in range(int(cfg.updates_per_rollout)):
        history, target = replay.sample(int(cfg.batch_size), next(belief.parameters()).device)
        losses = belief.loss(
            history,
            target,
            update_step=update_step,
            kl_warmup_steps=int(cfg.kl_warmup_steps),
            free_bits=float(cfg.free_bits),
            kl_weight=float(cfg.kl_weight),
        )
        optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(belief.parameters(), 10.0)
        optimizer.step()
        metrics.append({key: float(value.detach().item()) for key, value in losses.items()})
        update_step += 1
    belief.eval()
    output = {
        "belief/{}".format(key): float(np.mean([item[key] for item in metrics]))
        for key in metrics[0]
    }
    with torch.no_grad():
        _, summary = belief.belief_tokens(history)
        diagnostics = belief_diagnostics(summary, target)
    output.update(
        {"belief/{}".format(key): float(value.item()) for key, value in diagnostics.items()}
    )
    return output, update_step


def train_imitation(policy, optimizer, data, cfg) -> Dict[str, float]:
    observation = data.get(("evader", "observation"), None)
    # APF chooses the transition action from the current observation; the
    # environment exposes that direction in the following step's info.
    target = data.get(("next", "info", "evader_action"), None)
    if target is None:
        target = data.get(("info", "evader_action"), None)
    if observation is None or target is None:
        return {}
    observation = observation.reshape(-1, observation.shape[-1])
    target = target.reshape(-1, target.shape[-1])
    losses = []
    batch_size = min(int(cfg.batch_size), len(observation))
    for _ in range(int(cfg.updates_per_apf_rollout)):
        indices = torch.randint(len(observation), (batch_size,), device=observation.device)
        prediction = policy(observation[indices])
        loss = (prediction - target[indices]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().item()))
    return {"imitation/loss": float(np.mean(losses))}


def aeg_generator_state(base_env) -> Dict[str, object]:
    generator = base_env.gen_buffer
    return {
        "history_buffer": np.array(generator._history_buffer, copy=True),
        "state_buffer": np.array(generator._state_buffer, copy=True),
        "weight_buffer": np.array(generator._weight_buffer, copy=True),
        "ratio_unif": float(base_env.ratio_unif),
        "update_iter": int(base_env.update_iter),
    }


def load_aeg_generator_state(base_env, state) -> None:
    generator = base_env.gen_buffer
    generator._history_buffer = np.array(state["history_buffer"], copy=True)
    generator._state_buffer = np.array(state["state_buffer"], copy=True)
    generator._weight_buffer = np.array(state["weight_buffer"], copy=True)
    base_env.ratio_unif = float(state["ratio_unif"])
    base_env.update_iter = int(state["update_iter"])


@torch.no_grad()
def robust_aeg_boundary(
    env,
    base_env,
    joint_policy,
    evader_policy,
    evader_pool,
    archive,
    historical_count: int,
) -> Dict[str, float]:
    all_historical_ids = list(evader_pool.snapshots.keys())
    if len(all_historical_ids) < int(historical_count) or not hasattr(base_env, "all_tasks"):
        return {}
    historical_indices = np.linspace(
        0, len(all_historical_ids) - 1, int(historical_count), dtype=np.int64
    )
    historical_ids = [all_historical_ids[index] for index in historical_indices]
    tasks = np.array(base_env.all_tasks, copy=True)
    references = ["apf", "evader_current"] + historical_ids
    archive.begin_evaluation(references)
    current_state = clone_policy_state(evader_policy.state_dict())
    captures = []
    base_env.set_evaluation_tasks(tasks)
    try:
        for reference in references:
            if reference == "apf":
                joint_policy.evader_mode = "apf"
                base_env._rollout_evader_policy = "apf"
            else:
                joint_policy.evader_mode = "mappo"
                base_env._rollout_evader_policy = "mappo"
                if reference == "evader_current":
                    evader_policy.load_state_dict(current_state)
                else:
                    evader_policy.load_state_dict(evader_pool.get(reference))
            trajectories = env.rollout(
                max_steps=base_env.max_episode_length,
                policy=lambda td: joint_policy(td, deterministic=True),
                auto_reset=True,
                break_when_any_done=False,
                return_contiguous=True,
            )
            success = trajectories[("next", "stats", "success")]
            done = trajectories[("next", "done")].squeeze(-1)
            first_done = done.long().argmax(dim=1)
            first_done = torch.where(
                done.any(dim=1),
                first_done,
                torch.full_like(first_done, done.shape[1] - 1),
            )
            evaluated_success = success.gather(
                1, first_done[:, None, None]
            ).squeeze(1).squeeze(-1)
            captures.append(evaluated_success.cpu().numpy())
    finally:
        evader_policy.load_state_dict(current_state)
        joint_policy.evader_mode = "mappo"
        base_env._rollout_evader_policy = "mappo"
        base_env.clear_evaluation_tasks()
    capture_matrix = np.stack(captures, axis=1)
    active = archive.admit(tasks, capture_matrix)
    if active.any():
        base_env.gen_buffer.insert_history(tasks[active])
    return {
        "aeg/candidates": float(len(tasks)),
        "aeg/admitted": float(active.sum()),
        "aeg/robust_score": float(
            (0.5 * capture_matrix.mean(axis=1) + 0.5 * capture_matrix.min(axis=1)).mean()
        ),
    }


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="selfplay")
def main(cfg) -> None:
    OmegaConf.register_new_resolver("eval", eval)
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    set_seed(int(cfg.seed))
    simulation_app = init_simulation_app(cfg)

    global APFImitationPolicy, BeliefAugmentedPolicy, CVAEBelief
    global HistoricalPolicyPool, MAPPOPolicy, PayoffTable, RobustAEGArchive
    global SelfPlayCheckpoint, StratifiedBeliefReplay, history_input_dim
    global belief_diagnostics
    global clone_policy_state
    global completed_episode_capture_rate
    global load_rng_state_dict, SyncDataCollector, Compose, InitTracker
    global TransformedEnv, FromDiscreteAction, FromMultiDiscreteAction
    global PIDRateController
    from torchrl.envs.transforms import Compose, InitTracker, TransformedEnv
    from omni_drones.learning import (
        APFImitationPolicy,
        BeliefAugmentedPolicy,
        CVAEBelief,
        HistoricalPolicyPool,
        MAPPOPolicy,
        PayoffTable,
        RobustAEGArchive,
        SelfPlayCheckpoint,
        StratifiedBeliefReplay,
        belief_diagnostics,
        clone_policy_state,
        completed_episode_capture_rate,
        history_input_dim,
    )
    from omni_drones.learning.selfplay import load_rng_state_dict
    from omni_drones.utils.torchrl import SyncDataCollector
    from omni_drones.utils.torchrl.transforms import (
        FromDiscreteAction,
        FromMultiDiscreteAction,
        PIDRateController,
    )
    from omni_drones.utils.wandb import init_wandb

    run = init_wandb(cfg)

    from omni_drones.envs.isaac_env import IsaacEnv

    base_env = IsaacEnv.REGISTRY[cfg.task.name](cfg, headless=cfg.headless)
    if base_env.TP is not None:
        raise RuntimeError("the CVAE self-play path must not instantiate TP_net")
    env = make_env(cfg, base_env)
    env.set_seed(int(cfg.seed))

    pursuer_spec = env.agent_spec["drone"]
    evader_spec = env.agent_spec["evader"]
    pursuer = MAPPOPolicy(cfg.pursuer_algo, pursuer_spec, device=cfg.sim.device, TP_net=None)
    evader = MAPPOPolicy(cfg.evader_algo, evader_spec, device=cfg.sim.device, TP_net=None)
    input_dim = history_input_dim(
        pursuer_spec.observation_spec, pursuer_spec.action_spec.shape[-1]
    )
    belief = CVAEBelief(
        history_input_dim=input_dim,
        target_dim=int(cfg.belief.target_dim),
        hidden_dim=int(cfg.belief.hidden_dim),
        latent_dim=int(cfg.belief.latent_dim),
        num_particles=int(cfg.belief.num_particles),
        particle_seed=int(cfg.belief.particle_seed),
        deterministic=str(cfg.belief.model).lower() == "deterministic",
    ).to(cfg.sim.device)
    if str(cfg.belief.model).lower() not in ("cvae", "deterministic"):
        raise ValueError("belief.model must be cvae or deterministic")
    belief_optimizer = torch.optim.Adam(
        belief.parameters(),
        lr=float(cfg.belief.learning_rate),
        weight_decay=float(cfg.belief.weight_decay),
    )
    imitation = APFImitationPolicy(base_env._evader_obs_dim).to(cfg.sim.device)
    imitation_optimizer = torch.optim.Adam(
        imitation.parameters(), lr=float(cfg.imitation.learning_rate)
    )
    joint_policy = BeliefAugmentedPolicy(
        belief,
        pursuer,
        num_envs=base_env.num_envs,
        num_agents=base_env.num_agents,
        action_dim=pursuer_spec.action_spec.shape[-1],
        history_length=int(cfg.belief.history_length),
        evader_policy=evader,
        imitation_policy=imitation,
        representation=str(cfg.belief.representation),
        policy_input=bool(cfg.belief.policy_input),
        device=cfg.sim.device,
    )

    replay = StratifiedBeliefReplay(int(cfg.belief.replay_capacity_per_stratum))
    pursuer_pool = HistoricalPolicyPool(
        "pursuer", int(cfg.self_play.pool_size), int(cfg.self_play.snapshot_interval)
    )
    evader_pool = HistoricalPolicyPool(
        "evader", int(cfg.self_play.pool_size), int(cfg.self_play.snapshot_interval)
    )
    payoff = PayoffTable()
    archive = RobustAEGArchive(
        lower=float(cfg.robust_aeg.lower),
        upper=float(cfg.robust_aeg.upper),
        local_ratio=float(cfg.robust_aeg.local_ratio),
        global_ratio=float(cfg.robust_aeg.global_ratio),
        max_size=int(cfg.robust_aeg.max_size),
    )
    base_env.ratio_unif = archive.global_ratio
    counters = {"rollout": 0, "belief_update": 0, "pursuer_update": 0, "evader_update": 0}

    if cfg.model_dir:
        checkpoint = torch.load(cfg.model_dir, map_location=cfg.sim.device)
        saved_model = checkpoint.get("extra", {}).get("belief_model", "cvae")
        if str(saved_model).lower() != str(cfg.belief.model).lower():
            raise ValueError("checkpoint belief model does not match belief.model")
        pursuer.load_state_dict(checkpoint["pursuer"])
        evader.load_state_dict(checkpoint["evader"])
        belief.load_state_dict(checkpoint["belief"])
        belief_optimizer.load_state_dict(checkpoint["belief_optimizer"])
        pursuer_pool.load_state_dict(checkpoint["pursuer_pool"])
        evader_pool.load_state_dict(checkpoint["evader_pool"])
        payoff.load_state_dict(checkpoint["payoff"])
        archive.load_state_dict(checkpoint["aeg"])
        if checkpoint.get("replay") is not None:
            replay.load_state_dict(checkpoint["replay"])
        extra = checkpoint.get("extra", {})
        if "imitation" in extra:
            imitation.load_state_dict(extra["imitation"])
        if "imitation_optimizer" in extra:
            imitation_optimizer.load_state_dict(extra["imitation_optimizer"])
        if "joint_policy" in extra:
            joint_policy.load_state_dict(extra["joint_policy"])
        if "aeg_generator" in extra:
            load_aeg_generator_state(base_env, extra["aeg_generator"])
        counters.update(checkpoint.get("counters", {}))
        load_rng_state_dict(checkpoint["rng"])

    frames_per_batch = base_env.num_envs * int(cfg.pursuer_algo.train_every)
    collector = SyncDataCollector(
        env,
        policy=joint_policy,
        frames_per_batch=frames_per_batch,
        total_frames=int(cfg.total_frames),
        device=cfg.sim.device,
        return_same_td=True,
    )

    bootstrap_end = int(cfg.self_play.bootstrap_rollouts)
    evader_br_end = bootstrap_end + int(cfg.self_play.initial_evader_br_rollouts)
    match = prepare_rollout(
        counters["rollout"], cfg, bootstrap_end, evader_br_end,
        joint_policy, base_env, pursuer, evader, pursuer_pool, evader_pool, payoff,
    )
    for data in collector:
        rollout = counters["rollout"]
        metrics = {"env_frames": float(collector._frames), "rollout_fps": float(collector._fps)}
        learner = match["learner"]
        source = match["source"]
        opponent_id = match["opponent_id"]
        restore_state = match["restore_state"]
        if rollout < bootstrap_end and joint_policy.evader_mode == "apf":
            metrics.update(train_imitation(imitation, imitation_optimizer, data, cfg.imitation))

        rollout_td = data.to_tensordict()
        # The environment provides raw next observations.  Materialize their
        # fixed belief tokens before the CVAE update so MAPPO bootstraps with
        # the same frozen observation interface used during collection.
        joint_policy.materialize_next_tokens(rollout_td)
        add_belief_rollout(replay, rollout_td, source)
        if bool(cfg.belief.online_updates) or rollout < bootstrap_end:
            belief_metrics, counters["belief_update"] = train_belief(
                belief, belief_optimizer, replay, cfg.belief, counters["belief_update"]
            )
        else:
            belief_metrics = {}
        metrics.update(belief_metrics)

        if learner == "pursuer":
            metrics.update(pursuer.train_op(rollout_td))
            counters["pursuer_update"] += 1
            pursuer_pool.step(pursuer.state_dict())
            pursuer_id, evader_id = "pursuer_current", opponent_id
        else:
            metrics.update(evader.train_op(rollout_td))
            counters["evader_update"] += 1
            evader_pool.step(evader.state_dict())
            pursuer_id, evader_id = opponent_id, "evader_current"

        capture_rate, completed_episodes = rollout_capture_stats(rollout_td)
        payoff.update(pursuer_id, evader_id, capture_rate, games=completed_episodes)
        metrics["selfplay/capture_rate"] = capture_rate
        metrics["selfplay/completed_episodes"] = float(completed_episodes)
        metrics["selfplay/learner_is_pursuer"] = float(learner == "pursuer")
        if restore_state is not None:
            if learner == "pursuer":
                evader.load_state_dict(restore_state)
            else:
                pursuer.load_state_dict(restore_state)

        if rollout == bootstrap_end - 1:
            pursuer_pool.add_initial(pursuer.state_dict())
        if rollout == evader_br_end - 1:
            evader_pool.add_initial(evader.state_dict())

        if (
            rollout >= evader_br_end
            and bool(cfg.self_play.robust_aeg)
            and int(cfg.robust_aeg.eval_interval) > 0
            and rollout % int(cfg.robust_aeg.eval_interval) == 0
        ):
            metrics.update(
                robust_aeg_boundary(
                    env, base_env, joint_policy, evader, evader_pool, archive,
                    int(cfg.robust_aeg.historical_references),
                )
            )

        counters["rollout"] += 1
        if int(cfg.save_interval) > 0 and counters["rollout"] % int(cfg.save_interval) == 0:
            checkpoint = SelfPlayCheckpoint.build(
                pursuer.state_dict(), evader.state_dict(), belief.state_dict(),
                belief_optimizer.state_dict(), pursuer_pool, evader_pool, payoff, archive,
                replay_state=replay.state_dict(), counters=counters,
                extra={
                    "imitation": imitation.state_dict(),
                    "imitation_optimizer": imitation_optimizer.state_dict(),
                    "joint_policy": joint_policy.state_dict(),
                    "aeg_generator": aeg_generator_state(base_env),
                    "belief_model": str(cfg.belief.model),
                },
            )
            path = os.path.join(run.dir, "selfplay_{:08d}.pt".format(counters["rollout"]))
            torch.save(checkpoint, path)
            logging.info("saved %s", path)
        run.log(metrics)
        if int(cfg.max_iters) > 0 and counters["rollout"] >= int(cfg.max_iters):
            break
        reset_collector_state(collector, env, base_env)
        match = prepare_rollout(
            counters["rollout"], cfg, bootstrap_end, evader_br_end,
            joint_policy, base_env, pursuer, evader, pursuer_pool, evader_pool, payoff,
        )

    final_checkpoint = SelfPlayCheckpoint.build(
        pursuer.state_dict(), evader.state_dict(), belief.state_dict(),
        belief_optimizer.state_dict(), pursuer_pool, evader_pool, payoff, archive,
        replay_state=replay.state_dict(), counters=counters,
        extra={
            "imitation": imitation.state_dict(),
            "imitation_optimizer": imitation_optimizer.state_dict(),
            "joint_policy": joint_policy.state_dict(),
            "aeg_generator": aeg_generator_state(base_env),
            "belief_model": str(cfg.belief.model),
        },
    )
    torch.save(final_checkpoint, os.path.join(run.dir, "selfplay_final.pt"))
    run.finish()
    simulation_app.close()


if __name__ == "__main__":
    main()
