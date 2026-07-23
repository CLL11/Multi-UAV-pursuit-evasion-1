# CVAE Belief Self-Play

This branch keeps the official APF/TP configuration available through
`cfg/train.yaml`. The new method uses `cfg/selfplay.yaml`; that configuration
sets `use_TP_net=false`, and `scripts/train_selfplay.py` rejects an environment
that instantiated `TP_net`.

## Method path

- A shared GRU encodes 10 local-observation, team-broadcast detection, and
  previous-action frames per pursuer. The task assumes that a detection is
  communicated to the full pursuer team.
- A conditional VAE models the current normalized relative evader position,
  velocity, and action direction. Eight persisted latent samples produce
  particle tokens and a total-uncertainty summary.
- Privileged belief labels remain under `info`; policy observations contain
  only local fields and generated belief tokens.
- Pursuer and evader MAPPO policies use separate namespaced values, GAE,
  optimizers, and value normalizers. The evader samples and scores unit
  velocity directions directly on the sphere.
- Bootstrap cycles through APF, random, and learned APF-imitation evaders.
  Training then runs an initial evader best response followed by alternating
  role updates.
- Historical pools use PFSP, while robust AEG admits tasks based on
  `0.5 * mean capture + 0.5 * worst capture` over APF, current, and three
  age-stratified historical evaders.
- A default matchup spans one full environment horizon. Environments are reset
  before the opponent changes, and PFSP payoffs use completed episodes only.

## Commands

Run the pure algorithm tests with Isaac's Python:

```bash
/home/user/.local/share/ov/pkg/isaac_sim-2022.2.0/python.sh \
  -m unittest discover -s tests -v
```

Start training:

```bash
/home/user/.local/share/ov/pkg/isaac_sim-2022.2.0/python.sh \
  scripts/train_selfplay.py
```

Use Hydra overrides for a short integration run:

```bash
/home/user/.local/share/ov/pkg/isaac_sim-2022.2.0/python.sh \
  scripts/train_selfplay.py wandb.mode=disabled \
  task.env.num_envs=2 task.env.max_episode_length=8 \
  pursuer_algo.train_every=4 evader_algo.train_every=4 \
  pursuer_algo.num_minibatches=1 evader_algo.num_minibatches=1 \
  belief.batch_size=8 belief.updates_per_rollout=1 \
  robust_aeg.eval_interval=0 max_iters=1 total_frames=8
```

The main method switches can be used directly for controlled ablations:

```bash
# State only, without the three-dimensional intent target
belief.target_dim=6

# One predictive mean/log-variance token. Particle entities are removed from
# the actor/critic specification, rather than set to zero.
belief.representation=moments

# Capacity-matched deterministic GRU state/intent estimator
belief.model=deterministic belief.representation=moments

# Strict no-belief interface: both belief entity types are removed from the
# actor/critic specification while the CVAE may stay frozen for diagnostics.
belief.policy_input=false belief.online_updates=false

# CVAE pursuer trained only against APF (set bootstrap_rollouts >= max_iters)
self_play.bootstrap_modes=[apf] self_play.initial_evader_br_rollouts=0

# No historical-opponent sampling
self_play.historical_opponent_probability=0

# Restore OPEN's original single-opponent AEG update
self_play.robust_aeg=false robust_aeg.eval_interval=0
```

Isaac Sim 2022.2 requires a working NVIDIA Vulkan ICD even in headless mode.
Check that `vulkaninfo --summary` lists an NVIDIA physical device before an
integration run; CUDA visibility through `nvidia-smi` alone is insufficient.

## Checkpoints

Self-play checkpoints include both MAPPO policies and optimizer/value-normalizer
states, the CVAE and fixed particles, belief optimizer/replay, imitation policy,
both historical pools, payoff statistics, robust AEG archive, counters, and all
Python/NumPy/Torch random states. Opponent identifiers are used only for replay
stratification and payoff bookkeeping and never enter the policy or belief model.
