import pathlib
import unittest

import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from torchrl.data import (
    BoundedTensorSpec,
    CompositeSpec,
    UnboundedContinuousTensorSpec,
)

from omni_drones.learning.cvae_belief import history_input_dim
from omni_drones.learning.mappo import MAPPOPolicy
from omni_drones.utils.torchrl.env import AgentSpec


ROOT = pathlib.Path(__file__).resolve().parents[1]


class FakeEnv:
    pass


def make_agent_specs():
    pursuer_observation = CompositeSpec(
        {
            "state_self": UnboundedContinuousTensorSpec((1, 20)),
            "state_others": UnboundedContinuousTensorSpec((2, 3)),
            "cylinders": UnboundedContinuousTensorSpec((3, 5)),
            "belief_particles": UnboundedContinuousTensorSpec((8, 18)),
            "belief_summary": UnboundedContinuousTensorSpec((1, 18)),
        }
    ).expand(3)
    env = FakeEnv()
    env.observation_spec = CompositeSpec(
        {
            "agents": CompositeSpec(
                {
                    "observation": pursuer_observation,
                    "state": UnboundedContinuousTensorSpec((3, 20)),
                }
            ),
            "evader": CompositeSpec(
                {
                    "observation": UnboundedContinuousTensorSpec((1, 26)),
                    "state": UnboundedContinuousTensorSpec((1, 26)),
                }
            ),
        }
    )
    env.action_spec = CompositeSpec(
        {
            "agents": CompositeSpec(
                {"action": BoundedTensorSpec(-1.0, 1.0, (3, 4))}
            ),
            "evader": CompositeSpec(
                {"action": BoundedTensorSpec(-1.0, 1.0, (1, 3))}
            ),
        }
    )
    env.reward_spec = CompositeSpec(
        {
            "agents": CompositeSpec(
                {"reward": UnboundedContinuousTensorSpec((3, 1))}
            ),
            "evader": CompositeSpec(
                {"reward": UnboundedContinuousTensorSpec((1, 1))}
            ),
        }
    )
    pursuer = AgentSpec(
        "drone",
        3,
        observation_key=("agents", "observation"),
        action_key=("agents", "action"),
        reward_key=("agents", "reward"),
        state_key=("agents", "state"),
        _env=env,
    )
    evader = AgentSpec(
        "evader",
        1,
        observation_key=("evader", "observation"),
        action_key=("evader", "action"),
        reward_key=("evader", "reward"),
        state_key=("evader", "state"),
        _env=env,
    )
    return pursuer, evader


class DualMAPPOTest(unittest.TestCase):
    def test_spherical_evader_actions_are_unit_directions_with_finite_likelihoods(self):
        config = OmegaConf.load(str(ROOT / "cfg/algo/mappo.yaml"))
        config.use_TP_net = False
        config.critic_input = "obs"
        config.actor.tanh = True
        config.actor.spherical = True
        _, evader_spec = make_agent_specs()
        evader = MAPPOPolicy(config, evader_spec, device="cpu", TP_net=None)
        tensordict = TensorDict(
            {"evader": {"observation": torch.randn(512, 1, 26)}}, batch_size=[512]
        )
        with torch.no_grad():
            evader(tensordict)
        action = tensordict[("evader", "action")]
        log_prob = tensordict["evader.action_logp"]
        torch.testing.assert_close(
            action.norm(dim=-1), torch.ones_like(action[..., 0]), atol=1e-5, rtol=1e-5
        )
        self.assertLessEqual(action.abs().max().item(), 1.0)
        self.assertTrue(torch.isfinite(action).all())
        self.assertTrue(torch.isfinite(log_prob).all())

    def test_spherical_evader_runs_a_ppo_update(self):
        config = OmegaConf.load(str(ROOT / "cfg/algo/mappo.yaml"))
        config.use_TP_net = False
        config.critic_input = "obs"
        config.num_minibatches = 1
        config.ppo_epochs = 1
        config.actor.tanh = True
        config.actor.spherical = True
        _, evader_spec = make_agent_specs()
        evader = MAPPOPolicy(config, evader_spec, device="cpu", TP_net=None)
        tensordict = TensorDict(
            {
                "evader": {"observation": torch.randn(2, 4, 1, 26)},
                "next": {
                    "evader": {
                        "observation": torch.randn(2, 4, 1, 26),
                        "reward": torch.randn(2, 4, 1, 1),
                    },
                    "done": torch.zeros(2, 4, 1, dtype=torch.bool),
                },
                "progress": torch.arange(4).expand(2, 4),
            },
            batch_size=[2, 4],
        )
        tensordict[("next", "done")][:, -1] = True
        with torch.no_grad():
            evader(tensordict)
        metrics = evader.train_op(tensordict)
        self.assertIn("evader/policy_loss", metrics)
        self.assertEqual(evader.n_updates, 1)

    def test_role_outputs_do_not_overwrite_each_other(self):
        config = OmegaConf.load(str(ROOT / "cfg/algo/mappo.yaml"))
        config.use_TP_net = False
        config.critic_input = "obs"
        pursuer_spec, evader_spec = make_agent_specs()
        self.assertEqual(history_input_dim(pursuer_spec.observation_spec, 4), 46)
        pursuer = MAPPOPolicy(config, pursuer_spec, device="cpu", TP_net=None)
        evader = MAPPOPolicy(config, evader_spec, device="cpu", TP_net=None)
        tensordict = TensorDict(
            {
                "agents": {
                    "observation": {
                        "state_self": torch.randn(2, 3, 1, 20),
                        "state_others": torch.randn(2, 3, 2, 3),
                        "cylinders": torch.randn(2, 3, 3, 5),
                        "belief_particles": torch.randn(2, 3, 8, 18),
                        "belief_summary": torch.randn(2, 3, 1, 18),
                    },
                },
                "evader": {"observation": torch.randn(2, 1, 26)},
            },
            batch_size=[2],
        )
        with torch.no_grad():
            pursuer(tensordict)
            evader(tensordict)
        self.assertEqual(tensordict[("agents", "action")].shape, (2, 3, 4))
        self.assertEqual(tensordict[("evader", "action")].shape, (2, 1, 3))
        self.assertEqual(tensordict["drone.state_value"].shape, (2, 3, 1))
        self.assertEqual(tensordict["evader.state_value"].shape, (2, 1, 1))
        self.assertNotIn("state_value", tensordict.keys())

    def test_each_role_runs_an_independent_update(self):
        config = OmegaConf.load(str(ROOT / "cfg/algo/mappo.yaml"))
        config.use_TP_net = False
        config.critic_input = "obs"
        config.num_minibatches = 1
        config.ppo_epochs = 1
        pursuer_spec, evader_spec = make_agent_specs()
        pursuer = MAPPOPolicy(config, pursuer_spec, device="cpu", TP_net=None)
        evader = MAPPOPolicy(config, evader_spec, device="cpu", TP_net=None)

        def observations():
            return {
                "agents": {
                    "observation": {
                        "state_self": torch.randn(2, 4, 3, 1, 20),
                        "state_others": torch.randn(2, 4, 3, 2, 3),
                        "cylinders": torch.randn(2, 4, 3, 3, 5),
                        "belief_particles": torch.randn(2, 4, 3, 8, 18),
                        "belief_summary": torch.randn(2, 4, 3, 1, 18),
                    },
                },
                "evader": {"observation": torch.randn(2, 4, 1, 26)},
            }

        current = observations()
        following = observations()
        following["agents"]["reward"] = torch.randn(2, 4, 3, 1)
        following["evader"]["reward"] = torch.randn(2, 4, 1, 1)
        following["done"] = torch.zeros(2, 4, 1, dtype=torch.bool)
        following["done"][:, -1] = True
        current["next"] = following
        current["progress"] = torch.arange(4).expand(2, 4)
        tensordict = TensorDict(current, batch_size=[2, 4])
        with torch.no_grad():
            pursuer(tensordict)
            evader(tensordict)
        pursuer_metrics = pursuer.train_op(tensordict)
        evader_metrics = evader.train_op(tensordict)
        self.assertIn("drone/policy_loss", pursuer_metrics)
        self.assertIn("evader/policy_loss", evader_metrics)
        self.assertEqual(pursuer.n_updates, 1)
        self.assertEqual(evader.n_updates, 1)

        pursuer_state = pursuer.state_dict()
        evader_state = evader.state_dict()
        self.assertNotIn("TP", pursuer_state)
        self.assertNotIn("TP", evader_state)
        restored_pursuer = MAPPOPolicy(config, pursuer_spec, device="cpu", TP_net=None)
        restored_evader = MAPPOPolicy(config, evader_spec, device="cpu", TP_net=None)
        restored_pursuer.load_state_dict(pursuer_state)
        restored_evader.load_state_dict(evader_state)
        self.assertEqual(restored_pursuer.n_updates, 1)
        self.assertEqual(restored_evader.n_updates, 1)
        self.assertTrue(restored_pursuer.actor_opt.state_dict()["state"])
        self.assertTrue(restored_evader.critic_opt.state_dict()["state"])


if __name__ == "__main__":
    unittest.main()
