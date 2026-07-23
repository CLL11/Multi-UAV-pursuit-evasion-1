import importlib.util
import pathlib
import unittest

import torch
from omegaconf import OmegaConf


ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "selfplay_env", str(ROOT / "omni_drones/envs/hide_and_seek/selfplay.py")
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class DummyEnv:
    num_envs = 2
    _evader_action_clip = 1.0
    arena_size = 1.0
    max_height = 1.0
    cylinder_height = 1.0
    cylinder_size = 0.1
    collision_radius = 0.05


class SelfPlayEnvironmentHelpersTest(unittest.TestCase):
    def test_selfplay_config_selects_pursuer_tp_setting_without_legacy_algo(self):
        cfg = OmegaConf.create(
            {
                "task": {"num_agents": 3, "cylinder": {"obs_max_cylinder": 2}},
                "evader": {"policy": "mappo"},
                "belief": {"enabled": True},
                "self_play": {"enabled": True},
                "pursuer_algo": {"use_TP_net": False},
            }
        )
        env = DummyEnv()
        MODULE.configure_extensions(env, cfg)
        self.assertFalse(env._use_tp_net_cfg)
        self.assertTrue(env._belief_enabled)
        self.assertTrue(env._belief_uses_particles)
        self.assertTrue(env._belief_uses_summary)

    def test_ablation_configuration_removes_disabled_belief_entities(self):
        common = {
            "task": {"num_agents": 3, "catch_reward_coef": 60.0, "cylinder": {"obs_max_cylinder": 2}},
            "evader": {"policy": "mappo"},
            "self_play": {"enabled": True},
            "pursuer_algo": {"use_TP_net": False},
        }
        moments_cfg = OmegaConf.create(
            {**common, "belief": {"enabled": True, "policy_input": True, "representation": "moments"}}
        )
        moments = DummyEnv()
        MODULE.configure_extensions(moments, moments_cfg)
        self.assertFalse(moments._belief_uses_particles)
        self.assertTrue(moments._belief_uses_summary)

        no_belief_cfg = OmegaConf.create(
            {**common, "belief": {"enabled": True, "policy_input": False, "representation": "particles"}}
        )
        no_belief = DummyEnv()
        MODULE.configure_extensions(no_belief, no_belief_cfg)
        self.assertFalse(no_belief._belief_uses_particles)
        self.assertFalse(no_belief._belief_uses_summary)

    def test_action_is_normalized_and_nonfinite_values_are_removed(self):
        action = torch.tensor([[[3.0, 4.0, 0.0]], [[float("nan"), 0.0, 0.0]]])
        direction = MODULE.action_to_direction(DummyEnv(), action)
        torch.testing.assert_close(direction[0].norm(dim=-1), torch.ones(1))
        torch.testing.assert_close(direction[1], torch.zeros(1, 3))
        self.assertTrue(torch.isfinite(direction).all())

    def test_rewards_are_exactly_zero_sum(self):
        open_reward = torch.tensor([[1.0, 2.0, 3.0], [-4.0, 2.0, 5.0]])
        pursuer, evader = MODULE.zero_sum_team_rewards(open_reward)
        residual = pursuer.mean(dim=-1, keepdim=True).unsqueeze(-1) + evader
        torch.testing.assert_close(residual, torch.zeros_like(residual))
        torch.testing.assert_close(pursuer[:, 0], pursuer[:, 2])

    def test_invalid_evader_receives_a_terminal_failure_payoff(self):
        open_reward = torch.tensor([[-2.0, -3.0, -4.0], [1.0, 1.0, 1.0]])
        invalid = torch.tensor([True, False])
        corrected = MODULE.apply_invalid_evader_terminal_reward(
            open_reward, invalid, terminal_reward=10.0
        )
        torch.testing.assert_close(corrected[0], open_reward[0] + 10.0)
        pursuer, evader = MODULE.zero_sum_team_rewards(corrected)
        self.assertGreater(pursuer[0, 0].item(), 0.0)
        self.assertLess(evader[0, 0, 0].item(), 0.0)
        residual = pursuer.mean(dim=-1, keepdim=True).unsqueeze(-1) + evader
        torch.testing.assert_close(residual, torch.zeros_like(residual))

    def test_capture_and_invalid_state_terminate_selfplay(self):
        timeout = torch.tensor([[False], [False], [True]])
        capture = torch.tensor([[True], [False], [False]])
        invalid = torch.tensor([[False], [True], [False]])
        done = MODULE.selfplay_done(timeout, capture, invalid)
        self.assertTrue(done.all())
        fixed_duration = MODULE.selfplay_done(timeout, capture, invalid * False, False)
        torch.testing.assert_close(fixed_duration, timeout)

    def test_invalid_evader_mask_remains_one_value_per_environment(self):
        target = torch.tensor([[[0.0, 0.0, 0.5]], [[2.0, 0.0, 0.5]]])
        cylinders = torch.tensor(
            [
                [[0.8, 0.8, 0.5], [0.0, 0.0, -20.0]],
                [[0.8, 0.8, 0.5], [0.0, 0.0, -20.0]],
            ]
        )
        invalid = MODULE.evader_invalid(DummyEnv(), target, cylinders)
        self.assertEqual(invalid.shape, (2,))
        torch.testing.assert_close(invalid, torch.tensor([False, True]))
        target[0, 0, 0] = float("nan")
        invalid = MODULE.evader_invalid(DummyEnv(), target, cylinders)
        self.assertTrue(invalid[0])


if __name__ == "__main__":
    unittest.main()
