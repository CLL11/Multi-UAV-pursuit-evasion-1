import importlib.util
import pathlib
import unittest

import torch
from tensordict import TensorDict


ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "cvae_belief", str(ROOT / "omni_drones/learning/cvae_belief.py")
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CVAEBeliefTest(unittest.TestCase):
    def test_loss_and_fixed_particle_tokens_are_finite(self):
        model = MODULE.CVAEBelief(12, particle_seed=17)
        history = torch.randn(5, 3, 10, 12)
        target = torch.randn(5, 3, 9)
        losses = model.loss(history, target, update_step=50, kl_warmup_steps=100)
        self.assertTrue(all(torch.isfinite(value) for value in losses.values()))
        losses["loss"].backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

        first_particles, first_summary = model.belief_tokens(history)
        second_particles, second_summary = model.belief_tokens(history)
        self.assertEqual(first_particles.shape, (5, 3, 8, 18))
        self.assertEqual(first_summary.shape, (5, 3, 1, 18))
        torch.testing.assert_close(first_particles, second_particles)
        torch.testing.assert_close(first_summary, second_summary)

    def test_particle_bank_round_trip(self):
        source = MODULE.CVAEBelief(7, particle_seed=123)
        restored = MODULE.CVAEBelief(7, particle_seed=999)
        restored.load_state_dict(source.state_dict())
        torch.testing.assert_close(source.fixed_particles, restored.fixed_particles)

    def test_deterministic_ablation_uses_mean_only(self):
        model = MODULE.CVAEBelief(7, deterministic=True)
        history = torch.randn(4, 10, 7)
        target = torch.randn(4, 9)
        losses = model.loss(history, target, update_step=0)
        self.assertEqual(losses["kl"].item(), 0.0)
        losses["loss"].backward()
        particles, summary = model.belief_tokens(history)
        torch.testing.assert_close(particles[:, 0], summary.squeeze(-2))
        torch.testing.assert_close(
            summary[..., 9:], torch.zeros_like(summary[..., 9:])
        )

    def test_belief_diagnostics_report_calibration_and_intent(self):
        target = torch.randn(32, 9)
        summary = torch.cat([target, torch.zeros_like(target)], dim=-1).unsqueeze(-2)
        metrics = MODULE.belief_diagnostics(summary, target)
        self.assertAlmostEqual(metrics["position_rmse"].item(), 0.0)
        self.assertAlmostEqual(metrics["velocity_rmse"].item(), 0.0)
        self.assertAlmostEqual(metrics["action_angle_deg"].item(), 0.0, places=3)
        self.assertTrue(torch.isfinite(metrics["calibration_error"]))
        state_target = target[..., :6]
        state_summary = torch.cat(
            [state_target, torch.zeros_like(state_target)], dim=-1
        ).unsqueeze(-2)
        state_only = MODULE.belief_diagnostics(state_summary, state_target)
        self.assertEqual(state_only["action_angle_deg"].item(), 0.0)

    def test_history_reset_is_per_environment(self):
        history = MODULE.BeliefHistory(2, 3, 4, 5, torch.device("cpu"))
        history.append(torch.ones(2, 3, 5))
        history.append(torch.full((2, 3, 5), 2.0), reset_mask=torch.tensor([True, False]))
        self.assertEqual(history.lengths[0, 0].item(), 1)
        self.assertEqual(history.lengths[1, 0].item(), 2)
        self.assertTrue(torch.all(history.data[0, :, :-1] == 0.0))

    def test_replay_stratifies_without_returning_source(self):
        replay = MODULE.StratifiedBeliefReplay(capacity_per_stratum=10)
        for source, visible in (("apf", True), ("current", False), ("historical", True)):
            replay.add(
                torch.randn(2, 3, 10, 6),
                torch.randn(2, 3, 9),
                source,
                torch.full((2, 3, 1), visible),
            )
        histories, targets = replay.sample(9, torch.device("cpu"))
        self.assertEqual(histories.shape, (9, 10, 6))
        self.assertEqual(targets.shape, (9, 9))

    def test_replay_bounds_each_rollout_contribution(self):
        replay = MODULE.StratifiedBeliefReplay(capacity_per_stratum=10)
        replay.add(
            torch.randn(100, 10, 6),
            torch.randn(100, 9),
            "current",
            torch.arange(100).remainder(2).bool(),
        )
        self.assertEqual(len(replay), 20)

    def test_local_feature_ignores_privileged_keys(self):
        observation = {
            "state_self": torch.zeros(2, 3, 1, 20),
            "state_others": torch.zeros(2, 3, 2, 3),
            "cylinders": torch.zeros(2, 3, 3, 5),
            "belief_target": torch.randn(2, 3, 9),
            "opponent_id": torch.randn(2, 3, 4),
        }
        previous_action = torch.zeros(2, 3, 4)
        feature = MODULE.local_observation_feature(observation, previous_action)
        observation["belief_target"].normal_(100.0, 50.0)
        changed = MODULE.local_observation_feature(observation, previous_action)
        torch.testing.assert_close(feature, changed)

    def test_rollout_wrapper_materializes_and_freezes_tokens(self):
        class DummyPolicy:
            def __call__(self, tensordict, deterministic=False):
                tensordict[("agents", "action")] = torch.zeros(2, 3, 4)
                return tensordict

        model = MODULE.CVAEBelief(46)
        wrapper = MODULE.BeliefAugmentedPolicy(
            model,
            DummyPolicy(),
            num_envs=2,
            num_agents=3,
            action_dim=4,
            device="cpu",
        )
        tensordict = TensorDict(
            {
                "agents": {
                    "observation": {
                        "state_self": torch.zeros(2, 3, 1, 20),
                        "state_others": torch.zeros(2, 3, 2, 3),
                        "cylinders": torch.zeros(2, 3, 3, 5),
                        "belief_particles": torch.zeros(2, 3, 8, 18),
                        "belief_summary": torch.zeros(2, 3, 1, 18),
                    },
                    "state": {
                        "belief_particles": torch.zeros(2, 24, 18),
                        "belief_summary": torch.zeros(2, 3, 18),
                    },
                },
                "is_init": torch.ones(2, 1, dtype=torch.bool),
            },
            batch_size=[2],
        )
        output = wrapper(tensordict)
        particles = output[("agents", "observation", "belief_particles")]
        torch.testing.assert_close(particles, output[("belief", "particles")])
        self.assertEqual(output[("belief", "history")].shape, (2, 3, 10, 46))

    def test_next_bootstrap_tokens_match_the_frozen_history_interface(self):
        model = MODULE.CVAEBelief(46, particle_seed=29)
        wrapper = MODULE.BeliefAugmentedPolicy(
            model,
            pursuer_policy=None,
            num_envs=2,
            num_agents=3,
            action_dim=4,
            device="cpu",
        )
        history = torch.randn(2, 4, 3, 10, 46)
        action = torch.randn(2, 4, 3, 4)
        next_observation = {
            "state_self": torch.randn(2, 4, 3, 1, 20),
            "state_others": torch.randn(2, 4, 3, 2, 3),
            "cylinders": torch.randn(2, 4, 3, 3, 5),
            "belief_particles": torch.zeros(2, 4, 3, 8, 18),
            "belief_summary": torch.zeros(2, 4, 3, 1, 18),
        }
        done = torch.zeros(2, 4, 1, dtype=torch.bool)
        done[1, 3] = True
        rollout = TensorDict(
            {
                "belief": {"history": history.clone()},
                "agents": {"action": action},
                "next": {"agents": {"observation": next_observation}, "done": done},
            },
            batch_size=[2, 4],
        )
        feature = MODULE.local_observation_feature(next_observation, action)
        expected_history = torch.roll(history, shifts=-1, dims=-2)
        expected_history[..., -1, :] = feature
        expected_history[done.squeeze(-1)] = 0.0
        expected_particles, expected_summary = model.belief_tokens(expected_history)

        wrapper.materialize_next_tokens(rollout)

        torch.testing.assert_close(rollout[("next", "belief", "history")], expected_history)
        torch.testing.assert_close(
            rollout[("next", "agents", "observation", "belief_particles")],
            expected_particles,
        )
        torch.testing.assert_close(
            rollout[("next", "agents", "observation", "belief_summary")],
            expected_summary,
        )


if __name__ == "__main__":
    unittest.main()
