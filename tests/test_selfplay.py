import importlib.util
import pathlib
import tempfile
import unittest

import numpy as np
import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "selfplay_learning", str(ROOT / "omni_drones/learning/selfplay.py")
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class SelfPlayTest(unittest.TestCase):
    def test_pfsp_prioritizes_fifty_percent_matchups(self):
        probabilities = MODULE.pfsp_probabilities([0.05, 0.5, 0.95])
        self.assertEqual(int(probabilities.argmax()), 1)
        self.assertAlmostEqual(float(probabilities.sum()), 1.0)

    def test_policy_pool_is_bounded_and_restorable(self):
        pool = MODULE.HistoricalPolicyPool("evader", max_size=2, snapshot_interval=1)
        pool.step({"weight": torch.tensor([1.0])})
        pool.step({"weight": torch.tensor([2.0])})
        pool.step({"weight": torch.tensor([3.0])})
        self.assertEqual(len(pool.snapshots), 2)
        restored = MODULE.HistoricalPolicyPool("unused")
        restored.load_state_dict(pool.state_dict())
        self.assertEqual(list(pool.snapshots.keys()), list(restored.snapshots.keys()))

    def test_robust_aeg_uses_mean_and_worst_opponent(self):
        archive = MODULE.RobustAEGArchive(lower=0.2, upper=0.8)
        archive.begin_evaluation(["apf", "current", "history"])
        tasks = np.arange(12, dtype=np.float32).reshape(3, 4)
        captures = np.array(
            [[0.5, 0.5, 0.5], [0.95, 0.9, 0.85], [0.1, 0.1, 0.1]],
            dtype=np.float32,
        )
        active = archive.admit(tasks, captures)
        np.testing.assert_array_equal(active, [True, False, False])
        self.assertAlmostEqual(MODULE.robust_capture_score([0.2, 0.6]), 0.3)
        with self.assertRaises(ValueError):
            MODULE.RobustAEGArchive(local_ratio=0.7, global_ratio=0.4)

    def test_payoff_uses_only_completed_episodes(self):
        success = torch.tensor(
            [[[0.0], [1.0], [0.0]], [[0.0], [0.0], [0.0]]]
        )
        done = torch.tensor(
            [[[False], [True], [False]], [[False], [False], [True]]]
        )
        capture_rate, games = MODULE.completed_episode_capture_rate(success, done)
        self.assertEqual(games, 2)
        self.assertAlmostEqual(capture_rate, 0.5)
        empty_rate, empty_games = MODULE.completed_episode_capture_rate(
            success, torch.zeros_like(done)
        )
        self.assertEqual((empty_rate, empty_games), (0.0, 0))

    def test_checkpoint_round_trip_contains_rng_and_pools(self):
        pursuer_pool = MODULE.HistoricalPolicyPool("pursuer")
        evader_pool = MODULE.HistoricalPolicyPool("evader")
        payoff = MODULE.PayoffTable()
        payoff.update("p0", "e0", 0.75, games=4)
        archive = MODULE.RobustAEGArchive()
        checkpoint = MODULE.SelfPlayCheckpoint.build(
            {"weight": torch.ones(2)},
            {"weight": torch.zeros(2)},
            {"fixed_particles": torch.randn(8, 16)},
            {"state": {}},
            pursuer_pool,
            evader_pool,
            payoff,
            archive,
            counters={"rollout": 7},
        )
        with tempfile.NamedTemporaryFile(suffix=".pt") as handle:
            torch.save(checkpoint, handle.name)
            restored = torch.load(handle.name)
        self.assertEqual(restored["counters"]["rollout"], 7)
        self.assertIn("rng", restored)
        self.assertIn("fixed_particles", restored["belief"])


if __name__ == "__main__":
    unittest.main()
