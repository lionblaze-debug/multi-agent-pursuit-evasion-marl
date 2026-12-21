"""Contract tests for pursuer training in the escaper environment."""

import unittest

import numpy as np

import escape_policies
import test_matchup
import train


class AlignedEscapePursuitEnvTests(unittest.TestCase):
    def setUp(self):
        self.env = train.AlignedEscapePursuitVecEnv(
            num_sims=2,
            seed_base=26210,
            fixed_prob=0.5,
            rule_prob=0.5,
            stratified_policies=True,
            policy_cycle_steps=2,
        )

    def tearDown(self):
        self.env.close()

    def test_reset_uses_escape_env_contract(self):
        observations = self.env.reset()

        self.assertEqual(
            observations.shape,
            (
                self.env.num_sims * self.env.n_agents,
                self.env.escape_train.RED_TOTAL_OBS_DIM,
            ),
        )
        self.assertEqual(
            observations.shape,
            (
                self.env.num_envs,
                self.env.observation_space.shape[0],
            ),
        )
        self.assertTrue(np.all(np.isfinite(observations)))
        self.assertEqual(set(self.env.current_policy), {"fixed", "rule"})

        for master in self.env.masters:
            self.assertEqual(master.curriculum.stage, 9)
            self.assertEqual(master.scenario_mode, "mixed")
            self.assertEqual(master.red_spawn_distribution, "uniform")
            self.assertEqual(master.special_obstacle_reduction, 0)
            self.assertEqual(master.obstacle_stats["requested"], 8)
            self.assertEqual(
                sum(
                    master.obstacle_stats[key]
                    for key in (
                        "placed_through",
                        "placed_hanging",
                        "placed_standing",
                        "placed_normal",
                    )
                ),
                8,
            )
            self.assertEqual(len(master.active_obstacles), 8)

    def test_step_returns_one_transition_per_red_agent(self):
        observations = self.env.reset()
        actions = np.vstack(
            [
                observations[index * 3:index * 3 + 3, :3]
                for index in range(self.env.num_sims)
            ]
        )

        next_observations, rewards, dones, infos = self.env.step(
            actions
        )

        self.assertEqual(next_observations.shape, observations.shape)
        self.assertEqual(rewards.shape, (self.env.num_envs,))
        self.assertEqual(dones.shape, (self.env.num_envs,))
        self.assertEqual(len(infos), self.env.num_envs)
        self.assertEqual(
            {info["blue_policy_mode"] for info in infos},
            {"fixed", "rule"},
        )
        self.assertTrue(np.all(np.isfinite(rewards)))

    def test_shared_fixed_and_rule_policies_match_evaluation(self):
        layout = escape_policies.EscapeObservationLayout.from_training_module(
            self.env.escape_train
        )
        observations = self.env.reset()
        red_observations = np.vstack(
            [
                master._get_red_obs_for_model()
                for master in self.env.masters
            ]
        )
        blue_observations = np.vstack(
            [
                master._get_blue_obs()
                for master in self.env.masters
            ]
        )

        np.testing.assert_allclose(
            escape_policies.fixed_escape_actions(
                blue_observations,
                layout,
            ),
            test_matchup.fixed_escape_actions(blue_observations),
        )
        np.testing.assert_allclose(
            escape_policies.rule_escape_actions(
                blue_observations,
                layout,
            ),
            test_matchup.rule_escape_actions(blue_observations),
        )
        self.assertEqual(
            red_observations.shape,
            observations.shape,
        )

    def test_rule_teacher_samples_are_collected_and_drained(self):
        self.env.collect_teacher_data = True
        observations = self.env.reset()
        actions = np.zeros((self.env.num_envs, 3), dtype=np.float32)
        actions[:, 0] = 0.5

        self.env.step(actions)
        teacher_obs, teacher_actions, teacher_masks = (
            self.env.drain_teacher_data()
        )

        self.assertEqual(teacher_obs.shape, observations.shape)
        self.assertEqual(teacher_actions.shape, actions.shape)
        self.assertEqual(teacher_masks.shape, (self.env.num_envs,))
        self.assertTrue(np.all(np.isfinite(teacher_obs)))
        self.assertTrue(np.all(np.isfinite(teacher_actions)))
        self.assertTrue(np.all(teacher_masks == 1.0))
        self.assertLessEqual(
            float(np.max(np.abs(teacher_actions))),
            1.0,
        )
        self.assertEqual(
            self.env.drain_teacher_data(),
            (None, None, None),
        )


if __name__ == "__main__":
    unittest.main()
