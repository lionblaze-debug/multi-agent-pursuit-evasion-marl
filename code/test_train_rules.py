"""Focused rule-level tests for the stage-35 training environment."""

import os
import tempfile
import unittest

import numpy as np
from stable_baselines3.common.vec_env import VecNormalize

import train


class TrainRuleTests(unittest.TestCase):
    def make_env(self, seed=123):
        return train.MultiChaseMasterEnv(seed=seed)

    def test_reset_prev_distance_matches_actual_distance(self):
        env = self.make_env()
        env.curriculum.stage = 35
        env.reset()
        blue_pos = env.data.xpos[env.blue_id]
        actual = np.array(
            [
                np.linalg.norm(env.data.xpos[rid] - blue_pos)
                for rid in env.red_ids
            ]
        )
        np.testing.assert_allclose(env.prev_dist, actual, rtol=0.0, atol=1e-6)

    def test_capture_inside_stage35_radius_ends_episode(self):
        env = self.make_env()
        env.curriculum.stage = 35
        train.FORCE_BLUE_POLICY_MODE = "fixed"
        env.reset()
        env.blue_hp = train.BLUE_DAMAGE_PER_HIT

        blue_pos = env.data.xpos[env.blue_id].copy()
        qpos_adr = env.model.jnt_qposadr[
            env.model.body_jntadr[env.red_ids[0]]
        ]
        env.data.qpos[qpos_adr:qpos_adr + 3] = blue_pos + np.array(
            [0.0, 0.0, 0.05]
        )
        env._set_linear_velocity(env.red_ids[0], np.zeros(3))
        train.mujoco.mj_forward(env.model, env.data)

        _, _, dones, infos = env.step(np.zeros((train.NUM_AGENTS, 3)))
        self.assertTrue(np.all(dones))
        self.assertTrue(infos[0]["is_success"])

    def test_all_agents_dead_ends_episode_without_success(self):
        env = self.make_env()
        env.curriculum.stage = 35
        train.FORCE_BLUE_POLICY_MODE = "fixed"
        env.reset()
        env.agent_dead[:] = True

        _, _, dones, infos = env.step(np.zeros((train.NUM_AGENTS, 3)))
        self.assertTrue(np.all(dones))
        self.assertFalse(infos[0]["is_success"])
        self.assertEqual(infos[0]["alive_agents"], 0)

    def test_fixed_and_escape_modes_can_be_forced(self):
        env = self.make_env()
        env.curriculum.stage = 35

        train.FORCE_BLUE_POLICY_MODE = "fixed"
        env.reset()
        self.assertEqual(env.blue_policy_mode, "fixed")

        env.escape_model = object()
        train.FORCE_BLUE_POLICY_MODE = "escape"
        env.reset()
        self.assertEqual(env.blue_policy_mode, "escape")

        train.FORCE_BLUE_POLICY_MODE = None

    def test_close_contact_curriculum_uses_damaged_start_states(self):
        env = self.make_env(seed=321)
        env.curriculum.stage = 35
        train.FORCE_BLUE_POLICY_MODE = "fixed"

        try:
            for _ in range(50):
                env.reset()
                if env.is_close_contact_episode:
                    break
            else:
                self.fail("close-contact curriculum did not trigger")

            self.assertIn(env.blue_hp, train.CLOSE_CONTACT_BLUE_HP)
            blue_pos = env.data.xpos[env.blue_id]
            distances = [
                np.linalg.norm(env.data.xpos[rid] - blue_pos)
                for rid in env.red_ids
            ]
            self.assertLessEqual(min(distances), 0.85)
            self.assertLessEqual(max(distances), 1.80)
            self.assertEqual(len(distances), 3)
        finally:
            train.FORCE_BLUE_POLICY_MODE = None

    def test_normal_scenario_disables_close_contact(self):
        env = train.MultiChaseMasterEnv(
            seed=322,
            scenario_mode="normal",
        )
        env.curriculum.stage = 35
        train.FORCE_BLUE_POLICY_MODE = "fixed"
        try:
            for _ in range(12):
                env.reset()
                self.assertFalse(env.is_close_contact_episode)
                self.assertEqual(env.blue_hp, train.BLUE_MAX_HP)
                self.assertEqual(env.blue_invuln_counter, 0)
        finally:
            train.FORCE_BLUE_POLICY_MODE = None

    def test_corner_curriculum_blocks_escape_direction(self):
        env = self.make_env(seed=323)
        env.curriculum.stage = 35
        train.FORCE_BLUE_POLICY_MODE = "fixed"
        old_corner_prob = train.CORNER_TRAIN_PROB
        old_close_prob = train.CLOSE_CONTACT_TRAIN_PROB
        try:
            train.CORNER_TRAIN_PROB = 1.0
            train.CLOSE_CONTACT_TRAIN_PROB = 0.0
            env.reset()
            self.assertTrue(env.is_corner_episode)
            self.assertFalse(env.is_close_contact_episode)
            blue_pos = env.data.xpos[env.blue_id]
            wall_clearances = (
                train.WALL_INNER_CENTER_LIMIT - abs(blue_pos[0]),
                train.WALL_INNER_CENTER_LIMIT - abs(blue_pos[1]),
            )
            self.assertTrue(
                all(
                    train.CORNER_WALL_CLEARANCE[0] - 1e-6
                    <= clearance
                    <= train.CORNER_WALL_CLEARANCE[1] + 1e-6
                    for clearance in wall_clearances
                )
            )
            distances = [
                np.linalg.norm(env.data.xpos[rid] - blue_pos)
                for rid in env.red_ids
            ]
            self.assertTrue(
                all(
                    train.CORNER_RED_DIST[0] - 0.2
                    <= distance
                    <= train.CORNER_RED_DIST[1] + 0.2
                    for distance in distances
                )
            )
        finally:
            train.CORNER_TRAIN_PROB = old_corner_prob
            train.CLOSE_CONTACT_TRAIN_PROB = old_close_prob
            train.FORCE_BLUE_POLICY_MODE = None

    def test_close_contact_curriculum_includes_full_hp(self):
        self.assertIn(100.0, train.CLOSE_CONTACT_BLUE_HP)
        self.assertEqual(
            len(train.CLOSE_CONTACT_BLUE_HP),
            len(train.CLOSE_CONTACT_BLUE_HP_PROBS),
        )
        self.assertAlmostEqual(sum(train.CLOSE_CONTACT_BLUE_HP_PROBS), 1.0)

    def test_vecnormalize_curriculum_syncs_every_master(self):
        venv = train.ThreadedMAPPOVecEnv(num_sims=2, seed_base=200)
        wrapped = VecNormalize(venv)
        try:
            train.set_vec_env_curriculum(wrapped, 35)
            self.assertEqual(
                [env.curriculum.stage for env in venv.masters],
                [35, 35],
            )
        finally:
            wrapped.close()

    def test_blue_speed_respects_stage35_limit(self):
        env = self.make_env()
        env.curriculum.stage = 35
        train.FORCE_BLUE_POLICY_MODE = "fixed"
        env.reset()
        env.step(np.zeros((train.NUM_AGENTS, 3)))
        speed = np.linalg.norm(env._linear_velocity(env.blue_id))
        self.assertLessEqual(speed, train.BLUE_SPEED_LIMIT + 1e-5)

    def test_blue_hit_reward_multiplier_escalates_and_caps(self):
        self.assertEqual(train.blue_hit_reward_multiplier(1), 1.0)
        self.assertEqual(train.blue_hit_reward_multiplier(2), 2.0)
        self.assertEqual(train.blue_hit_reward_multiplier(3), 3.0)
        self.assertEqual(train.blue_hit_reward_multiplier(4), 3.0)
        self.assertEqual(train.blue_hit_reward_multiplier(0), 1.0)

    def test_fixed_rule_recontact_rewards_final_hit_window(self):
        self.assertEqual(
            train.fixed_rule_recontact_reward(0.8, 10, -1),
            0.0,
        )
        self.assertGreater(
            train.fixed_rule_recontact_reward(0.8, 20, 10),
            0.0,
        )
        self.assertGreater(
            train.fixed_rule_recontact_reward(0.8, 20, 10),
            train.fixed_rule_recontact_reward(1.0, 20, 10),
        )
        self.assertLess(
            train.fixed_rule_recontact_reward(0.8, 4, 28),
            train.fixed_rule_recontact_reward(0.8, 20, 10),
        )

    def test_surround_open_reward_requires_team_visibility(self):
        self.assertEqual(
            train.surround_open_reward(None, 0.8, 1, 1.0, 0),
            0.0,
        )
        self.assertGreater(
            train.surround_open_reward(None, 0.5, 2, 1.0, 0),
            0.0,
        )

    def test_surround_open_reward_prefers_closing_corridor(self):
        closing = train.surround_open_reward(0.35, 0.55, 3, 1.0, 0)
        losing = train.surround_open_reward(0.55, 0.35, 3, 1.0, 0)
        self.assertGreater(closing, losing)
        self.assertGreater(closing, 0.0)
        self.assertLess(losing, 0.0)

    def test_surround_open_reward_adds_final_coordination(self):
        early = train.surround_open_reward(0.60, 0.60, 3, 1.0, 1)
        final = train.surround_open_reward(0.60, 0.60, 3, 1.0, 2)
        self.assertGreater(final, early)

    def test_fixed_mode_emits_normalized_teacher_labels(self):
        env = self.make_env(seed=456)
        env.curriculum.stage = 35
        train.FORCE_BLUE_POLICY_MODE = "fixed"
        try:
            env.reset()
            env.step(np.zeros((train.NUM_AGENTS, 3)))
            self.assertIsNotNone(env.last_teacher_obs)
            self.assertEqual(
                env.last_teacher_obs.shape,
                (train.NUM_AGENTS, train.TOTAL_OBS_DIM),
            )
            self.assertEqual(
                env.last_teacher_actions.shape,
                (train.NUM_AGENTS, 3),
            )
            self.assertTrue(
                np.all(env.last_teacher_actions >= -1.0)
            )
            self.assertTrue(
                np.all(env.last_teacher_actions <= 1.0)
            )
            self.assertGreater(
                np.linalg.norm(env.last_teacher_actions),
                0.5,
            )
        finally:
            train.FORCE_BLUE_POLICY_MODE = None

    def test_threaded_env_collects_and_drains_teacher_samples(self):
        train.FORCE_BLUE_POLICY_MODE = "fixed"
        venv = train.ThreadedMAPPOVecEnv(
            num_sims=2,
            seed_base=300,
            collect_teacher_data=True,
        )
        try:
            venv.reset()
            venv.step(np.zeros((venv.num_envs, 3), dtype=np.float32))
            observations, actions, masks = venv.drain_teacher_data()
            self.assertEqual(
                observations.shape,
                (2 * train.NUM_AGENTS, train.TOTAL_OBS_DIM),
            )
            self.assertEqual(
                actions.shape,
                (2 * train.NUM_AGENTS, 3),
            )
            self.assertEqual(masks.shape, (2 * train.NUM_AGENTS,))
            self.assertIsNone(venv.drain_teacher_data()[0])
        finally:
            venv.close()
            train.FORCE_BLUE_POLICY_MODE = None


if __name__ == "__main__":
    unittest.main(verbosity=2)
