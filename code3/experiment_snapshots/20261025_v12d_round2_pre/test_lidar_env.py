"""Contract tests for lidar-only target tracking and one-touch capture."""

import os
import sys
import unittest

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import train


def set_body_position(env, body_id, position):
    joint_id = env.model.body_jntadr[body_id]
    if joint_id >= 0:
        address = env.model.jnt_qposadr[joint_id]
        env.data.qpos[address:address + 3] = position
        env.data.qvel[address:address + 3] = 0.0
    else:
        env.model.body_pos[body_id] = position


class LidarTargetTrackingTests(unittest.TestCase):
    def setUp(self):
        self.env = train.EscapeMasterEnv(
            seed=26210,
            force_red_policy_mode="fixed",
            scenario_mode="normal",
            red_spawn_distribution="uniform",
            special_obstacle_reduction=0,
        )
        self.env.set_curriculum_stage(9)
        self.env.reset()
        for obstacle_id in self.env.obs_ids:
            set_body_position(self.env, obstacle_id, [0.0, 0.0, -50.0])

    def tearDown(self):
        pass

    def _place_tracking_scene(self, blocked):
        set_body_position(self.env, self.env.blue_id, [1.0, 0.0, 1.0])
        set_body_position(self.env, self.env.red_ids[0], [-4.0, 0.0, 1.0])
        set_body_position(
            self.env,
            self.env.red_ids[1],
            [0.0, 0.0, 1.0] if blocked else [-8.0, 2.0, 1.0],
        )
        set_body_position(self.env, self.env.red_ids[2], [-8.0, -2.0, 1.0])
        self.env.agent_dead[:] = False
        self.env.step_count = 0
        self.env.blue_memory_pos[:] = 0.0
        self.env.blue_memory_vel[:] = 0.0
        self.env.blue_memory_seen_step[:] = -10**9
        import mujoco

        mujoco.mj_forward(self.env.model, self.env.data)

    def test_pursuer_interface_has_no_global_target_observation(self):
        self.assertEqual(train.RED_TOTAL_OBS_DIM, 85)
        self.assertFalse(hasattr(train, "RED_GLOBAL_DIM"))
        observations = self.env._get_red_obs_for_model()
        self.assertEqual(observations.shape, (train.NUM_AGENTS, 85))
        self.assertTrue(np.all(np.isfinite(observations)))

    def test_blue_position_is_zero_until_lidar_reveals_it(self):
        self._place_tracking_scene(blocked=True)
        observations = self.env._get_red_obs_for_model()
        target = observations[0, train.RED_BLUE_REL_START:]

        self.assertEqual(observations[0, train.RED_BLUE_VISIBLE_INDEX], 0.0)
        np.testing.assert_allclose(
            target[:7],
            np.zeros(7, dtype=np.float32),
        )
        self.assertEqual(target[7], 1.0)

        self._place_tracking_scene(blocked=False)
        observations = self.env._get_red_obs_for_model()
        self.assertEqual(observations[0, train.RED_BLUE_VISIBLE_INDEX], 1.0)
        self.assertGreater(
            observations[0, train.RED_BLUE_DIST_INDEX],
            0.0,
        )
        self.assertGreater(
            np.linalg.norm(
                observations[0, train.RED_BLUE_REL_START:
                              train.RED_BLUE_REL_END]
            ),
            0.0,
        )

    def test_target_memory_expires_after_one_hundred_frames(self):
        import mujoco

        self._place_tracking_scene(blocked=False)
        self.env._get_red_obs_for_model()
        self.assertTrue(self.env._blue_memory_valid(0))

        set_body_position(self.env, self.env.red_ids[1], [0.0, 0.0, 1.0])
        mujoco.mj_forward(self.env.model, self.env.data)
        self.env.step_count = train.BLUE_TRACK_MEMORY_STEPS
        observations = self.env._get_red_obs_for_model()
        self.assertEqual(observations[0, train.RED_BLUE_VISIBLE_INDEX], 0.0)
        self.assertTrue(self.env._blue_memory_valid(0))
        self.assertGreater(
            observations[0, train.RED_BLUE_DIST_INDEX],
            0.0,
        )

        self.env.step_count = train.BLUE_TRACK_MEMORY_STEPS + 1
        observations = self.env._get_red_obs_for_model()
        self.assertFalse(self.env._blue_memory_valid(0))
        np.testing.assert_allclose(
            observations[0, train.RED_BLUE_REL_START:
                         train.RED_BLUE_REL_START + 7],
            np.zeros(7, dtype=np.float32),
        )
        self.assertEqual(
            observations[0, train.RED_MEMORY_AGE_INDEX],
            1.0,
        )

    def test_first_contact_captures_blue_immediately(self):
        import mujoco

        set_body_position(self.env, self.env.blue_id, [0.0, 0.0, 1.0])
        set_body_position(self.env, self.env.red_ids[0], [0.08, 0.0, 1.0])
        set_body_position(self.env, self.env.red_ids[1], [-8.0, 2.0, 1.0])
        set_body_position(self.env, self.env.red_ids[2], [-8.0, -2.0, 1.0])
        mujoco.mj_forward(self.env.model, self.env.data)

        observations, reward, done, info = self.env.step(
            np.zeros(3, dtype=np.float64),
            red_actions=np.zeros((train.NUM_AGENTS, 3), dtype=np.float64),
        )

        self.assertEqual(observations.shape, (train.BLUE_TOTAL_OBS_DIM,))
        self.assertTrue(done)
        self.assertTrue(info["is_captured"])
        self.assertFalse(info["is_success"])
        self.assertEqual(info["blue_hits"], 1)
        self.assertEqual(info["blue_hp"], 0.0)
        self.assertLess(reward, 0.0)

    def test_fixed_and_rule_policies_share_training_dimensions(self):
        import escape_policies

        observation = self.env._get_blue_obs()[None, :]
        layout = escape_policies.EscapeObservationLayout.from_training_module(
            train
        )
        self.assertEqual(observation.shape[1], train.BLUE_TOTAL_OBS_DIM)
        self.assertEqual(
            escape_policies.fixed_escape_actions(observation, layout).shape,
            (1, 3),
        )
        self.assertEqual(
            escape_policies.rule_escape_actions(observation, layout).shape,
            (1, 3),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
