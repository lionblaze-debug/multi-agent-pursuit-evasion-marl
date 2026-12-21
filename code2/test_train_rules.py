"""Focused rule-level tests for the escape training environment."""

import unittest
from unittest import mock

import gymnasium as gym
import mujoco
import numpy as np
import torch as th
from stable_baselines3.common.vec_env import DummyVecEnv

import train


class _StaticEscapeEnv(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(train.BLUE_TOTAL_OBS_DIM,),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(
            train.BLUE_TOTAL_OBS_DIM,
            dtype=np.float32,
        ), {}

    def step(self, action):
        return (
            np.zeros(train.BLUE_TOTAL_OBS_DIM, dtype=np.float32),
            0.0,
            False,
            False,
            {},
        )


class EscapeRuleTests(unittest.TestCase):
    def test_explicit_checkpoint_resolution_honors_load_model(self):
        with (
            mock.patch.object(
                train.os.path,
                "exists",
                return_value=True,
            ),
            mock.patch.object(
                train.os.path,
                "getmtime",
                return_value=0.0,
            ),
        ):
            model_path, vecnorm_path, tag = train.check_load_available(
                "escape_explicit_parent_last",
                "escape_vec_normalize_explicit_parent_last.pkl",
                allow_fallback=False,
            )
        self.assertEqual(tag, "escape_explicit_parent_last")
        self.assertTrue(model_path.endswith(
            "escape_explicit_parent_last.zip"
        ))
        self.assertTrue(vecnorm_path.endswith(
            "escape_vec_normalize_explicit_parent_last.pkl"
        ))

    def test_checkpoint_vecnorm_stem_gets_pkl_suffix(self):
        with (
            mock.patch.object(
                train.os.path,
                "exists",
                return_value=True,
            ),
            mock.patch.object(
                train.os.path,
                "getmtime",
                return_value=0.0,
            ),
        ):
            _, vecnorm_path, _ = train.check_load_available(
                "parent_last",
                "parent_vecnorm_last",
                allow_fallback=False,
            )
        self.assertTrue(vecnorm_path.endswith("parent_vecnorm_last.pkl"))

    def test_explicit_missing_checkpoint_does_not_fallback(self):
        with (
            mock.patch.object(
                train.os.path,
                "exists",
                side_effect=lambda path: path.endswith(".zip"),
            ),
            self.assertRaises(FileNotFoundError),
        ):
            train.check_load_available(
                "missing_parent",
                "missing_parent.pkl",
                allow_fallback=False,
            )

    def test_recovery_uses_early_cooldown_window(self):
        self.assertEqual(train.BLUE_INVULN_STEPS, 30)
        self.assertEqual(train.BLUE_RECOVER_WINDOW_STEPS, 30)
        self.assertAlmostEqual(train.BLUE_RECOVER_RADIUS, 1.00)

    def test_recovery_requires_escape_outside_radius(self):
        self.assertTrue(
            train.blue_recovery_succeeded(66.0, 0.9, 1.01)
        )
        self.assertFalse(
            train.blue_recovery_succeeded(66.0, 0.9, 0.99)
        )
        self.assertFalse(
            train.blue_recovery_succeeded(66.0, 2.1, 1.8)
        )
        self.assertFalse(
            train.blue_recovery_succeeded(0.0, 1.9, 1.8)
        )

    def test_recovery_window_rewards_useful_separation(self):
        self.assertAlmostEqual(
            train.blue_recovery_window_bonus(66.0, 1.01),
            train.BLUE_RECOVER_BONUS,
        )
        partial = train.blue_recovery_window_bonus(66.0, 0.925)
        self.assertGreater(partial, 0.0)
        self.assertLess(partial, train.BLUE_RECOVER_BONUS)
        self.assertEqual(train.blue_recovery_window_bonus(66.0, 0.84), 0.0)
        self.assertEqual(train.blue_recovery_window_bonus(0.0, 2.0), 0.0)

    def test_post_hit_evasion_rewards_breaking_contact(self):
        self.assertGreater(
            train.blue_post_hit_evasion_reward(1.35, 20),
            train.blue_post_hit_evasion_reward(1.0, 20),
        )
        self.assertGreater(
            train.blue_post_hit_evasion_reward(1.0, 20),
            train.blue_post_hit_evasion_reward(0.7, 20),
        )
        self.assertLess(
            train.blue_post_hit_evasion_reward(0.7, 20),
            0.0,
        )
        self.assertEqual(
            train.blue_post_hit_evasion_reward(0.7, 0),
            0.0,
        )
        self.assertGreater(
            train.blue_post_hit_evasion_reward(0.9, 20, 0.04),
            train.blue_post_hit_evasion_reward(0.9, 20, -0.04),
        )
        self.assertGreater(
            train.blue_post_hit_evasion_reward(0.83, 20),
            0.0,
        )
        self.assertLess(
            train.blue_post_hit_evasion_reward(0.82, 20),
            0.0,
        )

    def test_post_hit_cooldown_bonus_rewards_clearance(self):
        self.assertEqual(
            train.blue_post_hit_cooldown_bonus(
                train.POST_HIT_COOLDOWN_PARTIAL_DIST
            ),
            0.0,
        )
        self.assertAlmostEqual(
            train.blue_post_hit_cooldown_bonus(
                train.POST_HIT_COOLDOWN_SAFE_DIST
            ),
            train.POST_HIT_COOLDOWN_BONUS,
        )
        self.assertGreater(
            train.blue_post_hit_cooldown_bonus(1.20),
            train.blue_post_hit_cooldown_bonus(1.00),
        )

    def test_lateral_speed_ignores_radial_motion(self):
        blue_pos = (1.0, 0.0, 0.0)
        red_pos = (0.0, 0.0, 0.0)
        self.assertAlmostEqual(
            train.blue_lateral_speed((1.0, 1.0, 0.0), blue_pos, red_pos),
            1.0,
        )
        self.assertAlmostEqual(
            train.blue_lateral_speed((2.0, 0.0, 0.0), blue_pos, red_pos),
            0.0,
        )

    def test_near_miss_requires_clean_outward_crossing(self):
        self.assertAlmostEqual(
            train.blue_near_miss_bonus(1.1, 1.4, False),
            train.BLUE_NEAR_MISS_BONUS,
        )
        self.assertEqual(train.blue_near_miss_bonus(1.4, 1.4, False), 0.0)
        self.assertEqual(train.blue_near_miss_bonus(1.1, 1.4, True), 0.0)

    def test_contact_margin_rewards_distance_without_suicide_incentive(self):
        self.assertAlmostEqual(
            train.blue_contact_margin_reward(train.BLUE_CONTACT_MARGIN_START),
            0.0,
        )
        self.assertEqual(train.blue_contact_margin_reward(0.70), 0.0)
        self.assertGreater(
            train.blue_contact_margin_reward(1.35),
            train.blue_contact_margin_reward(0.90),
        )
        self.assertGreater(
            train.blue_contact_margin_reward(1.60),
            train.blue_contact_margin_reward(1.35),
        )
        self.assertAlmostEqual(
            train.blue_contact_margin_reward(
                train.BLUE_CONTACT_MARGIN_TARGET
            ),
            train.BLUE_CONTACT_MARGIN_COEF,
        )
        self.assertEqual(
            train.blue_contact_margin_reward(np.inf),
            0.0,
        )

    def test_open_direction_uses_clearest_horizontal_lidar_ray(self):
        values = np.array([0.30, 0.80, 1.00], dtype=np.float64)
        directions = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        direction, clearance = train.blue_open_lidar_direction(
            values,
            directions,
            horizontal_ray_count=2,
        )
        np.testing.assert_allclose(
            direction,
            [0.0, 1.0, 0.0],
            atol=1e-6,
        )
        self.assertAlmostEqual(clearance, 0.80)

    def test_open_direction_reward_softly_scales_narrow_clearance(self):
        direction = np.array([1.0, 0.0, 0.0])
        weight = 0.12
        self.assertEqual(
            train.blue_open_direction_reward(
                [2.0, 0.0, 0.0],
                direction,
                train.ENCIRCLE_RAY_THRESHOLD,
                1.0,
                weight,
            ),
            0.0,
        )
        at_scale = train.blue_open_direction_reward(
            [2.0, 0.0, 0.0],
            direction,
            0.9,
            train.BLUE_OPEN_DIRECTION_MIN_CLEARANCE,
            weight,
        )
        self.assertGreater(at_scale, 0.0)
        self.assertGreater(
            at_scale,
            train.blue_open_direction_reward(
                [2.0, 0.0, 0.0],
                direction,
                0.9,
                train.BLUE_OPEN_DIRECTION_MIN_CLEARANCE * 0.5,
                weight,
            ),
        )
        self.assertEqual(
            train.blue_open_direction_reward(
                [-2.0, 0.0, 0.0],
                direction,
                0.9,
                1.0,
                weight,
            ),
            0.0,
        )
        aligned = train.blue_open_direction_reward(
            [2.0, 0.0, 0.0],
            direction,
            0.9,
            1.0,
            weight,
        )
        self.assertGreater(aligned, 0.0)
        self.assertGreater(
            aligned,
            train.blue_open_direction_reward(
                [2.0, 0.0, 0.0],
                direction,
                0.65,
                1.0,
                weight,
            ),
        )
        penalized = train.blue_open_direction_reward(
            [-2.0, 0.0, 0.0],
            direction,
            0.9,
            1.0,
            weight,
            penalty_weight=0.30,
        )
        self.assertLess(penalized, 0.0)
        self.assertEqual(
            train.blue_open_direction_reward(
                [0.0, 2.0, 0.0],
                direction,
                0.9,
                1.0,
                weight,
                penalty_weight=0.30,
            ),
            0.0,
        )

    def test_open_direction_pressure_threshold_is_configurable(self):
        args = ([2.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.35, 1.0, 0.12)
        self.assertEqual(
            train.blue_open_direction_reward(
                *args,
                pressure_threshold=0.50,
            ),
            0.0,
        )
        self.assertGreater(
            train.blue_open_direction_reward(
                *args,
                pressure_threshold=0.25,
            ),
            0.0,
        )

    def test_open_clearance_progress_reward_requires_high_pressure(self):
        weight = 0.40
        reward = train.blue_open_clearance_progress_reward(
            0.55,
            0.25,
            0.90,
            weight,
        )
        self.assertGreater(reward, 0.0)
        self.assertEqual(
            train.blue_open_clearance_progress_reward(
                0.55,
                0.25,
                train.BLUE_OPEN_DIRECTION_PRESSURE_THRESHOLD,
                weight,
            ),
            0.0,
        )
        self.assertLess(
            train.blue_open_clearance_progress_reward(
                0.25,
                0.55,
                0.90,
                weight,
            ),
            0.0,
        )
        self.assertEqual(
            train.blue_open_clearance_progress_reward(
                0.55,
                np.nan,
                0.90,
                weight,
            ),
            0.0,
        )

    def test_dense_open_scan_excludes_blue_body(self):
        env = train.EscapeMasterEnv(seed=23, scenario_mode="normal")
        env.set_curriculum_stage(9)
        env.reset()
        position = env.data.xpos[env.blue_id].copy()
        raw_lidar = env._get_lidar_data(
            position,
            exclude_body=env.blue_id,
        )
        scan = env._get_open_direction_scan(position)
        self.assertGreater(float(np.max(raw_lidar)), 0.20)
        self.assertGreater(float(np.max(scan)), 0.20)
        direction, clearance = train.blue_open_lidar_direction(
            scan,
            env.open_direction_scan_directions,
            horizontal_ray_count=train.BLUE_OPEN_DIRECTION_SCAN_RAYS,
        )
        best_index = int(np.argmax(scan))
        np.testing.assert_allclose(
            direction,
            env.open_direction_scan_directions[best_index],
            atol=1e-6,
        )
        self.assertAlmostEqual(clearance, float(scan[best_index]))

    def test_blue_observation_lidar_excludes_blue_body(self):
        env = train.EscapeMasterEnv(seed=29, scenario_mode="normal")
        env.set_curriculum_stage(9)
        env.reset()
        observation = env._get_blue_obs()
        lidar = observation[
            train.BLUE_LIDAR_START:train.BLUE_LIDAR_END
        ]
        self.assertEqual(lidar.shape, (train.LIDAR_RAYS,))
        self.assertGreater(float(np.max(lidar)), 0.20)

    def test_vertical_lidar_clearance_follows_motion_direction(self):
        values = np.array([0.10, 0.75, 0.35], dtype=np.float64)
        directions = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
        self.assertAlmostEqual(
            train.blue_vertical_lidar_clearance(
                values,
                directions,
                vertical_velocity=1.0,
            ),
            0.75,
        )
        self.assertAlmostEqual(
            train.blue_vertical_lidar_clearance(
                values,
                directions,
                vertical_velocity=-1.0,
            ),
            0.35,
        )
        self.assertEqual(
            train.blue_vertical_lidar_clearance(
                values,
                directions,
                vertical_velocity=0.0,
            ),
            0.0,
        )

    def test_vertical_evasion_reward_requires_pressure_distance_and_gap(self):
        args = (
            [0.0, 0.0, 0.8],
            1.30,
            0.80,
            0.45,
            0.10,
        )
        reward = train.blue_vertical_evasion_reward(*args)
        self.assertGreater(reward, 0.0)
        self.assertEqual(
            train.blue_vertical_evasion_reward(
                [0.0, 0.0, 0.0],
                *args[1:],
            ),
            0.0,
        )
        self.assertEqual(
            train.blue_vertical_evasion_reward(
                args[0],
                2.50,
                *args[2:],
            ),
            0.0,
        )
        self.assertEqual(
            train.blue_vertical_evasion_reward(
                args[0],
                args[1],
                0.30,
                *args[3:],
            ),
            0.0,
        )
        self.assertEqual(
            train.blue_vertical_evasion_reward(
                args[0],
                args[1],
                args[2],
                0.0,
                args[4],
            ),
            0.0,
        )

    def test_vertical_safe_evasion_moves_inward_near_boundaries(self):
        weight = 0.10
        common = dict(
            min_dist=1.20,
            encircle_pressure=0.80,
            weight=weight,
            boundary_danger_dist=0.85,
        )
        near_ceiling = [
            0.0,
            0.0,
            train.CEILING_CENTER_LIMIT - 0.10,
        ]
        self.assertGreater(
            train.blue_vertical_safe_evasion_reward(
                near_ceiling,
                [0.0, 0.0, -1.5],
                near_ceiling,
                **common,
            ),
            0.0,
        )
        self.assertEqual(
            train.blue_vertical_safe_evasion_reward(
                near_ceiling,
                [0.0, 0.0, 1.5],
                near_ceiling,
                **common,
            ),
            0.0,
        )

        near_floor = [
            0.0,
            0.0,
            train.FLOOR_CENTER_LIMIT + 0.10,
        ]
        self.assertGreater(
            train.blue_vertical_safe_evasion_reward(
                near_floor,
                [0.0, 0.0, 1.5],
                near_floor,
                **common,
            ),
            0.0,
        )
        self.assertEqual(
            train.blue_vertical_safe_evasion_reward(
                near_floor,
                [0.0, 0.0, -1.5],
                near_floor,
                **common,
            ),
            0.0,
        )

    def test_vertical_safe_evasion_avoids_nearest_pursuer_away_from_walls(
        self,
    ):
        weight = 0.10
        common = dict(
            min_dist=1.20,
            encircle_pressure=0.80,
            weight=weight,
            boundary_danger_dist=0.85,
            red_bias_dist=0.20,
        )
        blue_position = [0.0, 0.0, 2.90]
        red_above = [0.0, 0.0, 3.50]
        self.assertGreater(
            train.blue_vertical_safe_evasion_reward(
                blue_position,
                [0.0, 0.0, -1.5],
                red_above,
                **common,
            ),
            0.0,
        )
        self.assertEqual(
            train.blue_vertical_safe_evasion_reward(
                blue_position,
                [0.0, 0.0, 1.5],
                red_above,
                **common,
            ),
            0.0,
        )

        red_below = [0.0, 0.0, 2.30]
        self.assertGreater(
            train.blue_vertical_safe_evasion_reward(
                blue_position,
                [0.0, 0.0, 1.5],
                red_below,
                **common,
            ),
            0.0,
        )
        self.assertEqual(
            train.blue_vertical_safe_evasion_reward(
                blue_position,
                [0.0, 0.0, -1.5],
                red_below,
                **common,
            ),
            0.0,
        )

    def test_vertical_safe_evasion_uses_center_when_pursuer_is_aligned(
        self,
    ):
        common = dict(
            min_dist=1.20,
            encircle_pressure=0.80,
            weight=0.10,
            boundary_danger_dist=0.85,
            red_bias_dist=0.20,
        )
        blue_position = [0.0, 0.0, 2.60]
        aligned_red = [0.0, 0.0, 2.55]
        self.assertGreater(
            train.blue_vertical_safe_evasion_reward(
                blue_position,
                [0.0, 0.0, 1.5],
                aligned_red,
                **common,
            ),
            0.0,
        )
        self.assertEqual(
            train.blue_vertical_safe_evasion_reward(
                blue_position,
                [0.0, 0.0, -1.5],
                aligned_red,
                **common,
            ),
            0.0,
        )

    def test_vertical_boundary_penalty_scales_near_walls(self):
        weight = 0.05
        danger_dist = 0.85
        at_ceiling = [0.0, 0.0, train.CEILING_CENTER_LIMIT]
        near_ceiling = [
            0.0,
            0.0,
            train.CEILING_CENTER_LIMIT - danger_dist * 0.5,
        ]
        centered = [0.0, 0.0, 2.90]
        self.assertAlmostEqual(
            train.blue_vertical_boundary_penalty(
                at_ceiling,
                weight,
                danger_dist,
            ),
            -weight,
        )
        self.assertLess(
            train.blue_vertical_boundary_penalty(
                near_ceiling,
                weight,
                danger_dist,
            ),
            0.0,
        )
        self.assertEqual(
            train.blue_vertical_boundary_penalty(
                centered,
                weight,
                danger_dist,
            ),
            0.0,
        )
        self.assertEqual(
            train.blue_vertical_boundary_penalty(
                at_ceiling,
                0.0,
                danger_dist,
            ),
            0.0,
        )

    def test_emergency_breakout_rewards_visible_separation_gain_once(self):
        reward = train.blue_emergency_breakout_reward(
            1.05,
            1.18,
            0.85,
            0.40,
            0.20,
        )
        self.assertGreater(reward, 0.0)
        self.assertEqual(
            train.blue_emergency_breakout_reward(
                1.18,
                1.05,
                0.85,
                0.40,
                0.20,
            ),
            0.0,
        )
        self.assertEqual(
            train.blue_emergency_breakout_reward(
                1.05,
                1.18,
                0.85,
                0.0,
                0.20,
            ),
            0.0,
        )
        self.assertEqual(
            train.blue_emergency_breakout_bonus(
                1.50,
                0.85,
                was_armed=False,
                weight=8.0,
            ),
            0.0,
        )
        self.assertAlmostEqual(
            train.blue_emergency_breakout_bonus(
                1.50,
                0.85,
                was_armed=True,
                weight=8.0,
            ),
            8.0,
        )

    def test_reset_clears_emergency_breakout_armed(self):
        env = train.EscapeMasterEnv(seed=31, scenario_mode="normal")
        env.set_curriculum_stage(9)
        env.reset()
        env.emergency_breakout_armed = True
        env.reset()
        self.assertFalse(env.emergency_breakout_armed)

    def test_center_reward_peaks_at_center_and_ignores_height(self):
        weight = 0.08
        radius = 3.0
        self.assertAlmostEqual(
            train.blue_center_reward([0.0, 0.0, 3.0], weight, radius),
            weight,
        )
        self.assertGreater(
            train.blue_center_reward([0.5, 0.0, 0.0], weight, radius),
            train.blue_center_reward([2.0, 0.0, 0.0], weight, radius),
        )
        self.assertEqual(
            train.blue_center_reward([radius, 0.0, 0.0], weight, radius),
            0.0,
        )
        self.assertEqual(
            train.blue_center_reward([0.0, 0.0, 0.0], weight, 0.0),
            0.0,
        )
        self.assertGreater(
            train.blue_center_reward(
                [0.0, 0.0, 0.0],
                weight,
                radius,
                encircle_pressure=0.25,
            ),
            0.0,
        )
        self.assertEqual(
            train.blue_center_reward(
                [0.0, 0.0, 0.0],
                weight,
                radius,
                encircle_pressure=0.75,
            ),
            0.0,
        )

    def test_new_dense_rewards_are_disabled_by_default(self):
        self.assertEqual(train.BLUE_OPEN_DIRECTION_WEIGHT, 0.0)
        self.assertEqual(train.BLUE_OPEN_DIRECTION_PENALTY_WEIGHT, 0.0)
        self.assertEqual(
            train.BLUE_OPEN_DIRECTION_PROGRESS_WEIGHT,
            0.0,
        )
        self.assertEqual(
            train.BLUE_OPEN_DIRECTION_PRESSURE_THRESHOLD,
            train.ENCIRCLE_RAY_THRESHOLD,
        )
        self.assertEqual(train.BLUE_CENTER_REWARD_WEIGHT, 0.0)
        self.assertEqual(train.BLUE_VERTICAL_EVASION_WEIGHT, 0.0)
        self.assertEqual(train.BLUE_VERTICAL_SAFE_EVASION_WEIGHT, 0.0)
        self.assertEqual(
            train.BLUE_VERTICAL_BOUNDARY_PENALTY_WEIGHT,
            0.0,
        )
        self.assertEqual(train.BLUE_EMERGENCY_BREAKOUT_WEIGHT, 0.0)
        self.assertEqual(
            train.BLUE_EMERGENCY_BREAKOUT_EVENT_BONUS,
            0.0,
        )
        env = train.EscapeMasterEnv(seed=17)
        self.assertIn("open_direction", env.reward_accum)
        self.assertIn("open_direction_progress", env.reward_accum)
        self.assertIn("center", env.reward_accum)
        self.assertIn("vertical_safe_evasion", env.reward_accum)
        self.assertIn("vertical_boundary", env.reward_accum)
        self.assertIn("vertical_evasion", env.reward_accum)
        self.assertIn("emergency_breakout", env.reward_accum)
        self.assertIn("breakout_event", env.reward_accum)

    def test_checkpoint_gate_requires_fixed_rule_competence(self):
        self.assertGreaterEqual(train.CHECKPOINT_MIN_OVERALL_RATE, 0.45)
        self.assertGreaterEqual(
            train.CHECKPOINT_POLICY_MIN_RATES["fixed"],
            0.65,
        )

    def test_normal_scenario_starts_at_full_hp(self):
        env = train.EscapeMasterEnv(seed=11, scenario_mode="normal")
        env.set_curriculum_stage(9)
        for _ in range(4):
            env.reset()
            self.assertFalse(env.is_pressure_episode)
            self.assertFalse(env.is_corner_episode)
            self.assertEqual(env.blue_hp, train.BLUE_MAX_HP)
            self.assertEqual(env.blue_hit_count, 0)
            self.assertEqual(env.blue_invuln_counter, 0)

    def test_uniform_red_spawn_uses_whole_arena(self):
        env = train.EscapeMasterEnv(
            seed=13,
            scenario_mode="mixed",
            red_spawn_distribution="uniform",
            special_obstacle_reduction=0,
        )
        env.set_curriculum_stage(9)
        nearest_distances = []
        for _ in range(12):
            env.reset()
            blue_pos = env.data.xpos[env.blue_id]
            red_distances = [
                float(np.linalg.norm(env.data.xpos[rid] - blue_pos))
                for idx, rid in enumerate(env.red_ids)
                if not env.agent_dead[idx]
            ]
            self.assertEqual(len(red_distances), 3)
            self.assertGreaterEqual(min(red_distances), 3.49)
            nearest_distances.append(min(red_distances))
        self.assertGreater(float(np.mean(nearest_distances)), 4.5)

    def test_special_obstacle_reduction_controls_requested_count(self):
        default_env = train.EscapeMasterEnv(
            seed=17,
            scenario_mode="pressure",
        )
        default_env.set_curriculum_stage(9)
        default_env.reset()
        self.assertEqual(
            default_env.obstacle_stats["requested"],
            5,
        )

        full_env = train.EscapeMasterEnv(
            seed=17,
            scenario_mode="pressure",
            special_obstacle_reduction=0,
        )
        full_env.set_curriculum_stage(9)
        full_env.reset()
        self.assertEqual(full_env.obstacle_stats["requested"], 8)
        self.assertGreaterEqual(len(full_env.active_obstacles), 7)

    def test_pressure_scenario_can_start_at_full_hp(self):
        self.assertIn(100.0, train.PRESSURE_TRAIN_START_HP)
        self.assertEqual(
            len(train.PRESSURE_TRAIN_START_HP),
            len(train.PRESSURE_TRAIN_START_HP_PROBS),
        )
        self.assertAlmostEqual(
            sum(train.PRESSURE_TRAIN_START_HP_PROBS),
            1.0,
        )
        env = train.EscapeMasterEnv(seed=19, scenario_mode="pressure")
        env.set_curriculum_stage(9)
        for _ in range(8):
            env.reset()
            self.assertTrue(env.is_pressure_episode)
            self.assertIn(env.blue_hp, train.PRESSURE_TRAIN_START_HP)
            if env.blue_hp == train.BLUE_MAX_HP:
                self.assertEqual(env.blue_hit_count, 0)
                self.assertEqual(env.blue_invuln_counter, 0)
                break
        else:
            self.fail("pressure curriculum did not produce a full-HP start")

    def test_post_hit_scenario_starts_before_third_contact(self):
        self.assertAlmostEqual(train.POST_HIT_TRAIN_START_HP, 32.0)
        self.assertIn("post_hit", train.SCENARIO_MODES)
        env = train.EscapeMasterEnv(seed=23, scenario_mode="post_hit")
        env.set_curriculum_stage(9)
        remaining_values = set()
        for _ in range(24):
            env.reset()
            self.assertTrue(env.is_post_hit_episode)
            self.assertFalse(env.is_pressure_episode)
            self.assertFalse(env.is_corner_episode)
            self.assertAlmostEqual(
                env.blue_hp,
                train.POST_HIT_TRAIN_START_HP,
            )
            self.assertEqual(env.blue_hit_count, 2)
            self.assertGreaterEqual(env.blue_invuln_counter, 1)
            self.assertLessEqual(
                env.blue_invuln_counter,
                train.BLUE_INVULN_STEPS,
            )
            remaining_values.add(env.blue_invuln_counter)
        self.assertGreater(len(remaining_values), 8)
        self.assertGreater(
            env.step_count,
            0,
            "post-hit starts must match the late-episode time feature",
        )

    def test_mixed_post_hit_curriculum_varies_difficulty(self):
        self.assertAlmostEqual(
            sum(train.POST_HIT_TRAIN_PROFILE_PROBS),
            1.0,
        )
        env = train.EscapeMasterEnv(seed=29, scenario_mode="mixed")
        env.set_curriculum_stage(9)
        difficulties = set()
        for _ in range(40):
            _, _, _, _, _, difficulty = env._reset_post_hit_scenario(
                3,
                training_curriculum=True,
            )
            difficulties.add(difficulty)
        self.assertEqual(difficulties, {"easy", "medium", "hard"})

    def test_teacher_candidate_directions_are_unit_vectors(self):
        directions = train.EscapeMasterEnv._teacher_candidate_directions()
        self.assertEqual(directions.shape, (train.TEACHER_DIRECTION_COUNT, 3))
        np.testing.assert_allclose(
            np.linalg.norm(directions, axis=1),
            1.0,
            atol=1e-6,
        )

    def test_teacher_uses_long_horizon_and_dense_directions(self):
        self.assertGreaterEqual(train.TEACHER_HORIZON_STEPS, 96)
        self.assertGreaterEqual(train.TEACHER_DIRECTION_COUNT, 128)
        self.assertGreater(train.TEACHER_ACTION_NORM_LOSS_WEIGHT, 0.0)
        self.assertGreater(train.TEACHER_SCREEN_STEPS, 0)
        self.assertGreater(train.TEACHER_CLOSED_LOOP_BEAMS, 1)
        self.assertGreater(train.TEACHER_REPLAN_STEPS, 0)

    def test_teacher_local_directions_include_heading_and_turns(self):
        headings = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        directions = train.EscapeMasterEnv._teacher_local_directions(
            headings
        )
        expected_options = (
            1 + 2 * 2 * len(train.TEACHER_LOCAL_TURN_DEGREES)
        )
        self.assertEqual(
            directions.shape,
            (headings.shape[0], expected_options, 3),
        )
        np.testing.assert_allclose(
            directions[:, 0],
            headings,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            np.linalg.norm(directions, axis=2),
            1.0,
            atol=1e-6,
        )

    def test_teacher_trajectory_score_penalizes_contact(self):
        clean = np.full((8, 1), 1.2)
        contact = np.full((8, 1), 0.70)
        gaps = np.full((8, 1), 0.5)
        walls = np.full((8, 1), 1.0)
        clean_score = train.EscapeMasterEnv._teacher_trajectory_score(
            clean,
            gaps,
            walls,
        )[0]
        contact_score = train.EscapeMasterEnv._teacher_trajectory_score(
            contact,
            gaps,
            walls,
        )[0]
        self.assertGreater(clean_score, contact_score + 100.0)

    def test_teacher_pretraining_has_independent_budget(self):
        self.assertGreaterEqual(train.TEACHER_PRETRAIN_EPOCHS, 120)
        self.assertGreaterEqual(train.TEACHER_PRETRAIN_MIN_EPOCHS, 30)
        self.assertGreaterEqual(train.TEACHER_PRETRAIN_STEPS, 0)
        self.assertGreaterEqual(
            train.TEACHER_PRETRAIN_DAGGER_ROUNDS,
            0,
        )
        self.assertGreater(train.TEACHER_PRETRAIN_LR, train.TEACHER_BC_LR)
        self.assertLessEqual(train.TEACHER_BC_INTERVAL_UPDATES, 8)
        self.assertLessEqual(
            train.TEACHER_PRETRAIN_TARGET_MSE,
            0.015,
        )
        self.assertLessEqual(
            train.TEACHER_PRETRAIN_TARGET_ACTION_MSE,
            0.008,
        )
        self.assertLessEqual(
            train.TEACHER_PRETRAIN_TARGET_NORM_MSE,
            0.004,
        )
        self.assertGreaterEqual(
            train.TEACHER_ACTION_NORM_LOSS_WEIGHT,
            5.0,
        )
        self.assertGreaterEqual(
            train.TEACHER_BC_BUFFER_MAX_SAMPLES,
            train.TEACHER_BC_MIN_SAMPLES,
        )

    def test_teacher_risk_weights_emphasize_dangerous_states(self):
        safe_obs = np.zeros(train.BLUE_TOTAL_OBS_DIM, dtype=np.float32)
        safe_obs[
            train.BLUE_RED_DIST_START:train.BLUE_RED_DIST_END
        ] = 1.0
        safe_obs[
            train.BLUE_BOUNDARY_START:train.BLUE_BOUNDARY_END
        ] = 1.0
        safe_obs[train.BLUE_HP_INDEX] = 1.0

        dangerous_obs = safe_obs.copy()
        dangerous_obs[
            train.BLUE_RED_DIST_START:train.BLUE_RED_DIST_END
        ] = 0.08
        dangerous_obs[
            train.BLUE_BOUNDARY_START:train.BLUE_BOUNDARY_END
        ] = 0.03
        dangerous_obs[train.BLUE_HP_INDEX] = 0.20

        weights = train.teacher_observation_weights(
            np.stack([safe_obs, dangerous_obs])
        )
        self.assertEqual(weights.shape, (2,))
        self.assertGreaterEqual(float(weights.min()), 0.25)
        self.assertLessEqual(float(weights.max()), 8.0)
        self.assertGreater(float(weights[1]), 4.0 * float(weights[0]))

    def test_teacher_metrics_use_clipped_executed_actions(self):
        metrics = train.teacher_executed_action_metrics(
            [[1000.0, 0.0, 0.0]],
            [[0.0, 1.0, 0.0]],
        )
        self.assertAlmostEqual(
            metrics["direction_mse"],
            2.0 / 3.0,
            places=6,
        )
        self.assertAlmostEqual(
            metrics["action_mse"],
            2.0 / 3.0,
            places=6,
        )
        self.assertAlmostEqual(metrics["executed_norm_mse"], 0.0)
        self.assertGreater(metrics["raw_norm_mse"], 900_000.0)
        self.assertAlmostEqual(metrics["mean_raw_norm"], 1000.0)

    def test_teacher_danger_states_do_not_retain_student_action(self):
        env = train.EscapeMasterEnv(seed=31)
        env.is_pressure_episode = True
        self.assertEqual(env._teacher_student_retention_margin(), 0.0)
        env.is_pressure_episode = False
        env.is_post_hit_episode = True
        self.assertEqual(env._teacher_student_retention_margin(), 0.0)
        env.is_post_hit_episode = False
        env.is_corner_episode = True
        self.assertEqual(
            env._teacher_student_retention_margin(),
            train.TEACHER_STUDENT_CORNER_RETENTION_MARGIN,
        )
        env.is_corner_episode = False
        self.assertEqual(
            env._teacher_student_retention_margin(),
            train.TEACHER_STUDENT_RETENTION_MARGIN,
        )

    def test_teacher_simulation_matches_fixed_straight_chase(self):
        sim_blue = np.array([[0.0, 0.0, 1.0]])
        sim_red = np.array([[
            [1.1, 0.0, 1.0],
            [0.0, 2.0, 1.0],
        ]])
        directions = np.array([[1.0, 0.0, 0.0]])
        _, updated_red, _, _, _ = (
            train.EscapeMasterEnv._advance_teacher_simulation(
                sim_blue,
                sim_red,
                directions,
                blue_delta=0.02,
                red_delta=0.02,
                limit=train.WALL_INNER_CENTER_LIMIT,
                steps=1,
            )
        )
        # Fixed-pursuer mode uses the Stage-1 L1 chase for every red. The
        # teacher must not simulate L3 prediction or L4 flanking here.
        self.assertAlmostEqual(
            updated_red[0, 0, 0],
            sim_red[0, 0, 0] - 0.02,
            places=12,
        )
        self.assertAlmostEqual(
            updated_red[0, 0, 1],
            sim_red[0, 0, 1],
            places=12,
        )
        blue_after_step = sim_blue + directions * 0.02
        expected_second = (
            sim_red[0, 1]
            + (
                blue_after_step[0] - sim_red[0, 1]
            )
            / np.linalg.norm(
                blue_after_step[0] - sim_red[0, 1]
            )
            * 0.02
        )
        np.testing.assert_allclose(
            updated_red[0, 1],
            expected_second,
            atol=1e-12,
        )

    def _make_teacher_model(self):
        env = DummyVecEnv([lambda: _StaticEscapeEnv()])
        model = train.TeacherGuidedPPO(
            "MlpPolicy",
            env,
            n_steps=16,
            batch_size=8,
            device="cpu",
        )
        return model

    def test_action_log_std_reset_and_clamp_preserve_action_mean(self):
        model = self._make_teacher_model()
        try:
            rng = np.random.default_rng(23)
            observations = rng.normal(
                size=(8, train.BLUE_TOTAL_OBS_DIM)
            ).astype(np.float32)
            with th.no_grad():
                model.policy.log_std.fill_(6.0)
                before, _, _ = model.policy(
                    th.as_tensor(observations),
                    deterministic=True,
                )
                model.reset_action_log_std(0.25)
                after, _, _ = model.policy(
                    th.as_tensor(observations),
                    deterministic=True,
                )
            self.assertTrue(
                th.allclose(before, after, atol=1e-6)
            )
            self.assertTrue(
                th.all(model.policy.log_std == 0.25)
            )

            with th.no_grad():
                model.policy.log_std.fill_(8.0)
            model.clamp_action_log_std()
            self.assertTrue(
                th.all(model.policy.log_std <= model.log_std_max)
            )
            with th.no_grad():
                model.policy.log_std.fill_(-8.0)
            model.clamp_action_log_std()
            self.assertTrue(
                th.all(model.policy.log_std >= model.log_std_min)
            )
        finally:
            model.get_env().close()

    def test_dagger_does_not_modify_ppo_optimizer(self):
        model = self._make_teacher_model()
        try:
            optimizer = model.policy.optimizer
            for group in optimizer.param_groups:
                group["lr"] = 4.2e-4
            first_param = next(iter(model.policy.parameters()))
            optimizer.state[first_param]["teacher_sentinel"] = th.tensor(
                17.0
            )
            rng = np.random.default_rng(37)
            observations = rng.normal(
                size=(16, train.BLUE_TOTAL_OBS_DIM)
            ).astype(np.float32)
            actions = rng.normal(size=(16, 3)).astype(np.float32)
            actions /= np.maximum(
                np.linalg.norm(actions, axis=1, keepdims=True),
                1e-6,
            )
            model._teacher_supervised_update(
                observations,
                actions,
                epochs=1,
                learning_rate=1.0e-3,
                min_epochs=1,
            )
            self.assertEqual(
                [group["lr"] for group in optimizer.param_groups],
                [4.2e-4],
            )
            self.assertEqual(
                float(optimizer.state[first_param]["teacher_sentinel"]),
                17.0,
            )
        finally:
            model.get_env().close()

    def test_dagger_rolls_back_update_without_direction_improvement(self):
        model = self._make_teacher_model()
        try:
            fixed_action = th.tensor([1.0, 0.0, 0.0])

            def fixed_forward(obs, deterministic=False):
                features = model.policy.mlp_extractor(obs)[0]
                action = features[:, :3] * 0.0 + fixed_action
                return action, None, None

            model.policy.forward = fixed_forward
            before = {
                key: value.detach().clone()
                for key, value in model.policy.state_dict().items()
            }
            rng = np.random.default_rng(41)
            observations = rng.normal(
                size=(16, train.BLUE_TOTAL_OBS_DIM)
            ).astype(np.float32)
            actions = np.tile([0.0, 1.0, 0.0], (16, 1)).astype(
                np.float32
            )
            final_direction = model._teacher_supervised_update(
                observations,
                actions,
                epochs=2,
                learning_rate=1.0e-3,
                min_epochs=1,
            )
            self.assertAlmostEqual(
                final_direction,
                2.0 / 3.0,
                places=6,
            )
            for key, value in model.policy.state_dict().items():
                self.assertTrue(
                    th.equal(value, before[key]),
                    msg=f"rolled-back parameter changed: {key}",
                )
        finally:
            model.get_env().close()

    def test_teacher_escapes_ahead_of_nearest_fixed_pursuer(self):
        env = train.EscapeMasterEnv(seed=7)
        env.curriculum.stage = 9
        env.agent_dead[:] = [False, True, True]

        def set_position(body_id, position):
            address = env.model.jnt_qposadr[
                env.model.body_jntadr[body_id]
            ]
            env.data.qpos[address:address + 3] = position

        set_position(env.blue_id, [0.0, 0.0, 1.0])
        set_position(env.red_ids[0], [1.0, 0.0, 1.0])
        mujoco.mj_forward(env.model, env.data)

        action = env._compute_escape_teacher_action(9)
        nearest_away = np.array([-1.0, 0.0, 0.0])
        self.assertGreater(float(np.dot(action, nearest_away)), 0.70)

    def test_teacher_retains_an_equally_safe_student_action(self):
        env = train.EscapeMasterEnv(seed=11)
        env.curriculum.stage = 9
        env.agent_dead[:] = [False, True, True]

        def set_position(body_id, position):
            address = env.model.jnt_qposadr[
                env.model.body_jntadr[body_id]
            ]
            env.data.qpos[address:address + 3] = position

        set_position(env.blue_id, [0.0, 0.0, 1.0])
        set_position(env.red_ids[0], [1.0, 0.0, 1.0])
        mujoco.mj_forward(env.model, env.data)

        teacher_action = env._compute_escape_teacher_action(9)
        retained_action = env._compute_escape_teacher_action(
            9,
            student_action=teacher_action,
        )
        np.testing.assert_allclose(
            retained_action,
            teacher_action,
            atol=1e-6,
        )

    def test_teacher_rejects_a_clearly_unsafe_student_action(self):
        env = train.EscapeMasterEnv(seed=13)
        env.curriculum.stage = 9
        env.agent_dead[:] = [False, True, True]

        def set_position(body_id, position):
            address = env.model.jnt_qposadr[
                env.model.body_jntadr[body_id]
            ]
            env.data.qpos[address:address + 3] = position

        set_position(env.blue_id, [0.0, 0.0, 1.0])
        set_position(env.red_ids[0], [1.0, 0.0, 1.0])
        mujoco.mj_forward(env.model, env.data)

        toward_red = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        action = env._compute_escape_teacher_action(
            9,
            student_action=toward_red,
        )
        self.assertLess(float(np.dot(action, toward_red)), 0.50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
