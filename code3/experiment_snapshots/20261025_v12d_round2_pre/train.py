import argparse
import os
import time
import threading
import datetime
from typing import Optional, List, Dict
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import numpy as np
import mujoco
import torch as th
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

# ============================================================
# 1. 路径与全局常量
# ============================================================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT_DIR, "model")
GRAPH_DIR = os.path.join(ROOT_DIR, "graph")
PROJECT_DIR = os.path.dirname(ROOT_DIR)
PURSUIT_MODEL_DIR = os.path.join(PROJECT_DIR, "code", "model")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)

RED_MODEL_NAME = None
RED_VECNORM_NAME = None
RED_FALLBACK_MODEL_NAME = None
RED_FALLBACK_VECNORM_NAME = (
    None
)

SOURCE_TAG = "lidar_escape_v1"
OUTPUT_TAG = "code3_lidar_escape_v1"

LOAD_TAG = "rule_pool_v2_best"
LOAD_MODEL_NAME = None
LOAD_VECNORM_NAME = None
DEFAULT_LOAD_MODEL_NAME = LOAD_MODEL_NAME
DEFAULT_LOAD_VECNORM_NAME = LOAD_VECNORM_NAME

FALLBACK_LOAD_TAG = None
FALLBACK_LOAD_MODEL_NAME = None
FALLBACK_LOAD_VECNORM_NAME = None

RED_POLICY_MAPPO_PROB = 0.0
RED_POLICY_RULE_PROB = 0.45
RED_POLICY_RANDOM_PROB = 0.0
RED_POLICY_FIXED_PROB = 0.55
RED_POLICY_MODES = ("mappo", "rule", "random", "fixed")
SUPPORTED_RED_POLICY_MODES = RED_POLICY_MODES
FORCE_RED_POLICY_MODE = None
# Equal-speed L1-L4 pursuit is effectively unavoidable in a closed arena:
# prediction and flanking remove nearly every escape route. Keep the rule
# behavior but give the learned escaper a small, learnable speed advantage.
RULE_PURSUER_SPEED_RATIO = 0.72
FIXED_PURSUER_SPEED_RATIO = 0.88
USE_STRATIFIED_POLICIES = True


class StratifiedPolicySampler:
    """Thread-safe quota scheduler for pursuer-policy mixtures."""

    def __init__(
        self,
        modes,
        probabilities,
        cycle_steps,
        seed=0,
    ):
        self.modes = tuple(modes)
        probs = np.asarray(probabilities, dtype=np.float64)
        if len(self.modes) != len(probs):
            raise ValueError("Policy modes and probabilities must align")
        if cycle_steps <= 0:
            raise ValueError("cycle_steps must be positive")
        if np.any(probs < 0.0) or probs.sum() <= 0.0:
            raise ValueError("Policy probabilities must be non-negative")

        probs = probs / probs.sum()
        raw = probs * cycle_steps
        quotas = np.floor(raw).astype(np.int64)
        remainder = cycle_steps - int(quotas.sum())
        if remainder > 0:
            order = np.argsort(-(raw - quotas), kind="stable")
            quotas[order[:remainder]] += 1

        events = []
        for idx, quota in enumerate(quotas):
            for slot in range(int(quota)):
                position = (slot + 0.5) / max(1, int(quota))
                events.append((position, idx))
        events.sort(key=lambda item: (item[0], item[1]))
        self.cycle = tuple(self.modes[idx] for _, idx in events)
        if not self.cycle:
            raise ValueError("Policy sampler cycle cannot be empty")

        self._rng = np.random.default_rng(seed)
        self._cursor = int(self._rng.integers(0, len(self.cycle)))
        self._lock = threading.Lock()
        self.counts = {mode: 0 for mode in self.modes}

    def next(self):
        with self._lock:
            mode = self.cycle[self._cursor]
            self._cursor = (self._cursor + 1) % len(self.cycle)
            self.counts[mode] += 1
            return mode


def build_policy_sampler(
    modes,
    probabilities,
    cycle_steps,
    seed,
    mappo_available,
):
    active_modes = []
    active_probs = []
    for mode, prob in zip(modes, probabilities):
        if mode == "mappo" and not mappo_available:
            continue
        if prob <= 0.0:
            continue
        active_modes.append(mode)
        active_probs.append(float(prob))
    if len(active_modes) <= 1:
        return None
    return StratifiedPolicySampler(
        active_modes,
        active_probs,
        cycle_steps=cycle_steps,
        seed=seed,
    )

NUM_SIMS = 8
MAX_OBSTACLES = 12
NUM_AGENTS = 3
MAX_STEPS = 1200
MIN_START_DISTANCE = 3.5
RED_SPEED_LIMIT = 2.0
BLUE_SPEED_LIMIT = RED_SPEED_LIMIT
CLAMP_BODY_SPEEDS = True
AGENT_RADIUS = 0.35
LIDAR_MAX_RANGE = 10.0
# A 64-ray sensor is dense enough that a visible blue sphere can actually be
# detected without handing the pursuer its global position.
LIDAR_RAYS = 64
DT = 0.02
BLUE_TRACK_MEMORY_STEPS = 100

BLUE_LOCAL_DIM = 3 + 3 * NUM_AGENTS + 3 * NUM_AGENTS + NUM_AGENTS + NUM_AGENTS + LIDAR_RAYS + 1 + 4 + 2
BLUE_GLOBAL_DIM = NUM_AGENTS * 6 + MAX_OBSTACLES * 3
BLUE_TOTAL_OBS_DIM = BLUE_LOCAL_DIM + BLUE_GLOBAL_DIM
BLUE_RED_DIST_START = 3 * NUM_AGENTS * 2 + 3
BLUE_RED_DIST_END = BLUE_RED_DIST_START + NUM_AGENTS
BLUE_BOUNDARY_START = (
    BLUE_RED_DIST_END + NUM_AGENTS + LIDAR_RAYS + 1
)
BLUE_BOUNDARY_END = BLUE_BOUNDARY_START + 4
BLUE_HP_INDEX = BLUE_BOUNDARY_END
# Pursuer observation layout:
# velocity, teammate relative positions, heading, time, lidar,
# blue-visible flag, remembered relative position/velocity/distance, age.
RED_LIDAR_START = 3 + 3 * (NUM_AGENTS - 1) + 2 + 1
RED_LIDAR_END = RED_LIDAR_START + LIDAR_RAYS
RED_BLUE_VISIBLE_INDEX = RED_LIDAR_END
RED_BLUE_REL_START = RED_BLUE_VISIBLE_INDEX + 1
RED_BLUE_REL_END = RED_BLUE_REL_START + 3
RED_BLUE_VEL_START = RED_BLUE_REL_END
RED_BLUE_VEL_END = RED_BLUE_VEL_START + 3
RED_BLUE_DIST_INDEX = RED_BLUE_VEL_END
RED_MEMORY_AGE_INDEX = RED_BLUE_DIST_INDEX + 1
RED_TOTAL_OBS_DIM = RED_MEMORY_AGE_INDEX + 1

WALL_INNER_CENTER_LIMIT = 10.0 - 0.5 - AGENT_RADIUS
CEILING_CENTER_LIMIT = 5.5 - 0.1 - AGENT_RADIUS
FLOOR_CENTER_LIMIT = AGENT_RADIUS

SAFETY_WARN_CLEARANCE = 1.00
SAFETY_CONTACT_CLEARANCE = 0.05
SAFETY_INFLUENCE_RANGE = 0.30
HARD_CONSTRAINT_KEEP = 0.0

# 红球 HP
AGENT_MAX_HP = 100.0
HP_LOSS_BASE = 2.0
HP_LOSS_IMPACT_SCALE = 18.0
HP_IMPACT_THRESHOLD = 0.15
RED_DAMAGE_COOLDOWN_STEPS = 5

# First physical contact captures the blue agent.
BLUE_MAX_HP = 1.0
BLUE_DAMAGE_PER_HIT = 1.0
BLUE_INVULN_STEPS = 0

SEPARATION_TARGET_DIST = 0.80
SEPARATION_MARGIN = 0.03
SEPARATION_MAX_ITER = 8

BLUE_HIT_PENALTY = 50.0
BLUE_RECOVER_BONUS = 25.0
BLUE_RECOVER_RADIUS = 1.00
BLUE_RECOVER_WINDOW_STEPS = 30
BLUE_RECOVER_PARTIAL_BONUS = 4.0
BLUE_RECOVER_PARTIAL_DIST = 0.85
BLUE_NEAR_MISS_ENTER_DIST = 1.20
BLUE_NEAR_MISS_EXIT_DIST = 1.35
BLUE_NEAR_MISS_BONUS = 2.0
BLUE_CONTACT_MARGIN_START = 1.15
BLUE_CONTACT_MARGIN_TARGET = 1.70
BLUE_CONTACT_MARGIN_COEF = 0.10
POST_HIT_EVASION_RADIUS = 1.45
POST_HIT_EVASION_COEF = 0.60
POST_HIT_RADIAL_COEF = 0.25
POST_HIT_CONTACT_PENALTY = 0.30
POST_HIT_CONTACT_RADIUS = 0.82
POST_HIT_NEAREST_RADIAL_COEF = 0.35
POST_HIT_WALL_PENALTY_SCALE = 0.35
POST_HIT_COOLDOWN_BONUS = 20.0
POST_HIT_COOLDOWN_SAFE_DIST = 1.45
POST_HIT_COOLDOWN_PARTIAL_DIST = 0.85

BLUE_OPEN_DIRECTION_WEIGHT = 0.0
BLUE_OPEN_DIRECTION_PENALTY_WEIGHT = 0.0
BLUE_OPEN_DIRECTION_PROGRESS_WEIGHT = 0.0
BLUE_OPEN_DIRECTION_PROGRESS_SCALE = 0.20
BLUE_OPEN_DIRECTION_SCAN_RAYS = 32
BLUE_OPEN_DIRECTION_MIN_CLEARANCE = 0.20
BLUE_OPEN_DIRECTION_PRESSURE_THRESHOLD = 0.50
BLUE_CENTER_REWARD_WEIGHT = 0.0
BLUE_CENTER_REWARD_RADIUS = 3.0
BLUE_CENTER_PRESSURE_THRESHOLD = 0.50
BLUE_VERTICAL_EVASION_WEIGHT = 0.0
BLUE_VERTICAL_EVASION_ACTIVATION_DIST = 2.20
BLUE_VERTICAL_EVASION_PRESSURE_THRESHOLD = 0.50
BLUE_VERTICAL_EVASION_CLEARANCE_SCALE = 0.60
BLUE_VERTICAL_SAFE_EVASION_WEIGHT = 0.0
BLUE_VERTICAL_SAFE_EVASION_ACTIVATION_DIST = 2.20
BLUE_VERTICAL_SAFE_EVASION_PRESSURE_THRESHOLD = 0.30
BLUE_VERTICAL_BOUNDARY_PENALTY_WEIGHT = 0.0
BLUE_VERTICAL_BOUNDARY_DANGER_DIST = 0.85
BLUE_VERTICAL_RED_BIAS_DIST = 0.20
BLUE_EMERGENCY_BREAKOUT_WEIGHT = 0.0
BLUE_EMERGENCY_BREAKOUT_ACTIVATION_DIST = 1.25
BLUE_EMERGENCY_BREAKOUT_PRESSURE_THRESHOLD = 0.50
BLUE_EMERGENCY_BREAKOUT_CLEARANCE_SCALE = 0.25
BLUE_EMERGENCY_BREAKOUT_EVENT_BONUS = 0.0
BLUE_EMERGENCY_BREAKOUT_EVENT_DIST = 1.45
BLUE_LIDAR_START = (
    3 + 3 * NUM_AGENTS + 3 * NUM_AGENTS
    + NUM_AGENTS + NUM_AGENTS
)
BLUE_LIDAR_END = BLUE_LIDAR_START + LIDAR_RAYS


def blue_recovery_succeeded(blue_hp, old_min_dist, min_dist):
    return (
        blue_hp > 0.0
        and old_min_dist <= 2.0
        and min_dist > BLUE_RECOVER_RADIUS
    )


def blue_recovery_window_bonus(blue_hp, min_dist):
    """Reward both full escapes and useful separation after a hit."""
    if blue_hp <= 0.0:
        return 0.0
    if min_dist > BLUE_RECOVER_RADIUS:
        return BLUE_RECOVER_BONUS
    if min_dist <= BLUE_RECOVER_PARTIAL_DIST:
        return 0.0
    progress = (
        (min_dist - BLUE_RECOVER_PARTIAL_DIST)
        / (BLUE_RECOVER_RADIUS - BLUE_RECOVER_PARTIAL_DIST)
    )
    return BLUE_RECOVER_PARTIAL_BONUS * float(
        np.clip(progress, 0.0, 1.0)
    )


def blue_post_hit_evasion_reward(
    min_dist,
    invuln_counter,
    radial_escape_delta=0.0,
):
    """Reward separation and outward motion during hit cooldown."""
    if invuln_counter <= 0 or not np.isfinite(min_dist):
        return 0.0

    separation_ratio = (
        min_dist - SEPARATION_TARGET_DIST
    ) / (POST_HIT_EVASION_RADIUS - SEPARATION_TARGET_DIST)
    separation_reward = POST_HIT_EVASION_COEF * float(
        np.clip(separation_ratio, 0.0, 1.0)
    )

    radial_reward = 0.0
    if radial_escape_delta is not None and np.isfinite(
        radial_escape_delta
    ):
        radial_ratio = float(
            np.clip(
                radial_escape_delta / max(BLUE_SPEED_LIMIT * DT, 1e-6),
                -1.0,
                1.0,
            )
        )
        radial_reward = POST_HIT_RADIAL_COEF * radial_ratio

    contact_penalty = (
        POST_HIT_CONTACT_PENALTY
        if min_dist <= POST_HIT_CONTACT_RADIUS
        else 0.0
    )
    return separation_reward + radial_reward - contact_penalty


def blue_post_hit_cooldown_bonus(min_dist):
    """Reward clearing the nearest pursuer when invulnerability expires."""
    if not np.isfinite(min_dist):
        return 0.0
    progress = (
        min_dist - POST_HIT_COOLDOWN_PARTIAL_DIST
    ) / (
        POST_HIT_COOLDOWN_SAFE_DIST - POST_HIT_COOLDOWN_PARTIAL_DIST
    )
    return POST_HIT_COOLDOWN_BONUS * float(np.clip(progress, 0.0, 1.0))


def blue_lateral_speed(blue_vel, blue_pos, red_pos):
    """Return the speed component perpendicular to the nearest-red axis."""
    red_offset = np.asarray(blue_pos) - np.asarray(red_pos)
    distance = float(np.linalg.norm(red_offset))
    if distance <= 1e-6:
        return 0.0
    radial_dir = red_offset / distance
    velocity = np.asarray(blue_vel, dtype=np.float64)
    radial_speed = float(np.dot(velocity, radial_dir))
    lateral_vel = velocity - radial_speed * radial_dir
    return float(np.linalg.norm(lateral_vel))


def blue_near_miss_bonus(
    previous_min_dist,
    min_dist,
    contact_occurred,
):
    """Reward breaking cleanly out of the pursuer's contact envelope."""
    if contact_occurred or not np.isfinite(previous_min_dist):
        return 0.0
    if (
        previous_min_dist < BLUE_NEAR_MISS_EXIT_DIST
        and min_dist >= BLUE_NEAR_MISS_EXIT_DIST
    ):
        return BLUE_NEAR_MISS_BONUS
    return 0.0


def blue_contact_margin_reward(min_dist):
    """Reward staying outside the pursuer contact envelope.

    This is deliberately one-sided. A negative per-step penalty near a
    pursuer can make an early capture cheaper than surviving and accumulating
    that penalty for hundreds of steps.
    """
    if not np.isfinite(min_dist):
        return 0.0
    margin_ratio = float(
        np.clip(
            (min_dist - BLUE_CONTACT_MARGIN_START)
            / (
                BLUE_CONTACT_MARGIN_TARGET
                - BLUE_CONTACT_MARGIN_START
            ),
            0.0,
            1.0,
        )
    )
    return BLUE_CONTACT_MARGIN_COEF * margin_ratio


def blue_open_lidar_direction(
    lidar_values,
    lidar_directions,
    horizontal_ray_count=8,
):
    """Return the clearest horizontal lidar direction and its clearance."""
    values = np.asarray(lidar_values, dtype=np.float64).reshape(-1)
    directions = np.asarray(lidar_directions, dtype=np.float64)
    if directions.ndim != 2 or directions.shape[1] < 2:
        raise ValueError("lidar_directions must have shape (rays, >=2)")
    if values.shape[0] != directions.shape[0]:
        raise ValueError("lidar values and directions must have equal length")
    ray_count = min(max(1, int(horizontal_ray_count)), values.shape[0])
    best_index = int(np.argmax(values[:ray_count]))
    direction = directions[best_index, :3].copy()
    if direction.shape[0] < 3:
        direction = np.pad(direction, (0, 3 - direction.shape[0]))
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-8:
        direction = np.zeros(3, dtype=np.float64)
    else:
        direction /= norm
    return direction, float(values[best_index])


def blue_open_direction_reward(
    blue_velocity,
    open_direction,
    encircle_pressure,
    open_clearance,
    weight,
    min_clearance=BLUE_OPEN_DIRECTION_MIN_CLEARANCE,
    pressure_threshold=BLUE_OPEN_DIRECTION_PRESSURE_THRESHOLD,
    penalty_weight=BLUE_OPEN_DIRECTION_PENALTY_WEIGHT,
):
    """Shape motion toward the clearest gap when encirclement is high.

    ``min_clearance`` is a soft normalization scale. Keeping a non-zero
    reward for narrow gaps is important because a closed-looking scan can
    still contain the only usable escape direction.
    """
    if weight <= 0.0 and penalty_weight <= 0.0:
        return 0.0
    pressure = float(np.clip(encircle_pressure, 0.0, 1.0))
    threshold = float(np.clip(pressure_threshold, 0.0, 1.0))
    if pressure <= threshold:
        return 0.0
    clearance = float(open_clearance)
    if not np.isfinite(clearance) or clearance <= 0.0:
        return 0.0

    velocity = np.asarray(blue_velocity, dtype=np.float64)[:3]
    direction = np.asarray(open_direction, dtype=np.float64)[:3]
    speed = float(np.linalg.norm(velocity))
    direction_norm = float(np.linalg.norm(direction))
    if speed <= 1e-6 or direction_norm <= 1e-8:
        return 0.0

    alignment = float(np.dot(velocity / speed, direction / direction_norm))
    pressure_gate = float(
        np.clip(
            (pressure - threshold)
            / max(1.0 - threshold, 1e-6),
            0.0,
            1.0,
        )
    )
    clearance_scale = max(float(min_clearance), 1e-6)
    clearance_gate = float(
        np.clip(min(clearance, 1.0) / clearance_scale, 0.0, 1.0)
    )
    reward = (
        float(weight)
        * pressure_gate
        * clearance_gate
        * max(alignment, 0.0)
    )
    penalty = (
        float(penalty_weight)
        * pressure_gate
        * clearance_gate
        * max(-alignment, 0.0)
    )
    return reward - penalty


def blue_open_clearance_progress_reward(
    open_clearance,
    previous_open_clearance,
    encircle_pressure,
    weight,
    pressure_threshold=BLUE_OPEN_DIRECTION_PRESSURE_THRESHOLD,
    progress_scale=BLUE_OPEN_DIRECTION_PROGRESS_SCALE,
):
    """Reward increasing the best available gap under high pressure."""
    if weight <= 0.0:
        return 0.0
    pressure = float(np.clip(encircle_pressure, 0.0, 1.0))
    threshold = float(np.clip(pressure_threshold, 0.0, 1.0))
    if pressure <= threshold:
        return 0.0

    current = float(open_clearance)
    previous = float(previous_open_clearance)
    if not np.isfinite(current) or not np.isfinite(previous):
        return 0.0

    scale = max(float(progress_scale), 1e-6)
    clearance_delta = float(np.clip(current, 0.0, 1.0)) - float(
        np.clip(previous, 0.0, 1.0)
    )
    normalized_delta = float(np.clip(clearance_delta / scale, -1.0, 1.0))
    pressure_gate = float(
        np.clip(
            (pressure - threshold) / max(1.0 - threshold, 1e-6),
            0.0,
            1.0,
        )
    )
    return float(weight) * pressure_gate * normalized_delta


def blue_center_reward(
    blue_position,
    weight,
    radius=BLUE_CENTER_REWARD_RADIUS,
    encircle_pressure=None,
    pressure_threshold=BLUE_CENTER_PRESSURE_THRESHOLD,
):
    """Reward the central zone only while encirclement pressure is low."""
    if weight <= 0.0 or radius <= 0.0:
        return 0.0
    if encircle_pressure is not None:
        pressure = float(np.clip(encircle_pressure, 0.0, 1.0))
        threshold = float(np.clip(pressure_threshold, 0.0, 1.0))
        if pressure > threshold:
            return 0.0
    position = np.asarray(blue_position, dtype=np.float64)
    distance = float(np.linalg.norm(position[:2]))
    zone_ratio = float(
        np.clip(1.0 - distance / float(radius), 0.0, 1.0)
    )
    return float(weight) * zone_ratio * zone_ratio


def blue_vertical_lidar_clearance(
    lidar_values,
    lidar_directions,
    vertical_velocity,
    min_vertical_alignment=0.25,
):
    """Return lidar clearance in the direction of the vertical motion."""
    speed = float(vertical_velocity)
    if abs(speed) <= 1e-8:
        return 0.0
    values = np.asarray(lidar_values, dtype=np.float64).reshape(-1)
    directions = np.asarray(lidar_directions, dtype=np.float64)
    if directions.ndim != 2 or directions.shape[1] < 3:
        raise ValueError("lidar_directions must have shape (rays, 3)")
    if values.shape[0] != directions.shape[0]:
        raise ValueError("lidar values and directions must have equal length")

    sign = 1.0 if speed > 0.0 else -1.0
    mask = directions[:, 2] * sign >= float(min_vertical_alignment)
    if not np.any(mask):
        return 0.0
    clearance = float(np.max(values[mask]))
    return clearance if np.isfinite(clearance) else 0.0


def blue_vertical_evasion_reward(
    blue_velocity,
    min_dist,
    encircle_pressure,
    vertical_clearance,
    weight,
    activation_dist=BLUE_VERTICAL_EVASION_ACTIVATION_DIST,
    pressure_threshold=BLUE_VERTICAL_EVASION_PRESSURE_THRESHOLD,
    clearance_scale=BLUE_VERTICAL_EVASION_CLEARANCE_SCALE,
):
    """Reward safe up/down motion while closely surrounded."""
    if weight <= 0.0 or not np.isfinite(min_dist):
        return 0.0
    if (
        activation_dist <= EMERGENCY_THRESHOLD
        or pressure_threshold >= 1.0
    ):
        return 0.0
    pressure = float(np.clip(encircle_pressure, 0.0, 1.0))
    if pressure <= pressure_threshold or min_dist >= activation_dist:
        return 0.0

    velocity = np.asarray(blue_velocity, dtype=np.float64).reshape(-1)
    if velocity.shape[0] < 3:
        return 0.0
    vertical_speed = abs(float(velocity[2]))
    if vertical_speed <= 1e-6:
        return 0.0
    clearance = float(vertical_clearance)
    if not np.isfinite(clearance) or clearance <= 0.0:
        return 0.0

    proximity_gate = float(
        np.clip(
            (activation_dist - min_dist)
            / max(activation_dist - EMERGENCY_THRESHOLD, 1e-6),
            0.0,
            1.0,
        )
    )
    pressure_gate = float(
        np.clip(
            (pressure - pressure_threshold)
            / max(1.0 - pressure_threshold, 1e-6),
            0.0,
            1.0,
        )
    )
    clearance_gate = float(
        np.clip(
            clearance / max(float(clearance_scale), 1e-6),
            0.0,
            1.0,
        )
    )
    speed_ratio = float(
        np.clip(
            vertical_speed / max(BLUE_SPEED_LIMIT, 1e-6),
            0.0,
            1.0,
        )
    )
    return (
        float(weight)
        * proximity_gate
        * pressure_gate
        * clearance_gate
        * speed_ratio
    )


def blue_vertical_safe_evasion_reward(
    blue_position,
    blue_velocity,
    closest_red_position,
    min_dist,
    encircle_pressure,
    weight,
    activation_dist=BLUE_VERTICAL_SAFE_EVASION_ACTIVATION_DIST,
    pressure_threshold=BLUE_VERTICAL_SAFE_EVASION_PRESSURE_THRESHOLD,
    boundary_danger_dist=BLUE_VERTICAL_BOUNDARY_DANGER_DIST,
    red_bias_dist=BLUE_VERTICAL_RED_BIAS_DIST,
):
    """Reward vertical dodges that move away from a wall or nearest pursuer.

    Near the ceiling or floor, the safe direction is toward the opposite
    boundary. Away from both boundaries, the policy is encouraged to move
    vertically away from the closest pursuer. This avoids paying the model
    merely for holding a vertical velocity into a wall.
    """
    if weight <= 0.0 or not np.isfinite(min_dist):
        return 0.0
    if (
        activation_dist <= EMERGENCY_THRESHOLD
        or pressure_threshold >= 1.0
        or boundary_danger_dist <= 0.0
    ):
        return 0.0

    pressure = float(np.clip(encircle_pressure, 0.0, 1.0))
    if pressure <= pressure_threshold or min_dist >= activation_dist:
        return 0.0
    velocity = np.asarray(blue_velocity, dtype=np.float64).reshape(-1)
    if velocity.shape[0] < 3 or abs(float(velocity[2])) <= 1e-6:
        return 0.0

    position = np.asarray(
        blue_position,
        dtype=np.float64,
    ).reshape(-1)
    red_position = np.asarray(
        closest_red_position,
        dtype=np.float64,
    ).reshape(-1)
    if position.shape[0] < 3 or red_position.shape[0] < 3:
        return 0.0

    room_up = float(CEILING_CENTER_LIMIT - position[2])
    room_down = float(position[2] - FLOOR_CENTER_LIMIT)
    nearest_room = min(room_up, room_down)
    if nearest_room <= boundary_danger_dist:
        safe_sign = 1.0 if room_up > room_down else -1.0
        urgency = float(
            np.clip(
                1.0 - max(nearest_room, 0.0) / boundary_danger_dist,
                0.0,
                1.0,
            )
        )
    else:
        vertical_offset = float(red_position[2] - position[2])
        bias = max(float(red_bias_dist), 1e-6)
        if abs(vertical_offset) <= bias:
            # Pressure starts often align blue and red vertically. In that
            # case moving toward the central plane creates room for the next
            # dodge instead of leaving the policy without a vertical cue.
            center_z = 0.5 * (
                CEILING_CENTER_LIMIT + FLOOR_CENTER_LIMIT
            )
            center_offset = float(center_z - position[2])
            if abs(center_offset) <= 1e-6:
                return 0.0
            safe_sign = 1.0 if center_offset > 0.0 else -1.0
            urgency = 0.50
        else:
            safe_sign = -1.0 if vertical_offset > 0.0 else 1.0
            urgency = float(
                np.clip(
                    (abs(vertical_offset) - bias) / (2.0 * bias),
                    0.0,
                    1.0,
                )
            )
            urgency = 0.25 + 0.75 * urgency

    speed_ratio = float(
        np.clip(
            velocity[2] * safe_sign / max(BLUE_SPEED_LIMIT, 1e-6),
            0.0,
            1.0,
        )
    )
    proximity_gate = float(
        np.clip(
            (activation_dist - min_dist)
            / max(activation_dist - EMERGENCY_THRESHOLD, 1e-6),
            0.0,
            1.0,
        )
    )
    pressure_gate = float(
        np.clip(
            (pressure - pressure_threshold)
            / max(1.0 - pressure_threshold, 1e-6),
            0.0,
            1.0,
        )
    )
    return (
        float(weight)
        * proximity_gate
        * pressure_gate
        * urgency
        * speed_ratio
    )


def blue_vertical_boundary_penalty(
    blue_position,
    weight,
    danger_dist=BLUE_VERTICAL_BOUNDARY_DANGER_DIST,
):
    """Penalize dwelling close to the ceiling or floor."""
    if weight <= 0.0 or danger_dist <= 0.0:
        return 0.0
    position = np.asarray(blue_position, dtype=np.float64).reshape(-1)
    if position.shape[0] < 3:
        return 0.0
    room_up = float(CEILING_CENTER_LIMIT - position[2])
    room_down = float(position[2] - FLOOR_CENTER_LIMIT)
    nearest_room = min(room_up, room_down)
    if nearest_room >= danger_dist:
        return 0.0
    severity = float(
        np.clip(
            (danger_dist - max(nearest_room, 0.0)) / danger_dist,
            0.0,
            1.0,
        )
    )
    return -float(weight) * severity


def blue_emergency_breakout_reward(
    previous_min_dist,
    min_dist,
    encircle_pressure,
    open_clearance,
    weight,
    activation_dist=BLUE_EMERGENCY_BREAKOUT_ACTIVATION_DIST,
    pressure_threshold=BLUE_EMERGENCY_BREAKOUT_PRESSURE_THRESHOLD,
    clearance_scale=BLUE_EMERGENCY_BREAKOUT_CLEARANCE_SCALE,
):
    """Reward measured separation gains only when an opening is visible."""
    if weight <= 0.0:
        return 0.0
    previous = float(previous_min_dist)
    current = float(min_dist)
    if not np.isfinite(previous) or not np.isfinite(current):
        return 0.0
    if previous > activation_dist or current <= previous:
        return 0.0
    pressure = float(np.clip(encircle_pressure, 0.0, 1.0))
    if pressure <= pressure_threshold:
        return 0.0
    clearance = float(open_clearance)
    if not np.isfinite(clearance) or clearance <= 0.0:
        return 0.0

    pressure_gate = float(
        np.clip(
            (pressure - pressure_threshold)
            / max(1.0 - pressure_threshold, 1e-6),
            0.0,
            1.0,
        )
    )
    clearance_gate = float(
        np.clip(
            clearance / max(float(clearance_scale), 1e-6),
            0.0,
            1.0,
        )
    )
    progress = float(
        np.clip(
            (current - previous)
            / max(BLUE_SPEED_LIMIT * DT, 1e-6),
            0.0,
            1.0,
        )
    )
    return float(weight) * pressure_gate * clearance_gate * progress


def blue_emergency_breakout_bonus(
    min_dist,
    encircle_pressure,
    was_armed,
    weight=BLUE_EMERGENCY_BREAKOUT_EVENT_BONUS,
    activation_dist=BLUE_EMERGENCY_BREAKOUT_ACTIVATION_DIST,
    safe_dist=BLUE_EMERGENCY_BREAKOUT_EVENT_DIST,
    pressure_threshold=BLUE_EMERGENCY_BREAKOUT_PRESSURE_THRESHOLD,
):
    """A one-shot bonus for crossing out of the close-contact envelope."""
    if weight <= 0.0 or not was_armed or not np.isfinite(min_dist):
        return 0.0
    pressure = float(np.clip(encircle_pressure, 0.0, 1.0))
    if (
        min_dist >= float(safe_dist)
        and min_dist > float(activation_dist)
        and pressure > float(pressure_threshold)
    ):
        return float(weight)
    return 0.0


def teacher_observation_weights(observations):
    """Emphasize close, wall-adjacent, and low-HP escape states."""
    observations = np.asarray(observations, dtype=np.float32)
    if observations.ndim == 1:
        observations = observations[None, :]
    if observations.ndim != 2:
        raise ValueError("Teacher observations must be a 1D or 2D array")
    if observations.shape[1] <= BLUE_HP_INDEX:
        raise ValueError("Teacher observations have an invalid width")

    min_red_distance = (
        np.min(
            observations[:, BLUE_RED_DIST_START:BLUE_RED_DIST_END],
            axis=1,
        )
        * 10.0
    )
    wall_clearance = (
        np.min(
            observations[:, BLUE_BOUNDARY_START:BLUE_BOUNDARY_END],
            axis=1,
        )
        * 10.0
    )
    hp_ratio = observations[:, BLUE_HP_INDEX]

    distance_risk = np.clip(
        (TEACHER_TRAIN_MAX_DIST - min_red_distance)
        / max(1e-6, TEACHER_TRAIN_MAX_DIST),
        0.0,
        1.0,
    )
    wall_risk = np.clip(
        (TEACHER_TRAIN_MAX_WALL_CLEARANCE - wall_clearance)
        / max(1e-6, TEACHER_TRAIN_MAX_WALL_CLEARANCE),
        0.0,
        1.0,
    )
    hp_risk = np.clip((0.65 - hp_ratio) / 0.65, 0.0, 1.0)
    danger = (
        0.55 * np.square(distance_risk)
        + 0.30 * np.square(wall_risk)
        + 0.15 * np.square(hp_risk)
    )
    danger = np.clip(TEACHER_RISK_WEIGHT_STRENGTH * danger, 0.0, 1.0)
    return (0.25 + 7.75 * danger).astype(np.float32)


def teacher_executed_action_metrics(
    predicted_actions,
    teacher_actions,
    weights=None,
):
    """Measure imitation error on the action the environment executes.

    The policy head is unbounded while the action space is [-1, 1]. PPO
    samples are clipped by Stable-Baselines3 before reaching the environment,
    so teacher distillation must use the same clipped action. Raw norms are
    still reported to detect saturation.
    """
    predicted_device = getattr(predicted_actions, "device", None)
    teacher_device = getattr(teacher_actions, "device", predicted_device)
    if teacher_device is None:
        teacher_device = predicted_device
    predicted = th.as_tensor(
        predicted_actions,
        dtype=th.float32,
        device=predicted_device,
    )
    teacher = th.as_tensor(
        teacher_actions,
        dtype=th.float32,
        device=teacher_device,
    )
    if weights is None:
        weights = th.ones(
            predicted.shape[0],
            dtype=th.float32,
            device=predicted.device,
        )
    else:
        weights = th.as_tensor(
            weights,
            dtype=th.float32,
            device=predicted.device,
        )
    weights = weights.reshape(-1, 1)

    executed = th.clamp(predicted, -1.0, 1.0)
    executed_direction = F.normalize(executed, dim=1, eps=1e-6)
    teacher_direction = F.normalize(teacher, dim=1, eps=1e-6)
    direction_error = th.square(
        executed_direction - teacher_direction,
    ).mean(dim=1, keepdim=True)
    action_error = th.square(executed - teacher)
    executed_norm = th.linalg.vector_norm(executed, dim=1, keepdim=True)
    raw_norm = th.linalg.vector_norm(predicted, dim=1, keepdim=True)
    teacher_norm = th.linalg.vector_norm(teacher, dim=1, keepdim=True)
    executed_norm_error = th.square(executed_norm - teacher_norm)
    raw_norm_error = th.square(raw_norm - teacher_norm)
    return {
        "direction_mse": float(
            (direction_error * weights).sum()
            / th.clamp(weights.sum(), min=1e-8)
        ),
        "action_mse": float(
            (action_error * weights).sum()
            / th.clamp(weights.sum() * 3.0, min=1e-8)
        ),
        "executed_norm_mse": float(
            (executed_norm_error * weights).sum()
            / th.clamp(weights.sum(), min=1e-8)
        ),
        "raw_norm_mse": float(
            (raw_norm_error * weights).sum()
            / th.clamp(weights.sum(), min=1e-8)
        ),
        "mean_raw_norm": float(
            (raw_norm * weights).sum()
            / th.clamp(weights.sum(), min=1e-8)
        ),
    }


RED_CONTACT_SLOWDOWN_RATIO = 1.0
RED_CONTACT_SLOWDOWN_STEPS = 0

RED_MUTUAL_MIN_SEP_RATIO = 1.0

# ============================================================
# 障碍物生成参数
# ============================================================
OBSTACLE_MIN_PASSAGE_WIDTH = 1.0
OBSTACLE_SAFE_DIST_FROM_SPAWN = 2.0
OBSTACLE_HORIZONTAL_SIZE_RANGE = (0.6, 1.2)
OBSTACLE_NORMAL_HEIGHT_RANGE = (0.8, 2.0)
OBSTACLE_HANGING_BOTTOM_CLEARANCE = 1.0
OBSTACLE_STANDING_TOP_CLEARANCE = 1.0
WALL_INNER_SURFACE = 9.5

# ============================================================
# 墙角专项训练参数（已修复：spread/jitter 防重叠）
# ============================================================
CORNER_TRAIN_PROB = 0.20
CORNER_TRAIN_WALL_CLEARANCE = (0.3, 0.6)
CORNER_TRAIN_RED_DIST = (1.0, 1.6)
CORNER_TRAIN_RED_ANGLE_SPREAD = 60.0        # 35 → 60，避免初始重叠
CORNER_TRAIN_RED_ANGLE_JITTER = 5.0         # 10 → 5，避免抖动后重叠
CORNER_TRAIN_OBS_REDUCTION = 3
CORNER_TRAIN_RED_Z_JITTER = 0.15            # 红球 z 跟随蓝球 z ± 该值

# The fixed pursuer repeatedly wins by landing the third contact. Seed a share
# of episodes at the real post-hit HP values with three pursuers already close.
SCENARIO_MODES = ("mixed", "normal", "pressure", "post_hit", "corner")
RED_SPAWN_DISTRIBUTIONS = ("scenario", "uniform")
PRESSURE_TRAIN_PROB = 0.0
PRESSURE_TRAIN_RED_RING = (0.72, 1.15, 1.65)
PRESSURE_TRAIN_RED_ANGLE_JITTER = 18.0
PRESSURE_TRAIN_OBS_REDUCTION = 3
PRESSURE_TRAIN_START_HP = (100.0, 66.0, 32.0)
PRESSURE_TRAIN_START_HP_PROBS = (0.25, 0.45, 0.30)
PRESSURE_TRAIN_FINISH_INVULN_STEPS = (12, 28)

POST_HIT_TRAIN_PROB = 0.0
POST_HIT_TRAIN_START_HP = BLUE_MAX_HP - 2.0 * BLUE_DAMAGE_PER_HIT
POST_HIT_TRAIN_INVULN_STEPS = (1, BLUE_INVULN_STEPS + 1)
POST_HIT_TRAIN_RED_RING = (0.82, 1.15, 1.55)
POST_HIT_TRAIN_RED_ANGLE_JITTER = 12.0
POST_HIT_TRAIN_OBS_REDUCTION = 3
POST_HIT_TRAIN_STEP_RANGE = (150, 451)
POST_HIT_TRAIN_RING_PROFILES = (
    ((1.25, 2.20, 3.00), 28.0),
    ((0.95, 1.55, 2.15), 18.0),
    ((0.82, 1.15, 1.55), 12.0),
)
POST_HIT_TRAIN_PROFILE_PROBS = (0.35, 0.35, 0.30)

# ============================================================
# 奖励参数
# ============================================================
BLUE_SURVIVAL_BASE = 0.10
BLUE_SURVIVAL_SLOPE = 0.40

BLUE_ESCAPE_COEF = 0.20
ESCAPE_MAX_REWARD = 0.20
ESCAPE_MAX_PENALTY = 0.20
THREAT_WEIGHT_EPS = 0.5
THREAT_WEIGHT_POWER = 2.0

DANGER_THRESHOLD = 2.0
EMERGENCY_THRESHOLD = 1.0

ESCAPE_SURVIVAL_COEF = 3.0
ESCAPE_SURVIVAL_MAX = 0.60

BLUE_LATERAL_COEF = 0.12
BLUE_LATERAL_MAX = 0.12
BLUE_LATERAL_RADIUS = 1.65

BLUE_SAFETY_BALANCE_COEF = 0.08
SAFETY_THREAT_HALF = 0.5
SAFETY_CORNER_MIN_RANGE = 1.5
SAFETY_CORNER_PENALTY = 1.5

SAFETY_RATIO_THRESHOLD = 2.5
SAFETY_RATIO_SCALE = 3.0
SAFETY_RATIO_MAX_PENALTY = 0.25
SAFETY_RATIO_COEF = 0.10
SAFETY_RATIO_HARD_CAP = 0.50

ENCIRCLE_RAYS = 24
ENCIRCLE_RAY_RANGE = 3.0
ENCIRCLE_RAY_THRESHOLD = 0.50
ENCIRCLE_RAY_PENALTY = 0.10

WALL_DANGER_THREAT_MIN = 3.0
WALL_DANGER_DIST = 2.0
WALL_DANGER_COEF = 0.20
WALL_DANGER_THREAT_BOOST = 0.5

BLUE_OPEN_FRACTION_COEF = 0.15
BLUE_ENCIRCLE_PENALTY = 0.80
BLUE_ENCIRCLE_THRESHOLD = 0.30

BLUE_BLOCKED_COEF = 0.08
BLUE_BLOCKED_EVENT_BONUS = 0.15
BLUE_BLOCKED_MAX = 0.20
BLUE_BLOCKED_EMERGENCY_SCALE = 1.5
BLUE_BLOCKED_MAX_DIST = 3.0

BLUE_COLLISION_PENALTY = 2.00
BLUE_STALL_PENALTY = 0.30

BLUE_CAPTURE_PENALTY = 200.0
BLUE_SURVIVAL_BONUS = 200.0

# ============================================================
# 训练参数
# ============================================================
START_STAGE = 9
EVAL_FREQ_TIMESTEPS = 200_000
EVAL_EPISODES = 96
TARGET_CONSECUTIVE_EVALS = 3

STAGE_SEQUENCE = [9]
CHECKPOINT_MIN_OVERALL_RATE = 0.45
CHECKPOINT_POLICY_MIN_RATES = {
    "mappo": 0.35,
    "rule": 0.50,
    "fixed": 0.65,
}

LEARNING_RATE = 1.5e-4
ENTROPY_COEF_INIT = 0.04
ENTROPY_COEF_MIN = 0.015
ENTROPY_DECAY_STEPS = 6_000_000

CLIP_RANGE = 0.2
TARGET_KL = 0.01
PPO_EPOCHS = 10
PPO_LOG_STD_MIN = -2.0
PPO_LOG_STD_MAX = 0.5
TOTAL_TIMESTEPS = 2_000_000

# DAgger labels are generated from states visited by the learned escaper while
# it is being chased by the fixed L1 policy. The teacher is deliberately local:
# it only labels close-range, corner, and pressure states where the current
# policy tends to stall against the contact envelope.
TEACHER_BC_ENABLED = True
TEACHER_BC_EPOCHS = 4
TEACHER_BC_BATCH_SIZE = 512
TEACHER_BC_LR = 1.0e-4
TEACHER_BC_WEIGHT = 1.0
TEACHER_ACTION_LOSS_WEIGHT = 1.0
TEACHER_ACTION_NORM_LOSS_WEIGHT = 5.0
TEACHER_RAW_DIRECTION_LOSS_WEIGHT = 0.25
TEACHER_BC_INTERVAL_UPDATES = 4
TEACHER_BC_MIN_SAMPLES = 2_048
TEACHER_BC_BUFFER_MAX_SAMPLES = 65_536
TEACHER_PRETRAIN_STEPS = 0
TEACHER_PRETRAIN_SOURCE = "mixed"
TEACHER_PRETRAIN_DAGGER_ROUNDS = 0
TEACHER_DAGGER_ROLLOUT_MODE = "stochastic"
TEACHER_DAGGER_NOISE_STD = 0.05
TEACHER_SUCCESS_EPISODES = 64
TEACHER_SAFETY_INTERVENTION = False
TEACHER_INTERVENTION_DISTANCE = 1.60
TEACHER_INTERVENTION_PRESSURE = 0.65
TEACHER_INTERVENTION_WALL_CLEARANCE = 0.45
TEACHER_PRETRAIN_EPOCHS = 120
TEACHER_PRETRAIN_MIN_EPOCHS = 30
TEACHER_PRETRAIN_LR = 2.5e-4
TEACHER_PRETRAIN_TARGET_MSE = 0.015
TEACHER_PRETRAIN_TARGET_ACTION_MSE = 0.008
TEACHER_PRETRAIN_TARGET_NORM_MSE = 0.004
TEACHER_RISK_WEIGHT_STRENGTH = 2.0
TEACHER_TRAIN_MAX_DIST = 2.80
TEACHER_TRAIN_MAX_WALL_CLEARANCE = 1.50
TEACHER_HORIZON_STEPS = 96
TEACHER_DIRECTION_COUNT = 128
TEACHER_SCREEN_STEPS = 20
TEACHER_CLOSED_LOOP_BEAMS = 24
TEACHER_REPLAN_STEPS = 8
TEACHER_ACTION_REUSE_STEPS = 4
TEACHER_DAGGER_DISABLE_ACTION_CACHE = False
TEACHER_LOCAL_TURN_DEGREES = (30.0, 60.0, 90.0)
TEACHER_STUDENT_RETENTION_MARGIN = 3.0
TEACHER_STUDENT_CORNER_RETENTION_MARGIN = 1.0
TEACHER_STUDENT_DANGER_RETENTION_MARGIN = 0.0
TEACHER_STUDENT_MIN_ACTION_NORM = 0.05
TEACHER_UPDATE_MIN_DIRECTION_IMPROVEMENT = 1e-4
TEACHER_MAX_PENDING_SAMPLES = 65_536
TEACHER_DEBUG = False


# ============================================================
# 2. XML
# ============================================================
def generate_base_xml() -> str:
    obstacles_xml = ""
    for i in range(MAX_OBSTACLES):
        obstacles_xml += f"""
        <body name="obs_{i}" pos="0 0 -50">
            <geom name="obs_geom_{i}" type="box" size="1 1 1"
                rgba="0.35 0.35 0.4 1" friction="1.0 0.08 0.015"
                solref="0.015 1" solimp="0.90 0.98 0.002" conaffinity="1" contype="1"/>
        </body>"""
    pursuer_xml = ""
    for i in range(NUM_AGENTS):
        pursuer_xml += f"""
        <body name="red_{i}" pos="{-5 + i * 2} -5 0.5">
            <freejoint/>
            <geom name="red_geom_{i}" type="sphere" size="{AGENT_RADIUS}"
                rgba="1.0 0.0 0.0 1" mass="0.5" friction="1.0 0.06 0.012"
                solref="0.015 1" solimp="0.90 0.98 0.002" conaffinity="1" contype="1"/>
        </body>"""
    return f"""
    <mujoco model="escape_env">
        <option timestep="{DT}" gravity="0 0 -9.81"/>
        <visual><headlight ambient="0.4 0.4 0.4" diffuse="0.6 0.6 0.6"/></visual>
        <worldbody>
            <geom name="floor" type="plane" size="15 15 0.1" rgba="0.85 0.85 0.85 0.3" friction="1.0 0.05 0.01" conaffinity="1" contype="1"/>
            <geom name="wall_n" type="box" pos="0 10 2.5" size="10.5 0.5 2.5" rgba="0.25 0.25 0.3 0.4" friction="1.0 0.08 0.015" solref="0.015 1" solimp="0.90 0.98 0.002" conaffinity="1" contype="1"/>
            <geom name="wall_s" type="box" pos="0 -10 2.5" size="10.5 0.5 2.5" rgba="0.25 0.25 0.3 0.4" friction="1.0 0.08 0.015" solref="0.015 1" solimp="0.90 0.98 0.002" conaffinity="1" contype="1"/>
            <geom name="wall_e" type="box" pos="10 0 2.5" size="0.5 10.5 2.5" rgba="0.25 0.25 0.3 0.4" friction="1.0 0.08 0.015" solref="0.015 1" solimp="0.90 0.98 0.002" conaffinity="1" contype="1"/>
            <geom name="wall_w" type="box" pos="-10 0 2.5" size="0.5 10.5 2.5" rgba="0.25 0.25 0.3 0.4" friction="1.0 0.08 0.015" solref="0.015 1" solimp="0.90 0.98 0.002" conaffinity="1" contype="1"/>
            <geom name="ceiling" type="box" pos="0 0 5.5" size="15 15 0.1" rgba="0.7 0.7 0.7 0.2" friction="1.0 0.08 0.015" conaffinity="1" contype="1"/>
            {obstacles_xml}
            {pursuer_xml}
            <body name="blue" pos="5 5 0.5">
                <freejoint/>
                <geom name="blue_geom" type="sphere" size="{AGENT_RADIUS}" rgba="0.0 0.0 1.0 1" mass="0.5" friction="1.0 0.05 0.01" conaffinity="1" contype="1"/>
            </body>
        </worldbody>
    </mujoco>
    """


# ============================================================
# 3. 课程
# ============================================================
class EscapeCurriculum:
    def __init__(self, stage: float = START_STAGE):
        self.stage = stage
        self.max_stage = 9

    def get_stage_config(self):
        configs = {
            1:    (1.50, 1, 1.00, 4, 0.90),
            2:    (1.30, 2, 1.00, 5, 0.85),
            3:    (1.30, 3, 0.90, 5, 0.80),
            3.5:  (1.22, 3, 0.85, 5, 0.77),
            3.75: (1.18, 3, 0.82, 5, 0.76),
            4:    (1.15, 3, 0.80, 5, 0.74),
            4.5:  (1.08, 3, 0.65, 5, 0.72),
            4.75: (1.04, 3, 0.58, 5, 0.71),
            4.9:  (1.10, 3, 0.56, 5, 0.705),
            5:    (1.10, 3, 0.55, 5, 0.70),
            5.25: (1.10, 3, 0.50, 6, 0.67),
            5.5:  (1.10, 3, 0.45, 6, 0.64),
            5.75: (1.10, 3, 0.38, 7, 0.62),
            6:    (1.10, 3, 0.30, 7, 0.60),
            7:    (1.10, 3, 0.10, 7, 0.55),
            8:    (1.00, 3, 0.00, 8, 0.50),
            9:    (1.00, 3, 0.00, 8, 0.50),
        }
        return configs.get(self.stage, configs[self.max_stage])

    def get_blocked_reward_enabled(self):
        return self.stage >= 3


# ============================================================
# 4. 环境
# ============================================================
class EscapeMasterEnv:
    def __init__(
        self,
        seed=None,
        red_model=None,
        red_vec_norm=None,
        red_model_lock=None,
        force_red_policy_mode=None,
        policy_sampler=None,
        scenario_mode="mixed",
        red_spawn_distribution="scenario",
        special_obstacle_reduction=None,
        teacher_strict_labels=False,
        teacher_label_all_states=False,
    ):
        if scenario_mode not in SCENARIO_MODES:
            raise ValueError(
                f"scenario_mode must be one of {SCENARIO_MODES}"
            )
        if red_spawn_distribution not in RED_SPAWN_DISTRIBUTIONS:
            raise ValueError(
                "red_spawn_distribution must be one of "
                f"{RED_SPAWN_DISTRIBUTIONS}"
            )
        if (
            special_obstacle_reduction is not None
            and not 0 <= special_obstacle_reduction <= MAX_OBSTACLES
        ):
            raise ValueError(
                "special_obstacle_reduction must be in "
                f"[0, {MAX_OBSTACLES}]"
            )
        self.xml = generate_base_xml()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.curriculum = EscapeCurriculum()
        self.rng = np.random.default_rng(seed)
        self.red_model = red_model
        self.red_vec_norm = red_vec_norm
        self.red_model_lock = red_model_lock if red_model_lock is not None else threading.Lock()
        self.force_red_policy_mode = force_red_policy_mode
        self.policy_sampler = policy_sampler
        self.scenario_mode = scenario_mode
        self.red_spawn_distribution = red_spawn_distribution
        self.special_obstacle_reduction = special_obstacle_reduction
        self.teacher_strict_labels = bool(teacher_strict_labels)
        self.teacher_label_all_states = bool(teacher_label_all_states)
        self.red_policy_mode = "rule"

        self.red_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"red_{i}") for i in range(NUM_AGENTS)]
        self.blue_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "blue")
        self.obs_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obs_{i}") for i in range(MAX_OBSTACLES)]
        self.red_geom_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"red_geom_{i}") for i in range(NUM_AGENTS)]
        self.blue_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "blue_geom")
        self.obs_geom_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"obs_geom_{i}") for i in range(MAX_OBSTACLES)]
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.ceiling_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ceiling")

        self.lidar_directions = self._build_lidar_directions()
        self.open_direction_scan_directions = (
            self._build_horizontal_scan_directions()
        )
        self.step_count = 0
        self.active_obstacles = []
        self.agent_dead = np.zeros(NUM_AGENTS, dtype=bool)
        self.red_hp = np.full(NUM_AGENTS, AGENT_MAX_HP, dtype=np.float64)
        self.red_damage_cooldown = np.zeros(NUM_AGENTS, dtype=np.int32)
        self.red_contact_slowdown = np.zeros(NUM_AGENTS, dtype=np.int32)
        self.prev_blocked = np.zeros(NUM_AGENTS, dtype=bool)
        self.prev_min_dist = np.inf
        self.near_miss_armed = False

        self.blue_hp = BLUE_MAX_HP
        self.blue_invuln_counter = 0
        self.blue_hit_count = 0
        self.blue_memory_pos = np.zeros((NUM_AGENTS, 3), dtype=np.float64)
        self.blue_memory_vel = np.zeros((NUM_AGENTS, 3), dtype=np.float64)
        self.blue_memory_seen_step = np.full(
            NUM_AGENTS,
            -10**9,
            dtype=np.int64,
        )
        self.pending_recover_check = None
        self.prev_open_clearance = np.nan
        self.emergency_breakout_armed = False

        self.last_blue_only_escape_delta = 0.0
        self.last_contact_reds = []
        self.last_separation_distances = []
        self.last_separation_shift = 0.0

        self.is_corner_episode = False
        self.is_pressure_episode = False
        self.is_post_hit_episode = False
        self.post_hit_difficulty = "none"
        self.post_hit_cooldown_bonus_armed = False

        self.latest_obs = None
        self.last_teacher_obs = None
        self.last_teacher_actions = None
        self.last_teacher_mask = None
        self._teacher_action_cache = None
        self._teacher_action_cache_remaining = 0
        self._teacher_action_cache_enabled = True
        self.teacher_debug_calls = 0

        self.obstacle_stats = {}

        self.reward_accum = {
            'survival': 0.0, 'radial': 0.0, 'emergency': 0.0,
            'safety_balance': 0.0, 'wall_danger': 0.0, 'open': 0.0,
            'encircle': 0.0, 'blocked': 0.0, 'collision': 0.0,
            'stall': 0.0, 'terminal': 0.0,
            'hit': 0.0, 'recover': 0.0,
            'safety_ratio': 0.0, 'encircle_ray': 0.0,
            'lateral': 0.0, 'near_miss': 0.0,
            'contact_margin': 0.0,
            'post_hit_evasion': 0.0, 'cooldown_clear': 0.0,
            'open_direction': 0.0, 'open_direction_progress': 0.0,
            'center': 0.0,
            'vertical_safe_evasion': 0.0, 'vertical_boundary': 0.0,
            'vertical_evasion': 0.0, 'emergency_breakout': 0.0,
            'breakout_event': 0.0,
        }

    def set_seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def set_curriculum_stage(self, stage):
        self.curriculum.stage = stage

    def _linear_velocity(self, body_id):
        dof_adr = self.model.jnt_dofadr[self.model.body_jntadr[body_id]]
        return self.data.qvel[dof_adr:dof_adr + 3].copy()

    def _set_linear_velocity(self, body_id, velocity):
        dof_adr = self.model.jnt_dofadr[self.model.body_jntadr[body_id]]
        self.data.qvel[dof_adr:dof_adr + 3] = velocity

    def _clamp_body_speed(self, body_id, speed_limit):
        velocity = self._linear_velocity(body_id)
        speed = float(np.linalg.norm(velocity))
        if speed > speed_limit:
            self._set_linear_velocity(
                body_id,
                velocity * (speed_limit / speed),
            )

    def _kill_red(self, rid):
        adr = self.model.jnt_qposadr[self.model.body_jntadr[rid]]
        self.data.qpos[adr:adr + 3] = [0.0, 0.0, -50.0]
        self._set_linear_velocity(rid, np.zeros(3))
        mujoco.mj_forward(self.model, self.data)

    @staticmethod
    def _build_lidar_directions():
        horizontal_count = max(8, LIDAR_RAYS // 2)
        remaining = LIDAR_RAYS - horizontal_count
        upward_count = remaining // 2
        downward_count = remaining - upward_count
        elevation = np.deg2rad(25.0)
        xy_radius = np.cos(elevation)
        z_component = np.sin(elevation)
        d = []
        for a in np.linspace(
            0.0,
            2.0 * np.pi,
            horizontal_count,
            endpoint=False,
        ):
            d.append([np.cos(a), np.sin(a), 0.0])
        for a in np.linspace(
            0.0,
            2.0 * np.pi,
            upward_count,
            endpoint=False,
        ):
            d.append(
                [
                    xy_radius * np.cos(a),
                    xy_radius * np.sin(a),
                    z_component,
                ]
            )
        for a in np.linspace(
            0.0,
            2.0 * np.pi,
            downward_count,
            endpoint=False,
        ):
            d.append(
                [
                    xy_radius * np.cos(a),
                    xy_radius * np.sin(a),
                    -z_component,
                ]
            )
        return np.asarray(d, dtype=np.float64)

    @staticmethod
    def _build_horizontal_scan_directions():
        angles = np.linspace(
            0.0,
            2.0 * np.pi,
            BLUE_OPEN_DIRECTION_SCAN_RAYS,
            endpoint=False,
        )
        return np.stack(
            (
                np.cos(angles),
                np.sin(angles),
                np.zeros_like(angles),
            ),
            axis=1,
        )

    def _get_open_direction_scan(self, ego_pos):
        """Scan horizontal escape clearance without the blue body blocking."""
        values = np.empty(
            BLUE_OPEN_DIRECTION_SCAN_RAYS,
            dtype=np.float64,
        )
        geomid = np.array([-1], dtype=np.int32)
        for index, direction in enumerate(
            self.open_direction_scan_directions
        ):
            distance = mujoco.mj_ray(
                self.model,
                self.data,
                ego_pos,
                direction,
                None,
                1,
                self.blue_id,
                geomid,
            )
            values[index] = (
                distance
                if 0.0 < distance < LIDAR_MAX_RANGE
                else LIDAR_MAX_RANGE
            )
        return values / LIDAR_MAX_RANGE

    def _scan_lidar(self, ego_pos, exclude_body=-1):
        values = np.empty(LIDAR_RAYS, dtype=np.float64)
        geom_ids = np.full(LIDAR_RAYS, -1, dtype=np.int32)
        geomid = np.array([-1], dtype=np.int32)
        for idx, d in enumerate(self.lidar_directions):
            geomid[0] = -1
            dist = mujoco.mj_ray(
                self.model,
                self.data,
                ego_pos,
                d,
                None,
                1,
                exclude_body,
                geomid,
            )
            values[idx] = dist if 0.0 < dist < LIDAR_MAX_RANGE else LIDAR_MAX_RANGE
            geom_ids[idx] = int(geomid[0])
        return values / LIDAR_MAX_RANGE, geom_ids

    def _get_lidar_data(self, ego_pos, exclude_body=-1):
        values, _ = self._scan_lidar(ego_pos, exclude_body)
        return values

    def _is_line_blocked(self, start, end, exclude_body=-1):
        direction = end - start
        dist = np.linalg.norm(direction)
        if dist < 1e-6:
            return False
        direction = direction / dist
        geomid = np.array([-1], dtype=np.int32)
        ray_dist = mujoco.mj_ray(self.model, self.data, start, direction, None, 1, exclude_body, geomid)
        return 0.0 < ray_dist < dist

    def _aabb_overlap(self, pos1, size1, pos2, size2, margin=1.0):
        return (abs(pos1[0] - pos2[0]) < size1[0] + size2[0] + margin and
                abs(pos1[1] - pos2[1]) < size1[1] + size2[1] + margin and
                abs(pos1[2] - pos2[2]) < size1[2] + size2[2] + margin)

    def _generate_obstacles(self, num_obs, blue_start, red_starts):
        self.obstacle_stats = {
            "requested": num_obs,
            "placed_through": 0,
            "placed_hanging": 0,
            "placed_standing": 0,
            "placed_normal": 0,
            "failed": 0,
            "min_passage_width": float('inf'),
            "connected": True,
        }

        through_count = num_obs // 2
        remaining = num_obs - through_count
        hanging_count = remaining // 3
        standing_count = remaining // 3
        normal_count = remaining - hanging_count - standing_count

        categories = (["through"] * through_count +
                      ["hanging"] * hanging_count +
                      ["standing"] * standing_count +
                      ["normal"] * normal_count)
        self.rng.shuffle(categories)

        obstacle_data = []

        cells = [(-8 + i * 4, -4 + i * 4, -6 + j * 4, -2 + j * 4)
                 for i in range(4) for j in range(3)]
        self.rng.shuffle(cells)

        wall_inner = WALL_INNER_SURFACE
        min_passage = OBSTACLE_MIN_PASSAGE_WIDTH

        for idx, cat in enumerate(categories):
            if idx >= MAX_OBSTACLES:
                break
            obs_body_id = self.obs_ids[idx]
            geom_id = self.obs_geom_ids[idx]

            sx = self.rng.uniform(*OBSTACLE_HORIZONTAL_SIZE_RANGE)
            sy = self.rng.uniform(*OBSTACLE_HORIZONTAL_SIZE_RANGE)

            if cat == "through":
                sz = 2.75
                z_center = 2.75
            elif cat == "hanging":
                z_min = OBSTACLE_HANGING_BOTTOM_CLEARANCE
                z_max = 5.5
                sz = (z_max - z_min) / 2.0
                z_center = (z_min + z_max) / 2.0
            elif cat == "standing":
                z_min = 0.0
                z_max = 5.5 - OBSTACLE_STANDING_TOP_CLEARANCE
                sz = (z_max - z_min) / 2.0
                z_center = (z_min + z_max) / 2.0
            else:
                total_h = self.rng.uniform(*OBSTACLE_NORMAL_HEIGHT_RANGE)
                sz = total_h / 2.0
                z_center = self.rng.uniform(sz + 0.1, 5.5 - sz - 0.1)

            size = np.array([sx, sy, sz])

            placed = False
            for x_min, x_max, y_min, y_max in cells:
                for _ in range(30):
                    low_x = max(x_min + sx, -wall_inner + sx + min_passage)
                    high_x = min(x_max - sx, wall_inner - sx - min_passage)
                    low_y = max(y_min + sy, -wall_inner + sy + min_passage)
                    high_y = min(y_max - sy, wall_inner - sy - min_passage)
                    if low_x >= high_x or low_y >= high_y:
                        continue

                    pos_x = self.rng.uniform(low_x, high_x)
                    pos_y = self.rng.uniform(low_y, high_y)
                    pos = np.array([pos_x, pos_y, z_center])

                    if np.linalg.norm(pos[:2] - blue_start[:2]) < OBSTACLE_SAFE_DIST_FROM_SPAWN:
                        continue
                    if not all(np.linalg.norm(pos[:2] - rp[:2]) >= OBSTACLE_SAFE_DIST_FROM_SPAWN
                               for rp in red_starts):
                        continue

                    overlap = False
                    for o in obstacle_data:
                        dx = abs(pos[0] - o["pos"][0]) - (sx + o["size"][0])
                        dy = abs(pos[1] - o["pos"][1]) - (sy + o["size"][1])
                        if dx < min_passage and dy < min_passage:
                            overlap = True
                            break
                    if overlap:
                        continue

                    obstacle_data.append({"pos": pos, "size": size, "cat": cat})
                    self.model.body_pos[obs_body_id] = pos
                    self.model.geom_size[geom_id] = size
                    self.model.geom_contype[geom_id] = 1
                    self.model.geom_conaffinity[geom_id] = 1
                    placed = True

                    if cat == "through":
                        self.obstacle_stats["placed_through"] += 1
                    elif cat == "hanging":
                        self.obstacle_stats["placed_hanging"] += 1
                    elif cat == "standing":
                        self.obstacle_stats["placed_standing"] += 1
                    else:
                        self.obstacle_stats["placed_normal"] += 1
                    break
                if placed:
                    break

            if not placed:
                self.model.body_pos[obs_body_id] = np.array([0, 0, -50.0])
                self.model.geom_contype[geom_id] = 0
                self.model.geom_conaffinity[geom_id] = 0
                self.obstacle_stats["failed"] += 1

        for idx in range(len(categories), MAX_OBSTACLES):
            self.model.body_pos[self.obs_ids[idx]] = np.array([0, 0, -50.0])
            self.model.geom_contype[self.obs_geom_ids[idx]] = 0
            self.model.geom_conaffinity[self.obs_geom_ids[idx]] = 0

        self.active_obstacles = obstacle_data

        min_width = float('inf')
        for o in obstacle_data:
            sx, sy = o["size"][0], o["size"][1]
            x, y = o["pos"][0], o["pos"][1]
            min_width = min(min_width,
                            wall_inner - (x + sx),
                            (x - sx) - (-wall_inner),
                            wall_inner - (y + sy),
                            (y - sy) - (-wall_inner))
        for i in range(len(obstacle_data)):
            for j in range(i + 1, len(obstacle_data)):
                o1, o2 = obstacle_data[i], obstacle_data[j]
                dx = abs(o1["pos"][0] - o2["pos"][0]) - (o1["size"][0] + o2["size"][0])
                dy = abs(o1["pos"][1] - o2["pos"][1]) - (o1["size"][1] + o2["size"][1])
                if dx > 0 and dy <= 0:
                    min_width = min(min_width, dx)
                elif dy > 0 and dx <= 0:
                    min_width = min(min_width, dy)
                elif dx > 0 and dy > 0:
                    min_width = min(min_width, min(dx, dy))
        self.obstacle_stats["min_passage_width"] = float(min_width) if min_width != float('inf') else 0.0

        res = 0.2
        x_range = np.arange(-10, 10 + res, res)
        y_range = np.arange(-10, 10 + res, res)
        blocked = np.zeros((len(x_range), len(y_range)), dtype=bool)

        for o in obstacle_data:
            z_min = o["pos"][2] - o["size"][2]
            if z_min <= 0.1:
                sx = o["size"][0] + AGENT_RADIUS
                sy = o["size"][1] + AGENT_RADIUS
                x_min, x_max = o["pos"][0] - sx, o["pos"][0] + sx
                y_min, y_max = o["pos"][1] - sy, o["pos"][1] + sy
                ix_min = max(0, int((x_min - (-10)) / res))
                ix_max = min(len(x_range) - 1, int((x_max - (-10)) / res))
                iy_min = max(0, int((y_min - (-10)) / res))
                iy_max = min(len(y_range) - 1, int((y_max - (-10)) / res))
                blocked[ix_min:ix_max + 1, iy_min:iy_max + 1] = True

        start_ix = int((blue_start[0] - (-10)) / res)
        start_iy = int((blue_start[1] - (-10)) / res)
        start_ix = np.clip(start_ix, 0, len(x_range) - 1)
        start_iy = np.clip(start_iy, 0, len(y_range) - 1)

        if blocked[start_ix, start_iy]:
            self.obstacle_stats["connected"] = False
        else:
            visited = np.zeros_like(blocked, dtype=bool)
            q = deque()
            q.append((start_ix, start_iy))
            visited[start_ix, start_iy] = True
            connected = False
            while q:
                ix, iy = q.popleft()
                if ix == 0 or ix == len(x_range) - 1 or iy == 0 or iy == len(y_range) - 1:
                    connected = True
                    break
                for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    nx, ny = ix + dx, iy + dy
                    if 0 <= nx < len(x_range) and 0 <= ny < len(y_range):
                        if not visited[nx, ny] and not blocked[nx, ny]:
                            visited[nx, ny] = True
                            q.append((nx, ny))
            self.obstacle_stats["connected"] = connected

    def _reset_corner_scenario(self, num_reds):
        """
        墙角被堵场景：
        - 蓝球在角落，距两面墙 0.3~0.6m
        - 三红球围绕"逃出方向"±60° 分布（jitter ±5°，避免初始重叠）
        - 红球 z 跟随蓝球 z ± 0.15，避免 3D 距离失真
        """
        corner_signs = [(+1, +1), (+1, -1), (-1, +1), (-1, -1)]
        sx, sy = corner_signs[int(self.rng.integers(0, 4))]

        wall_clear_x = self.rng.uniform(*CORNER_TRAIN_WALL_CLEARANCE)
        wall_clear_y = self.rng.uniform(*CORNER_TRAIN_WALL_CLEARANCE)
        blue_x = sx * (WALL_INNER_CENTER_LIMIT - wall_clear_x)
        blue_y = sy * (WALL_INNER_CENTER_LIMIT - wall_clear_y)
        blue_z = self.rng.uniform(0.8, 1.2)
        blue_start = np.array([blue_x, blue_y, blue_z], dtype=np.float64)

        escape_dir = np.array([-sx, -sy], dtype=np.float64)
        escape_dir = escape_dir / np.linalg.norm(escape_dir)
        escape_angle = float(np.arctan2(escape_dir[1], escape_dir[0]))

        base_offsets = [
            -CORNER_TRAIN_RED_ANGLE_SPREAD,
            0.0,
            +CORNER_TRAIN_RED_ANGLE_SPREAD,
        ]

        red_starts = []
        margin = 0.5
        for i in range(num_reds):
            if i < len(base_offsets):
                offset_deg = base_offsets[i]
            else:
                offset_deg = self.rng.uniform(-70.0, 70.0)

            jitter = self.rng.uniform(
                -CORNER_TRAIN_RED_ANGLE_JITTER,
                CORNER_TRAIN_RED_ANGLE_JITTER,
            )
            total_angle = escape_angle + np.deg2rad(offset_deg + jitter)

            dist = self.rng.uniform(*CORNER_TRAIN_RED_DIST)

            rx = blue_x + dist * np.cos(total_angle)
            ry = blue_y + dist * np.sin(total_angle)
            # 【修复】红球 z 跟随蓝球 z
            rz = blue_z + self.rng.uniform(
                -CORNER_TRAIN_RED_Z_JITTER,
                CORNER_TRAIN_RED_Z_JITTER,
            )

            rx = float(np.clip(rx, -WALL_INNER_CENTER_LIMIT + margin, WALL_INNER_CENTER_LIMIT - margin))
            ry = float(np.clip(ry, -WALL_INNER_CENTER_LIMIT + margin, WALL_INNER_CENTER_LIMIT - margin))

            red_starts.append(np.array([rx, ry, rz], dtype=np.float64))

        return blue_start, red_starts

    def _sample_uniform_red_starts(self, num_reds, blue_start):
        """Sample pursuers across the arena, independent of the blue spawn."""
        red_starts = []
        min_red_separation = (
            2.0 * AGENT_RADIUS * RED_MUTUAL_MIN_SEP_RATIO
        )
        for _ in range(num_reds):
            for _ in range(512):
                position = self.rng.uniform(
                    [-8.0, -8.0, 0.5],
                    [8.0, 8.0, 3.0],
                )
                if (
                    np.linalg.norm(position - blue_start)
                    <= MIN_START_DISTANCE
                ):
                    continue
                if any(
                    np.linalg.norm(position - other)
                    < min_red_separation
                    for other in red_starts
                ):
                    continue
                red_starts.append(position)
                break
            else:
                raise RuntimeError(
                    "Unable to place red agents with uniform distribution"
                )
        return red_starts

    def _reset_pressure_scenario(self, num_reds):
        """Spawn around the blue agent with the next contact nearly fatal."""
        blue_start = self.rng.uniform(
            [-6.5, -6.5, 0.8],
            [6.5, 6.5, 1.5],
        )
        gap_angle = self.rng.uniform(0.0, 2.0 * np.pi)
        base_angles = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
        base_angles += gap_angle

        red_starts = []
        base_angle = self.rng.uniform(0.0, 2.0 * np.pi)
        for i in range(num_reds):
            angle = base_angles[i % len(base_angles)]
            angle += np.deg2rad(
                self.rng.uniform(
                    -PRESSURE_TRAIN_RED_ANGLE_JITTER,
                    PRESSURE_TRAIN_RED_ANGLE_JITTER,
                )
            )
            angle += base_angle
            distance = PRESSURE_TRAIN_RED_RING[
                i % len(PRESSURE_TRAIN_RED_RING)
            ]
            position = blue_start + np.array(
                [distance * np.cos(angle), distance * np.sin(angle), 0.0]
            )
            position[:2] = np.clip(position[:2], -8.0, 8.0)
            position[2] = np.clip(
                blue_start[2] + self.rng.uniform(-0.15, 0.15),
                FLOOR_CENTER_LIMIT + 0.05,
                CEILING_CENTER_LIMIT - 0.05,
            )
            red_starts.append(position)

        start_hp = float(
            self.rng.choice(
                PRESSURE_TRAIN_START_HP,
                p=PRESSURE_TRAIN_START_HP_PROBS,
            )
        )
        if start_hp >= BLUE_MAX_HP:
            blue_hit_count = 0
            invuln_steps = 0
        elif start_hp > BLUE_DAMAGE_PER_HIT:
            blue_hit_count = 1
            invuln_steps = 0
        else:
            blue_hit_count = 2
            invuln_steps = int(
                self.rng.integers(*PRESSURE_TRAIN_FINISH_INVULN_STEPS)
            )
        return (
            blue_start,
            red_starts,
            start_hp,
            blue_hit_count,
            invuln_steps,
        )

    def _reset_post_hit_scenario(self, num_reds, training_curriculum=False):
        """Start after the second hit, before the lethal contact can land."""
        if training_curriculum:
            profile_index = int(
                self.rng.choice(
                    len(POST_HIT_TRAIN_RING_PROFILES),
                    p=POST_HIT_TRAIN_PROFILE_PROBS,
                )
            )
            red_ring, angle_jitter = POST_HIT_TRAIN_RING_PROFILES[
                profile_index
            ]
            difficulty = ("easy", "medium", "hard")[profile_index]
        else:
            red_ring = POST_HIT_TRAIN_RED_RING
            angle_jitter = POST_HIT_TRAIN_RED_ANGLE_JITTER
            difficulty = "hard"

        blue_start = self.rng.uniform(
            [-5.0, -5.0, 0.8],
            [5.0, 5.0, 1.5],
        )
        base_angle = self.rng.uniform(0.0, 2.0 * np.pi)
        base_angles = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])

        red_starts = []
        for i in range(num_reds):
            angle = base_angle + base_angles[i % len(base_angles)]
            angle += np.deg2rad(
                self.rng.uniform(
                    -angle_jitter,
                    angle_jitter,
                )
            )
            distance = red_ring[i % len(red_ring)]
            position = blue_start + np.array(
                [distance * np.cos(angle), distance * np.sin(angle), 0.0]
            )
            position[:2] = np.clip(position[:2], -8.0, 8.0)
            position[2] = np.clip(
                blue_start[2] + self.rng.uniform(-0.12, 0.12),
                FLOOR_CENTER_LIMIT + 0.05,
                CEILING_CENTER_LIMIT - 0.05,
            )
            red_starts.append(position)

        invuln_steps = int(
            self.rng.integers(*POST_HIT_TRAIN_INVULN_STEPS)
        )
        return (
            blue_start,
            red_starts,
            POST_HIT_TRAIN_START_HP,
            2,
            invuln_steps,
            difficulty,
        )

    def _all_safety_surfaces(self, point, threshold=np.inf, agent_idx=None, red_positions=None):
        surfaces = [
            {"clearance": WALL_INNER_CENTER_LIMIT - point[0], "normal": np.array([-1.0, 0.0, 0.0]), "type": "wall"},
            {"clearance": WALL_INNER_CENTER_LIMIT + point[0], "normal": np.array([1.0, 0.0, 0.0]), "type": "wall"},
            {"clearance": WALL_INNER_CENTER_LIMIT - point[1], "normal": np.array([0.0, -1.0, 0.0]), "type": "wall"},
            {"clearance": WALL_INNER_CENTER_LIMIT + point[1], "normal": np.array([0.0, 1.0, 0.0]), "type": "wall"},
            {"clearance": CEILING_CENTER_LIMIT - point[2], "normal": np.array([0.0, 0.0, -1.0]), "type": "ceiling"},
            {"clearance": point[2] - FLOOR_CENTER_LIMIT, "normal": np.array([0.0, 0.0, 1.0]), "type": "floor"},
        ]
        for o in self.active_obstacles:
            expanded = o["size"] + AGENT_RADIUS
            lower, upper = o["pos"] - expanded, o["pos"] + expanded
            closest = np.minimum(np.maximum(point, lower), upper)
            delta = point - closest
            out_dist = float(np.linalg.norm(delta))
            if out_dist > 1e-9:
                surfaces.append({"clearance": out_dist, "normal": delta / out_dist, "type": "obstacle"})
            else:
                faces = np.concatenate([point - lower, upper - point])
                idx = int(np.argmin(faces))
                n = np.zeros(3)
                n[idx if idx < 3 else idx - 3] = -1.0 if idx < 3 else 1.0
                surfaces.append({"clearance": -float(faces[idx]), "normal": n, "type": "obstacle"})
        if agent_idx is not None and red_positions is not None:
            for j, other_pos in enumerate(red_positions):
                if j != agent_idx and not self.agent_dead[j]:
                    delta = point - other_pos
                    dist = float(np.linalg.norm(delta))
                    surfaces.append({"clearance": dist - 2.0 * AGENT_RADIUS,
                                     "normal": delta / (dist + 1e-8), "type": "teammate"})
        return [s for s in surfaces if float(s["clearance"]) <= threshold]

    def _project_velocity_against_surfaces(self, point, velocity,
                                            agent_idx=None, red_positions=None,
                                            speed_limit=None):
        if speed_limit is None:
            speed_limit = RED_SPEED_LIMIT

        vel = np.asarray(velocity, dtype=np.float64).copy()

        surfaces = self._all_safety_surfaces(
            point, SAFETY_WARN_CLEARANCE, agent_idx, red_positions
        )

        hard_normals = []
        soft_surfaces = []
        for surf in surfaces:
            c = float(surf["clearance"])
            n = np.asarray(surf["normal"], dtype=np.float64)
            n = n / (np.linalg.norm(n) + 1e-8)
            if c <= SAFETY_CONTACT_CLEARANCE:
                hard_normals.append((n, c))
            elif c <= SAFETY_INFLUENCE_RANGE:
                soft_surfaces.append((n, c))

        for n, _ in hard_normals:
            v_n = float(np.dot(vel, n))
            if v_n < 0.0:
                vel -= v_n * n * (1.0 - HARD_CONSTRAINT_KEEP)

        for n, c in soft_surfaces:
            v_n = float(np.dot(vel, n))
            if v_n < 0.0:
                ratio = (c - SAFETY_CONTACT_CLEARANCE) / max(
                    1e-6, SAFETY_INFLUENCE_RANGE - SAFETY_CONTACT_CLEARANCE
                )
                ratio = float(np.clip(ratio, 0.0, 1.0))
                vel -= v_n * (1.0 - ratio) * n

        sp = np.linalg.norm(vel)
        if sp > speed_limit:
            vel *= speed_limit / sp
        return vel

    def _get_blue_obs(self):
        b_pos = self.data.xpos[self.blue_id].copy()
        b_vel = self._linear_velocity(self.blue_id)
        red_rel_pos = np.zeros(3 * NUM_AGENTS)
        red_rel_vel = np.zeros(3 * NUM_AGENTS)
        red_dist = np.zeros(NUM_AGENTS)
        red_blocked = np.zeros(NUM_AGENTS)
        for i, rid in enumerate(self.red_ids):
            if self.agent_dead[i]:
                red_rel_pos[i * 3:(i + 1) * 3] = [0, 0, -5]
                red_rel_vel[i * 3:(i + 1) * 3] = [0, 0, 0]
                red_dist[i] = 1.0
                red_blocked[i] = 0.0
                continue
            r_pos = self.data.xpos[rid]
            r_vel = self._linear_velocity(rid)
            red_rel_pos[i * 3:(i + 1) * 3] = (r_pos - b_pos) / 10.0
            red_rel_vel[i * 3:(i + 1) * 3] = (r_vel - b_vel) / 5.0
            red_dist[i] = np.linalg.norm(r_pos - b_pos) / 10.0
            red_blocked[i] = 1.0 if self._is_line_blocked(b_pos, r_pos, exclude_body=self.red_ids[i]) else 0.0
        lidar = self._get_lidar_data(
            b_pos,
            exclude_body=self.blue_id,
        )
        time_ratio = self.step_count / MAX_STEPS
        boundary_dists = np.array([
            (WALL_INNER_CENTER_LIMIT - b_pos[0]) / 10.0,
            (WALL_INNER_CENTER_LIMIT + b_pos[0]) / 10.0,
            (WALL_INNER_CENTER_LIMIT - b_pos[1]) / 10.0,
            (WALL_INNER_CENTER_LIMIT + b_pos[1]) / 10.0,
        ])
        hp_ratio = self.blue_hp / BLUE_MAX_HP
        invuln_ratio = self.blue_invuln_counter / max(1, BLUE_INVULN_STEPS)
        local_obs = np.concatenate([
            b_vel, red_rel_pos, red_rel_vel, red_dist, red_blocked,
            lidar, [time_ratio], boundary_dists, [hp_ratio, invuln_ratio],
        ]).astype(np.float32)
        red_abs_pos = []
        red_abs_vel = []
        for i, rid in enumerate(self.red_ids):
            if self.agent_dead[i]:
                red_abs_pos.append(np.array([0.0, 0.0, -50.0]))
                red_abs_vel.append(np.zeros(3))
            else:
                red_abs_pos.append(self.data.xpos[rid])
                red_abs_vel.append(self._linear_velocity(rid))
        red_abs_pos = np.concatenate(red_abs_pos)
        red_abs_vel = np.concatenate(red_abs_vel)
        obs_abs_pos = np.concatenate([self.data.xpos[bid] for bid in self.obs_ids])
        global_obs = np.concatenate([red_abs_pos, red_abs_vel, obs_abs_pos]).astype(np.float32)
        return np.concatenate([local_obs, global_obs])

    def _blue_memory_valid(self, red_index):
        return (
            not self.agent_dead[red_index]
            and self.step_count - int(
                self.blue_memory_seen_step[red_index]
            ) <= BLUE_TRACK_MEMORY_STEPS
        )

    def _get_red_obs_for_model(self):
        b_pos = self.data.xpos[self.blue_id].copy()
        b_vel = self._linear_velocity(self.blue_id)
        observations = []
        for i, rid in enumerate(self.red_ids):
            e_pos = self.data.xpos[rid].copy()
            e_vel = self._linear_velocity(rid)
            e_quat = self.data.xquat[rid]
            team_rel = []
            for j, oid in enumerate(self.red_ids):
                if i != j:
                    if self.agent_dead[j]:
                        team_rel.append([0.0, 0.0, -5.0])
                    else:
                        team_rel.append((self.data.xpos[oid] - e_pos) / 10.0)
            lidar, geom_ids = self._scan_lidar(
                e_pos,
                exclude_body=rid,
            )
            blue_seen = bool(
                not self.agent_dead[i]
                and np.any(geom_ids == self.blue_geom_id)
            )
            if blue_seen:
                self.blue_memory_pos[i] = b_pos
                self.blue_memory_vel[i] = b_vel
                self.blue_memory_seen_step[i] = self.step_count
            memory_valid = self._blue_memory_valid(i)
            if memory_valid:
                blue_rel_pos = (
                    self.blue_memory_pos[i] - e_pos
                ) / 10.0
                blue_rel_vel = (
                    self.blue_memory_vel[i] - e_vel
                ) / 5.0
                blue_dist = (
                    np.linalg.norm(self.blue_memory_pos[i] - e_pos)
                    / 10.0
                )
                memory_age = (
                    self.step_count
                    - int(self.blue_memory_seen_step[i])
                ) / float(BLUE_TRACK_MEMORY_STEPS)
            else:
                blue_rel_pos = np.zeros(3)
                blue_rel_vel = np.zeros(3)
                blue_dist = 0.0
                memory_age = 1.0
            qw, qx, qy, qz = e_quat
            sy = 2.0 * (qw * qz + qx * qy)
            cy = 1.0 - 2.0 * (qy * qy + qz * qz)
            norm = np.sqrt(sy ** 2 + cy ** 2) + 1e-8
            local_obs = np.concatenate([
                e_vel,
                np.concatenate(team_rel),
                [sy / norm, cy / norm],
                [self.step_count / MAX_STEPS],
                lidar,
                [float(blue_seen)],
                blue_rel_pos,
                blue_rel_vel,
                [blue_dist, memory_age],
            ]).astype(np.float32)
            observations.append(local_obs)
        return np.asarray(observations, dtype=np.float32)

    def _rule_l1_chase(self, red_pos, blue_pos):
        d = blue_pos - red_pos
        n = np.linalg.norm(d)
        return (d / n) * RED_SPEED_LIMIT if n > 1e-6 else np.zeros(3)

    def _rule_l2_avoid(self, red_idx, proposed_vel):
        red_pos = self.data.xpos[self.red_ids[red_idx]]
        vn = np.linalg.norm(proposed_vel)
        if vn < 1e-6:
            return proposed_vel
        v_dir = proposed_vel / vn
        geomid = np.array([-1], dtype=np.int32)
        ray_dist = mujoco.mj_ray(self.model, self.data, red_pos, v_dir, None, 1, -1, geomid)
        if 0 < ray_dist < 1.5:
            surfaces = self._all_safety_surfaces(red_pos, threshold=1.5, agent_idx=red_idx)
            if surfaces:
                nearest = min(surfaces, key=lambda s: s["clearance"])
                n = np.asarray(nearest["normal"])
                n = n / (np.linalg.norm(n) + 1e-8)
                up = np.array([0.0, 0.0, 1.0])
                tangent = np.cross(n, up)
                tn = np.linalg.norm(tangent)
                if tn > 1e-6:
                    tangent = tangent / tn
                    if np.dot(tangent, v_dir) < 0:
                        tangent = -tangent
                    proposed_vel = proposed_vel + tangent * (1.5 - ray_dist) * RED_SPEED_LIMIT * 0.5
        return proposed_vel

    def _rule_l3_predictive(self, red_pos, blue_pos, blue_vel, lookahead=0.5):
        dist = np.linalg.norm(blue_pos - red_pos)
        if dist < 0.1:
            return np.zeros(3)
        t = dist / RED_SPEED_LIMIT
        pred = blue_pos + blue_vel * t * lookahead
        d = pred - red_pos
        n = np.linalg.norm(d)
        return (d / n) * RED_SPEED_LIMIT if n > 1e-6 else np.zeros(3)

    def _search_action(self, red_index, observation):
        """Patrol toward the clearest horizontal lidar ray."""
        lidar = observation[RED_LIDAR_START:RED_LIDAR_END]
        horizontal_count = max(8, LIDAR_RAYS // 2)
        horizontal = lidar[:horizontal_count]
        directions = self.lidar_directions[:horizontal_count]
        neighbor_score = (
            np.roll(horizontal, 1)
            + 2.0 * horizontal
            + np.roll(horizontal, -1)
        )
        # A small deterministic bias prevents all pursuers from stacking on
        # the same search direction when the target is outside the sensor.
        phase = (
            red_index * 2.0 * np.pi / max(1, NUM_AGENTS)
        )
        angles = np.arctan2(directions[:, 1], directions[:, 0])
        neighbor_score += 0.01 * np.cos(angles - phase)
        direction = directions[int(np.argmax(neighbor_score))]
        direction = np.asarray(direction, dtype=np.float64)
        direction[2] = 0.0
        norm = np.linalg.norm(direction)
        return (
            direction / norm * RED_SPEED_LIMIT
            if norm > 1e-8
            else np.zeros(3)
        )

    def _compute_rule_actions(self, stage, speed_ratio=None):
        if speed_ratio is None:
            speed_ratio = RULE_PURSUER_SPEED_RATIO
        red_obs = self._get_red_obs_for_model()
        red_positions = [self.data.xpos[rid].copy() for rid in self.red_ids]
        alive = [i for i in range(NUM_AGENTS) if not self.agent_dead[i]]
        actions = np.zeros((NUM_AGENTS, 3))
        use_l4 = stage >= 3
        use_l3 = stage >= 4
        if not alive:
            return actions

        remembered = {
            i: (
                self.blue_memory_pos[i].copy(),
                self.blue_memory_vel[i].copy(),
            )
            for i in alive
            if self._blue_memory_valid(i)
        }
        known_dists = [
            (
                i,
                float(
                    np.linalg.norm(
                        remembered[i][0] - red_positions[i]
                    )
                ),
            )
            for i in remembered
        ]
        known_dists.sort(key=lambda item: item[1])
        closest_idx = known_dists[0][0] if known_dists else None

        for i in alive:
            if i not in remembered:
                vel = self._search_action(i, red_obs[i])
                vel = self._rule_l2_avoid(i, vel)
                actions[i] = vel
                continue

            blue_pos, blue_vel = remembered[i]
            if use_l3:
                vel = self._rule_l3_predictive(
                    red_positions[i],
                    blue_pos,
                    blue_vel,
                )
            else:
                vel = self._rule_l1_chase(red_positions[i], blue_pos)

            if use_l4 and closest_idx is not None and i != closest_idx:
                speed = float(np.linalg.norm(blue_vel))
                forward = (
                    blue_vel / speed
                    if speed > 0.5
                    else np.array([1.0, 0.0, 0.0])
                )
                left = np.array([-forward[1], forward[0], 0.0])
                side = 1.0 if i % 2 == 0 else -1.0
                flank_target = (
                    blue_pos + side * left * 1.5 + forward * 1.0
                )
                delta = flank_target - red_positions[i]
                norm = np.linalg.norm(delta)
                if norm > 1e-6:
                    vel = delta / norm * RED_SPEED_LIMIT
            actions[i] = self._rule_l2_avoid(i, vel)
        return actions * float(speed_ratio)

    def _compute_model_red_actions(self):
        red_obs = self._get_red_obs_for_model()
        with self.red_model_lock:
            if self.red_vec_norm is not None:
                norm_obs = self.red_vec_norm.normalize_obs(red_obs)
            else:
                norm_obs = red_obs
            actions, _ = self.red_model.predict(norm_obs, deterministic=True)
        actions = np.asarray(actions, dtype=np.float64).reshape(NUM_AGENTS, 3)
        return np.clip(actions, -1.0, 1.0) * RED_SPEED_LIMIT

    def _select_red_policy_mode(self):
        forced_mode = (
            self.force_red_policy_mode
            if self.force_red_policy_mode in SUPPORTED_RED_POLICY_MODES
            else FORCE_RED_POLICY_MODE
        )
        if forced_mode in SUPPORTED_RED_POLICY_MODES:
            if forced_mode != "mappo" or self.red_model is not None:
                return forced_mode

        if self.policy_sampler is not None:
            return self.policy_sampler.next()

        modes = list(RED_POLICY_MODES)
        probabilities = np.array(
            [
                (
                    RED_POLICY_MAPPO_PROB
                    if self.red_model is not None
                    else 0.0
                ),
                RED_POLICY_RULE_PROB,
                RED_POLICY_RANDOM_PROB,
                RED_POLICY_FIXED_PROB,
            ],
            dtype=np.float64,
        )
        probabilities /= np.sum(probabilities)
        return str(self.rng.choice(modes, p=probabilities))

    def _compute_red_actions(self, alpha, stage):
        if self.red_policy_mode == "mappo" and self.red_model is not None:
            return self._compute_model_red_actions()
        if self.red_policy_mode == "fixed":
            return self._compute_rule_actions(
                1.0,
                speed_ratio=FIXED_PURSUER_SPEED_RATIO,
            )
        if self.red_policy_mode == "random":
            return self.rng.uniform(
                -1.0,
                1.0,
                size=(NUM_AGENTS, 3),
            ) * RED_SPEED_LIMIT
        return self._compute_rule_actions(
            self.curriculum.max_stage,
            speed_ratio=RULE_PURSUER_SPEED_RATIO,
        )

    @staticmethod
    def _teacher_candidate_directions():
        indices = np.arange(TEACHER_DIRECTION_COUNT, dtype=np.float64)
        z = 1.0 - 2.0 * (indices + 0.5) / TEACHER_DIRECTION_COUNT
        radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        golden_angle = np.pi * (3.0 - np.sqrt(5.0))
        angles = indices * golden_angle
        return np.stack(
            [
                radius * np.cos(angles),
                radius * np.sin(angles),
                z,
            ],
            axis=1,
        )

    @staticmethod
    def _teacher_local_directions(headings):
        """Return heading plus turns around two tangent axes."""
        headings = np.asarray(headings, dtype=np.float64)
        if headings.ndim == 1:
            headings = headings[None, :]
        headings = headings / np.maximum(
            np.linalg.norm(headings, axis=1, keepdims=True),
            1e-8,
        )

        world_up = np.broadcast_to(
            np.array([0.0, 0.0, 1.0]),
            headings.shape,
        )
        tangent = np.cross(world_up, headings)
        tangent_norm = np.linalg.norm(tangent, axis=1, keepdims=True)
        fallback = np.cross(
            np.broadcast_to(
                np.array([1.0, 0.0, 0.0]),
                headings.shape,
            ),
            headings,
        )
        tangent = np.where(
            tangent_norm < 0.20,
            fallback,
            tangent,
        )
        tangent /= np.maximum(
            np.linalg.norm(tangent, axis=1, keepdims=True),
            1e-8,
        )
        bitangent = np.cross(headings, tangent)
        bitangent /= np.maximum(
            np.linalg.norm(bitangent, axis=1, keepdims=True),
            1e-8,
        )

        options = [headings]
        for axis in (tangent, bitangent):
            for angle_degrees in TEACHER_LOCAL_TURN_DEGREES:
                angle = np.deg2rad(angle_degrees)
                for sign in (-1.0, 1.0):
                    option = (
                        headings * np.cos(angle)
                        + sign * axis * np.sin(angle)
                    )
                    options.append(option)
        directions = np.stack(options, axis=1)
        return directions / np.maximum(
            np.linalg.norm(directions, axis=2, keepdims=True),
            1e-8,
        )

    @staticmethod
    def _advance_teacher_simulation(
        sim_blue,
        sim_red,
        directions,
        blue_delta,
        red_delta,
        limit,
        steps,
    ):
        """Advance simplified blue/red motion and return per-step metrics."""
        sim_blue = np.asarray(sim_blue, dtype=np.float64).copy()
        sim_red = np.asarray(sim_red, dtype=np.float64).copy()
        directions = np.asarray(directions, dtype=np.float64)
        z_min = FLOOR_CENTER_LIMIT
        z_max = CEILING_CENTER_LIMIT
        closest_series = np.empty(
            (steps, sim_blue.shape[0]),
            dtype=np.float64,
        )
        gap_series = np.empty_like(closest_series)
        wall_series = np.empty_like(closest_series)

        for step_idx in range(steps):
            sim_blue += directions * blue_delta
            sim_blue[:, 0] = np.clip(sim_blue[:, 0], -limit, limit)
            sim_blue[:, 1] = np.clip(sim_blue[:, 1], -limit, limit)
            sim_blue[:, 2] = np.clip(sim_blue[:, 2], z_min, z_max)

            # The fixed pursuer used by Stage 9 evaluation is the Stage-1
            # L1 chase (with local L2 obstacle avoidance), not the predictive
            # L3/L4 rule pursuer. Keep teacher labels aligned with that
            # opponent by advancing every red directly toward current blue.
            chase_direction = sim_blue[:, None, :] - sim_red
            chase_norm = np.linalg.norm(
                chase_direction,
                axis=2,
                keepdims=True,
            )
            sim_red += (
                chase_direction
                / np.maximum(chase_norm, 1e-6)
                * red_delta
            )
            sim_red[:, :, 0] = np.clip(
                sim_red[:, :, 0],
                -limit,
                limit,
            )
            sim_red[:, :, 1] = np.clip(
                sim_red[:, :, 1],
                -limit,
                limit,
            )
            sim_red[:, :, 2] = np.clip(
                sim_red[:, :, 2],
                z_min,
                z_max,
            )

            sorted_dists = np.sort(
                np.linalg.norm(
                    sim_red - sim_blue[:, None, :],
                    axis=2,
                ),
                axis=1,
            )
            closest_series[step_idx] = sorted_dists[:, 0]
            gap_series[step_idx] = (
                sorted_dists[:, 1] - sorted_dists[:, 0]
                if sorted_dists.shape[1] > 1
                else 0.0
            )
            wall_series[step_idx] = np.minimum.reduce(
                [
                    limit - np.abs(sim_blue[:, 0]),
                    limit - np.abs(sim_blue[:, 1]),
                    z_max - sim_blue[:, 2],
                    sim_blue[:, 2] - z_min,
                ]
            )

        return (
            sim_blue,
            sim_red,
            closest_series,
            gap_series,
            wall_series,
        )

    @staticmethod
    def _teacher_trajectory_score(
        closest_series,
        gap_series,
        wall_series,
    ):
        """Score simulated trajectories while prioritizing contact margin."""
        contact_radius = 2.0 * AGENT_RADIUS + 0.05
        closest = np.asarray(closest_series)
        gaps = np.asarray(gap_series)
        walls = np.asarray(wall_series)
        contact_steps = np.sum(closest < contact_radius, axis=0)
        wall_violations = np.sum(walls < 0.35, axis=0)
        return (
            3.0 * np.mean(np.minimum(closest, 3.0), axis=0)
            + 1.5 * np.min(closest, axis=0)
            + 0.35 * np.mean(np.minimum(gaps, 2.0), axis=0)
            + 0.35 * np.mean(np.minimum(walls, 1.5), axis=0)
            - 20.0 * contact_steps
            - 2.0 * wall_violations
        )

    def _teacher_student_retention_margin(self):
        """Keep student actions only when the state is not already lethal."""
        if self.is_pressure_episode or self.is_post_hit_episode:
            return TEACHER_STUDENT_DANGER_RETENTION_MARGIN
        if self.is_corner_episode:
            return TEACHER_STUDENT_CORNER_RETENTION_MARGIN
        return TEACHER_STUDENT_RETENTION_MARGIN

    def _compute_escape_teacher_action(
        self,
        stage,
        student_action=None,
    ):
        """Return a predictive fixed-pursuer escape action in policy range.

        A broad direction screen selects promising beams, then each beam
        repeatedly commits to a short tangent-plane turn. This closed-loop
        rollout sees how a direction that survives the current contact can be
        herded into the next one and scores that future before returning the
        first action. When the student action is supplied, it is evaluated as
        one additional beam and retained unless the teacher is clearly safer.
        """
        if (
            self._teacher_action_cache_enabled
            and
            self._teacher_action_cache_remaining > 0
            and self._teacher_action_cache is not None
        ):
            self._teacher_action_cache_remaining -= 1
            return self._teacher_action_cache.copy()

        blue_pos = self.data.xpos[self.blue_id].copy()
        red_positions = np.asarray(
            [
                self.data.xpos[rid].copy()
                for rid in self.red_ids
            ],
            dtype=np.float64,
        )
        alive = [
            idx for idx in range(NUM_AGENTS)
            if not self.agent_dead[idx]
        ]
        if not alive:
            return np.ones(3, dtype=np.float32) / np.sqrt(3.0)

        blue_ratio = self.curriculum.get_stage_config()[0]
        blue_speed = BLUE_SPEED_LIMIT * blue_ratio
        blue_delta = blue_speed * DT
        red_delta = RED_SPEED_LIMIT * FIXED_PURSUER_SPEED_RATIO * DT
        initial_dists = np.asarray(
            [
                np.linalg.norm(red_positions[idx] - blue_pos)
                for idx in alive
            ],
            dtype=np.float64,
        )
        initial_closest = float(np.min(initial_dists))
        lidar = (
            self._get_lidar_data(
                blue_pos,
                exclude_body=self.blue_id,
            )
            * LIDAR_MAX_RANGE
        )
        limit = WALL_INNER_CENTER_LIMIT

        teacher_direction_count = TEACHER_DIRECTION_COUNT
        directions = self._teacher_candidate_directions()
        student_target = None
        student_direction = None
        if student_action is not None:
            student_target = np.clip(
                np.asarray(student_action, dtype=np.float64).reshape(3),
                -1.0,
                1.0,
            )
            student_norm = float(np.linalg.norm(student_target))
            if student_norm > TEACHER_STUDENT_MIN_ACTION_NORM:
                student_direction = student_target / student_norm
                directions = np.vstack(
                    [directions, student_direction[None, :]]
                )
        sim_blue = np.repeat(
            blue_pos[None, :],
            directions.shape[0],
            axis=0,
        )
        alive_positions = red_positions[alive]
        sim_red = np.repeat(
            alive_positions[None, :, :],
            directions.shape[0],
            axis=0,
        )
        (
            sim_blue,
            sim_red,
            closest_series,
            gap_series,
            wall_series,
        ) = self._advance_teacher_simulation(
            sim_blue,
            sim_red,
            directions,
            blue_delta,
            red_delta,
            limit,
            TEACHER_SCREEN_STEPS,
        )

        ray_alignment = directions @ self.lidar_directions.T
        masked_lidar = np.where(
            ray_alignment > 0.70,
            lidar[None, :],
            LIDAR_MAX_RANGE,
        )
        obstacle_clearance = np.min(masked_lidar, axis=1)
        wall_clearance = np.min(wall_series, axis=0)
        final_wall_clearance = np.minimum(
            limit - np.abs(sim_blue[:, 0]),
            limit - np.abs(sim_blue[:, 1]),
        )
        final_height_clearance = np.minimum(
            CEILING_CENTER_LIMIT - sim_blue[:, 2],
            sim_blue[:, 2] - FLOOR_CENTER_LIMIT,
        )
        final_radius = np.linalg.norm(sim_blue[:, :2], axis=1)
        final_closest = closest_series[-1]
        mean_closest = np.mean(closest_series, axis=0)
        outward_progress = final_closest - initial_closest
        mean_gap = np.mean(gap_series, axis=0)
        contact_steps = np.sum(
            closest_series < 2.0 * AGENT_RADIUS + 0.05,
            axis=0,
        )
        screen_scores = (
            8.0 * final_closest
            + 3.0 * mean_closest
            + 5.0 * np.min(closest_series, axis=0)
            + 10.0 * outward_progress
            + 0.35 * mean_gap
            + 1.5 * np.minimum(wall_clearance, 1.5)
            + 4.0 * np.minimum(final_wall_clearance, 2.0)
            + 1.0 * np.minimum(obstacle_clearance, 2.0)
        )
        screen_scores -= 20.0 * contact_steps
        screen_scores -= 40.0 * np.maximum(
            0.0,
            0.45 - wall_clearance,
        )
        screen_scores -= 25.0 * np.maximum(
            0.0,
            0.75 - final_wall_clearance,
        )
        screen_scores -= 20.0 * np.maximum(
            0.0,
            0.65 - final_height_clearance,
        )
        screen_scores -= 4.0 * np.maximum(
            0.0,
            final_radius - 5.0,
        )
        screen_scores -= 2.0 * np.abs(
            sim_blue[:, 2]
            - 0.5 * (CEILING_CENTER_LIMIT + FLOOR_CENTER_LIMIT)
        )
        screen_scores -= 10.0 * np.maximum(
            0.0,
            0.55 - obstacle_clearance,
        )

        beam_count = min(TEACHER_CLOSED_LOOP_BEAMS, directions.shape[0])
        beam_indices = np.argsort(-screen_scores)[:beam_count].copy()
        student_beam_position = None
        if student_direction is not None:
            student_candidate_index = teacher_direction_count
            if student_candidate_index not in beam_indices:
                beam_indices[-1] = student_candidate_index
            student_beam_position = int(np.flatnonzero(
                beam_indices == student_candidate_index
            )[0])
        directions = directions[beam_indices]
        initial_directions = directions.copy()
        sim_blue = sim_blue[beam_indices]
        sim_red = sim_red[beam_indices]
        scores = screen_scores[beam_indices].copy()
        trajectory_min = np.min(closest_series[:, beam_indices], axis=0)

        remaining_steps = TEACHER_HORIZON_STEPS - TEACHER_SCREEN_STEPS
        while remaining_steps > 0:
            block_steps = min(TEACHER_REPLAN_STEPS, remaining_steps)
            local_directions = self._teacher_local_directions(directions)
            num_beams, num_options = local_directions.shape[:2]
            branch_blue = np.repeat(sim_blue, num_options, axis=0)
            branch_red = np.repeat(sim_red, num_options, axis=0)
            branch_directions = local_directions.reshape(-1, 3)
            (
                branch_blue,
                branch_red,
                branch_closest,
                branch_gap,
                branch_wall,
            ) = self._advance_teacher_simulation(
                branch_blue,
                branch_red,
                branch_directions,
                blue_delta,
                red_delta,
                limit,
                block_steps,
            )
            branch_scores = self._teacher_trajectory_score(
                branch_closest,
                branch_gap,
                branch_wall,
            ).reshape(num_beams, num_options)
            selected_options = np.argmax(branch_scores, axis=1)
            selected_branches = (
                np.arange(num_beams) * num_options + selected_options
            )
            sim_blue = branch_blue[selected_branches]
            sim_red = branch_red[selected_branches]
            directions = local_directions[
                np.arange(num_beams),
                selected_options,
            ]
            scores += branch_scores[
                np.arange(num_beams),
                selected_options,
            ]
            trajectory_min = np.minimum(
                trajectory_min,
                np.min(
                    branch_closest[:, selected_branches],
                    axis=0,
                ),
            )
            remaining_steps -= block_steps

        final_closest = np.linalg.norm(
            sim_red - sim_blue[:, None, :],
            axis=2,
        ).min(axis=1)
        final_wall_clearance = np.minimum.reduce(
            [
                limit - np.abs(sim_blue[:, 0]),
                limit - np.abs(sim_blue[:, 1]),
                CEILING_CENTER_LIMIT - sim_blue[:, 2],
                sim_blue[:, 2] - FLOOR_CENTER_LIMIT,
            ]
        )
        scores += (
            4.0 * final_closest
            + 5.0 * trajectory_min
            + 3.0 * np.minimum(final_wall_clearance, 2.0)
        )

        best_index = int(np.argmax(scores))
        best_direction = directions[best_index]
        first_direction = initial_directions[best_index]
        teacher_score = scores[best_index]
        retention_margin = self._teacher_student_retention_margin()
        retained_student = (
            student_beam_position is not None
            and scores[student_beam_position]
            >= teacher_score - retention_margin
        )
        if retained_student:
            best_index = student_beam_position
            best_direction = directions[best_index]
            first_direction = initial_directions[best_index]
        if TEACHER_DEBUG and self.teacher_debug_calls < 25:
            self.teacher_debug_calls += 1
            top_indices = np.argsort(scores)[-3:][::-1]
            print(
                "      teacher candidates: "
                + " | ".join(
                    (
                        f"{np.round(initial_directions[idx], 2).tolist()} "
                        f"score={scores[idx]:.2f} "
                        f"min={trajectory_min[idx]:.2f} "
                        f"final={final_closest[idx]:.2f} "
                        f"wall={final_wall_clearance[idx]:.2f}"
                    )
                    for idx in top_indices
                )
                + f" || first_action="
                f"{np.round(first_direction, 2).tolist()} "
                f"replanned={np.round(best_direction, 2).tolist()} "
                f"student_retained={retained_student}"
            )
        if retained_student:
            teacher_action = student_target.astype(np.float32)
        else:
            teacher_action = np.clip(
                first_direction,
                -1.0,
                1.0,
            ).astype(np.float32)
        if self._teacher_action_cache_enabled:
            self._teacher_action_cache = teacher_action.copy()
            self._teacher_action_cache_remaining = max(
                0,
                TEACHER_ACTION_REUSE_STEPS - 1,
            )
        return teacher_action

    def set_teacher_action_cache_enabled(self, enabled):
        self._teacher_action_cache_enabled = bool(enabled)
        self._teacher_action_cache = None
        self._teacher_action_cache_remaining = 0

    def _capture_teacher_label(self, stage, blue_action=None):
        self.last_teacher_obs = None
        self.last_teacher_actions = None
        self.last_teacher_mask = None
        if self.red_policy_mode != "fixed" or self.latest_obs is None:
            return

        min_dist = min(
            (
                float(np.linalg.norm(
                    self.data.xpos[rid]
                    - self.data.xpos[self.blue_id]
                ))
                for i, rid in enumerate(self.red_ids)
                if not self.agent_dead[i]
            ),
            default=np.inf,
        )
        wall_clearance = min(
            WALL_INNER_CENTER_LIMIT - abs(float(
                self.data.xpos[self.blue_id][0]
            )),
            WALL_INNER_CENTER_LIMIT - abs(float(
                self.data.xpos[self.blue_id][1]
            )),
        )
        relevant = self.teacher_label_all_states or (
            self.is_pressure_episode
            or self.is_corner_episode
            or min_dist <= TEACHER_TRAIN_MAX_DIST
            or wall_clearance <= TEACHER_TRAIN_MAX_WALL_CLEARANCE
        )
        if not relevant:
            return

        self.last_teacher_obs = np.asarray(
            self.latest_obs,
            dtype=np.float32,
        ).copy()
        self.last_teacher_actions = (
            self._compute_escape_teacher_action(
                stage,
                student_action=(
                    None if self.teacher_strict_labels else blue_action
                ),
            )[None, :]
        )
        self.last_teacher_mask = np.ones(1, dtype=np.float32)

    def _compute_threat_centroid(self, blue_pos):
        eps = THREAT_WEIGHT_EPS
        weighted_sum = np.zeros(3)
        weight_total = 0.0
        for i, rid in enumerate(self.red_ids):
            if self.agent_dead[i]:
                continue
            r_pos = self.data.xpos[rid]
            d = np.linalg.norm(r_pos - blue_pos)
            w = 1.0 / ((d + eps) ** THREAT_WEIGHT_POWER)
            weighted_sum += w * r_pos
            weight_total += w
        if weight_total < 1e-8:
            return blue_pos.copy()
        return weighted_sum / weight_total

    def _compute_red_open_fraction(self, blue_pos):
        n_dirs = 36
        angles = np.linspace(0, 2 * np.pi, n_dirs, endpoint=False)
        dirs = np.stack([np.cos(angles), np.sin(angles), np.zeros(n_dirs)], axis=1)
        visible_reds = []
        for i, rid in enumerate(self.red_ids):
            if self.agent_dead[i]:
                continue
            r_pos = self.data.xpos[rid]
            d = np.linalg.norm(r_pos - blue_pos)
            if d > 6.0:
                continue
            if self._is_line_blocked(blue_pos, r_pos, exclude_body=self.red_ids[i]):
                continue
            visible_reds.append((r_pos, d))
        if not visible_reds:
            return 1.0
        covered = np.zeros(n_dirs, dtype=bool)
        for r_pos, d in visible_reds:
            vec = r_pos - blue_pos
            if d < 1e-6:
                continue
            red_dir = vec / d
            dots = dirs @ red_dir
            angles_to_red = np.arccos(np.clip(dots, -1.0, 1.0))
            covered |= (angles_to_red < np.deg2rad(25.0))
        return int(np.sum(~covered)) / n_dirs

    def _compute_safety_metrics(self, blue_pos):
        wall_dists_sorted = sorted([
            WALL_INNER_CENTER_LIMIT - blue_pos[0],
            WALL_INNER_CENTER_LIMIT + blue_pos[0],
            WALL_INNER_CENTER_LIMIT - blue_pos[1],
            WALL_INNER_CENTER_LIMIT + blue_pos[1],
        ])
        wall_min = max(0.01, wall_dists_sorted[0])
        wall_second = max(0.01, wall_dists_sorted[1])
        eff_wall = np.sqrt(wall_min * wall_second)
        corner_pressure = max(0.0, 1.0 - wall_min / SAFETY_CORNER_MIN_RANGE) * max(0.0, 1.0 - wall_second / SAFETY_CORNER_MIN_RANGE)
        eff_wall -= SAFETY_CORNER_PENALTY * corner_pressure
        return float(eff_wall), float(wall_min), float(wall_second)

    def _compute_safety_balance(self, blue_pos, threat_dist):
        eff_wall, _, _ = self._compute_safety_metrics(blue_pos)
        margin = eff_wall - SAFETY_THREAT_HALF * threat_dist
        return float(np.tanh(margin)) * BLUE_SAFETY_BALANCE_COEF

    def _compute_safety_ratio(self, blue_pos, min_dist):
        dists = sorted([
            WALL_INNER_CENTER_LIMIT - float(blue_pos[0]),
            WALL_INNER_CENTER_LIMIT + float(blue_pos[0]),
            WALL_INNER_CENTER_LIMIT - float(blue_pos[1]),
            WALL_INNER_CENTER_LIMIT + float(blue_pos[1]),
        ])
        wall_second = max(dists[1], 1e-3)
        if not np.isfinite(min_dist):
            return 0.0, float(wall_second)
        return float(min_dist / wall_second), float(wall_second)

    def _compute_encirclement_ray_pressure(self, blue_pos):
        n_rays = ENCIRCLE_RAYS
        angles = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)

        red_pos_2d = []
        for i, rid in enumerate(self.red_ids):
            if self.agent_dead[i]:
                continue
            p = self.data.xpos[rid]
            red_pos_2d.append((float(p[0]), float(p[1])))

        bx = float(blue_pos[0])
        by = float(blue_pos[1])
        wall_limit = WALL_INNER_CENTER_LIMIT
        wall_dx_pos = wall_limit - bx
        wall_dx_neg = bx + wall_limit
        wall_dy_pos = wall_limit - by
        wall_dy_neg = by + wall_limit

        ray_range = ENCIRCLE_RAY_RANGE
        red_r = AGENT_RADIUS
        red_r_sq = red_r * red_r

        blocked_count = 0

        for k in range(n_rays):
            dx = float(dirs[k, 0])
            dy = float(dirs[k, 1])

            wall_d = float('inf')
            if dx > 1e-6:
                wall_d = min(wall_d, wall_dx_pos / dx)
            elif dx < -1e-6:
                wall_d = min(wall_d, wall_dx_neg / (-dx))
            if dy > 1e-6:
                wall_d = min(wall_d, wall_dy_pos / dy)
            elif dy < -1e-6:
                wall_d = min(wall_d, wall_dy_neg / (-dy))

            red_d = float('inf')
            for (rx, ry) in red_pos_2d:
                ox = rx - bx
                oy = ry - by
                proj = ox * dx + oy * dy
                if proj <= 0.0:
                    continue
                perp_sq = ox * ox + oy * oy - proj * proj
                if perp_sq <= red_r_sq:
                    hit = proj - np.sqrt(max(0.0, red_r_sq - perp_sq))
                    if hit < red_d:
                        red_d = hit

            if min(wall_d, red_d) < ray_range:
                blocked_count += 1

        return float(blocked_count) / float(n_rays)

    def _classify_blue_env_contacts(self):
        count = 0
        vel = self._linear_velocity(self.blue_id)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if self.blue_geom_id not in (c.geom1, c.geom2):
                continue
            o = c.geom2 if c.geom1 == self.blue_geom_id else c.geom1
            if o == self.floor_geom_id:
                continue
            if o in self.red_geom_ids:
                continue
            normal = np.asarray(c.frame[:3], dtype=np.float64)
            nn = np.linalg.norm(normal)
            if nn > 1e-8:
                normal = normal / nn
                v_n = abs(float(np.dot(vel, normal)))
                if v_n > 0.3:
                    count += 1
        return count

    def _classify_red_env_contacts(self, idx):
        a_geom = self.red_geom_ids[idx]
        res = {"env": 0.0, "red": 0.0, "max_normal_speed": 0.0}
        vel = self._linear_velocity(self.red_ids[idx])
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if a_geom not in (c.geom1, c.geom2):
                continue
            o_geom = c.geom2 if c.geom1 == a_geom else c.geom1
            if o_geom == self.floor_geom_id or o_geom == self.blue_geom_id:
                continue
            if o_geom in self.red_geom_ids:
                res["red"] = 1.0
            else:
                res["env"] = 1.0
            normal = np.asarray(c.frame[:3], dtype=np.float64)
            nn = np.linalg.norm(normal)
            if nn > 1e-8:
                res["max_normal_speed"] = max(res["max_normal_speed"], abs(float(np.dot(vel, normal / nn))))
        return res

    def _check_blue_red_contact(self):
        contact_reds = []
        for i, r_geom in enumerate(self.red_geom_ids):
            if self.agent_dead[i]:
                continue
            for k in range(self.data.ncon):
                c = self.data.contact[k]
                if self.blue_geom_id not in (c.geom1, c.geom2):
                    continue
                other = c.geom2 if c.geom1 == self.blue_geom_id else c.geom1
                if other == r_geom:
                    contact_reds.append(i)
                    break
        return contact_reds

    def _point_in_obstacle(self, point):
        for o in self.active_obstacles:
            expanded = o["size"] + AGENT_RADIUS * 0.9
            lower, upper = o["pos"] - expanded, o["pos"] + expanded
            if all(lower[i] <= point[i] <= upper[i] for i in range(3)):
                faces = np.concatenate([point - lower, upper - point])
                idx = int(np.argmin(faces))
                n = np.zeros(3)
                n[idx if idx < 3 else idx - 3] = -1.0 if idx < 3 else 1.0
                return True, n, float(faces[idx]) + 0.03
        return False, np.zeros(3), 0.0

    def _apply_position_separation(self, blue_pos, contact_reds):
        blue_pos = np.asarray(blue_pos, dtype=np.float64).copy()

        limit = WALL_INNER_CENTER_LIMIT - SEPARATION_MARGIN
        z_min = FLOOR_CENTER_LIMIT + SEPARATION_MARGIN
        z_max = CEILING_CENTER_LIMIT - SEPARATION_MARGIN

        self.last_contact_reds = list(contact_reds)
        self.last_separation_distances = []
        self.last_separation_shift = 0.0

        for rid_idx in contact_reds:
            if self.agent_dead[rid_idx]:
                continue

            rid = self.red_ids[rid_idx]
            red_pos = self.data.xpos[rid].copy()

            delta = red_pos - blue_pos
            dist = float(np.linalg.norm(delta))

            if dist > 1e-8:
                direction = delta / dist
            else:
                relative_velocity = (
                    self._linear_velocity(rid)
                    - self._linear_velocity(self.blue_id)
                )
                velocity_norm = float(np.linalg.norm(relative_velocity))
                if velocity_norm > 1e-8:
                    direction = relative_velocity / velocity_norm
                else:
                    direction = np.array([1.0, 0.0, 0.0])

            required_shift = max(0.0, SEPARATION_TARGET_DIST - dist)
            if required_shift <= 1e-8:
                self.last_separation_distances.append(dist)
                continue

            self.last_separation_shift = max(
                self.last_separation_shift,
                required_shift,
            )

            new_red_pos = red_pos + direction * required_shift

            new_red_pos[0] = np.clip(new_red_pos[0], -limit, limit)
            new_red_pos[1] = np.clip(new_red_pos[1], -limit, limit)
            new_red_pos[2] = np.clip(new_red_pos[2], z_min, z_max)

            for _ in range(SEPARATION_MAX_ITER):
                in_obstacle, push_dir, push_dist = self._point_in_obstacle(new_red_pos)
                if not in_obstacle:
                    break
                push_dist = max(float(push_dist), SEPARATION_MARGIN)
                new_red_pos = new_red_pos + push_dir * push_dist
                new_red_pos[0] = np.clip(new_red_pos[0], -limit, limit)
                new_red_pos[1] = np.clip(new_red_pos[1], -limit, limit)
                new_red_pos[2] = np.clip(new_red_pos[2], z_min, z_max)

            adr = self.model.jnt_qposadr[self.model.body_jntadr[rid]]
            self.data.qpos[adr:adr + 3] = new_red_pos

            self.last_separation_distances.append(
                float(np.linalg.norm(new_red_pos - blue_pos))
            )

        mujoco.mj_forward(self.model, self.data)

    def _apply_red_mutual_repulsion(self):
        alive_idxs = [i for i in range(NUM_AGENTS) if not self.agent_dead[i]]
        if len(alive_idxs) < 2:
            return

        min_sep = 2.0 * AGENT_RADIUS * RED_MUTUAL_MIN_SEP_RATIO
        limit = WALL_INNER_CENTER_LIMIT - SEPARATION_MARGIN
        z_min = FLOOR_CENTER_LIMIT + SEPARATION_MARGIN
        z_max = CEILING_CENTER_LIMIT - SEPARATION_MARGIN

        moved = False
        for a in range(len(alive_idxs)):
            for b in range(a + 1, len(alive_idxs)):
                i = alive_idxs[a]
                j = alive_idxs[b]
                ri = self.red_ids[i]
                rj = self.red_ids[j]

                pi = self.data.xpos[ri].copy()
                pj = self.data.xpos[rj].copy()
                delta = pi - pj
                d = float(np.linalg.norm(delta))

                if d >= min_sep:
                    continue

                if d < 1e-8:
                    delta = np.array([1.0, 0.0, 0.0])
                    d = 1e-8
                n = delta / d
                shift = (min_sep - d) * 0.5

                for rid, sign in ((ri, +1.0), (rj, -1.0)):
                    adr = self.model.jnt_qposadr[self.model.body_jntadr[rid]]
                    new_pos = self.data.qpos[adr:adr + 3].copy()
                    new_pos = new_pos + n * shift * sign
                    new_pos[0] = np.clip(new_pos[0], -limit, limit)
                    new_pos[1] = np.clip(new_pos[1], -limit, limit)
                    new_pos[2] = np.clip(new_pos[2], z_min, z_max)
                    self.data.qpos[adr:adr + 3] = new_pos
                    self._set_linear_velocity(rid, np.zeros(3))
                    moved = True

        if moved:
            mujoco.mj_forward(self.model, self.data)

    def _compute_blue_only_escape_delta(
        self,
        blue_pos_before,
        blue_pos_after,
        red_positions_before,
    ):
        alive_indices = [
            i for i in range(NUM_AGENTS)
            if not self.agent_dead[i]
        ]

        if not alive_indices:
            return 0.0

        dist_pairs = []

        for i in alive_indices:
            red_pos = np.asarray(red_positions_before[i], dtype=np.float64)

            dist_before = float(np.linalg.norm(red_pos - blue_pos_before))
            dist_after = float(np.linalg.norm(red_pos - blue_pos_after))

            dist_pairs.append((
                dist_before,
                dist_after - dist_before,
            ))

        dist_pairs.sort(key=lambda item: item[0])
        return float(dist_pairs[0][1])

    def _compute_blue_reward(
        self,
        blue_only_escape_delta=None,
        contact_occurred=False,
    ):
        blue_pos = self.data.xpos[self.blue_id]
        blue_vel = self._linear_velocity(self.blue_id)
        blue_speed = np.linalg.norm(blue_vel)
        blue_ratio = self.curriculum.get_stage_config()[0]
        blue_speed_limit = BLUE_SPEED_LIMIT * blue_ratio

        min_dist = np.inf
        closest_red_pos = None
        closest_red_vel = None
        red_dists = np.full(NUM_AGENTS, np.inf)
        current_blocked = np.zeros(NUM_AGENTS, dtype=bool)
        for i, rid in enumerate(self.red_ids):
            if self.agent_dead[i]:
                continue
            r_pos = self.data.xpos[rid]
            r_vel = self._linear_velocity(rid)
            d = np.linalg.norm(r_pos - blue_pos)
            red_dists[i] = d
            if d < min_dist:
                min_dist = d
                closest_red_pos = r_pos
                closest_red_vel = r_vel
            if self._is_line_blocked(blue_pos, r_pos, exclude_body=self.red_ids[i]):
                current_blocked[i] = True

        if not np.isfinite(min_dist):
            min_dist = 100.0
            closest_red_pos = blue_pos
            closest_red_vel = np.zeros(3)

        threat_centroid = self._compute_threat_centroid(blue_pos)
        threat_dist = float(np.linalg.norm(blue_pos - threat_centroid))

        reward = 0.0

        step_ratio = self.step_count / MAX_STEPS
        r1 = BLUE_SURVIVAL_BASE + BLUE_SURVIVAL_SLOPE * (step_ratio ** 1.5)
        reward += r1
        self.reward_accum['survival'] += r1

        contact_margin_reward = blue_contact_margin_reward(min_dist)
        reward += contact_margin_reward
        self.reward_accum['contact_margin'] += contact_margin_reward

        use_emergency = (
            min_dist < EMERGENCY_THRESHOLD
            and np.isfinite(self.prev_min_dist)
        )

        if use_emergency:
            if (
                blue_only_escape_delta is not None
                and not contact_occurred
                and blue_only_escape_delta > 0.0
            ):
                bonus = min(
                    ESCAPE_SURVIVAL_COEF * blue_only_escape_delta,
                    ESCAPE_SURVIVAL_MAX,
                )
                reward += float(bonus)
                self.reward_accum["emergency"] += float(bonus)
        else:
            if self.is_post_hit_episode and blue_only_escape_delta is not None:
                normalized = float(
                    np.clip(
                        blue_only_escape_delta
                        / max(BLUE_SPEED_LIMIT * DT, 1e-6),
                        -1.0,
                        1.0,
                    )
                )
                dyn = POST_HIT_NEAREST_RADIAL_COEF * normalized
                reward += dyn
                self.reward_accum['radial'] += dyn
            elif threat_dist > 1e-6 and blue_speed > 1e-4:
                centroid_dir = (blue_pos - threat_centroid) / threat_dist

                blue_radial = float(np.dot(blue_vel, centroid_dir))
                red_radial = float(np.dot(closest_red_vel, centroid_dir))
                rel_radial = blue_radial - red_radial

                normalized = np.clip(
                    rel_radial / max(blue_speed_limit, 1e-6),
                    -1.0,
                    1.0,
                )

                eff_wall, _, _ = self._compute_safety_metrics(blue_pos)
                safety_margin = eff_wall - SAFETY_THREAT_HALF * threat_dist
                safety_gate = 1.0 / (1.0 + np.exp(-safety_margin))

                dyn = BLUE_ESCAPE_COEF * normalized
                if normalized > 0.0:
                    dyn *= safety_gate

                dyn = np.clip(dyn, -ESCAPE_MAX_PENALTY, ESCAPE_MAX_REWARD)
                reward += float(dyn)
                self.reward_accum['radial'] += float(dyn)

        if (
            not contact_occurred
            and closest_red_pos is not None
            and min_dist < BLUE_LATERAL_RADIUS
        ):
            lateral_speed = blue_lateral_speed(
                blue_vel,
                blue_pos,
                closest_red_pos,
            )
            lateral_ratio = float(
                np.clip(
                    lateral_speed / max(blue_speed_limit, 1e-6),
                    0.0,
                    1.0,
                )
            )
            proximity = float(
                np.clip(
                    1.0 - min_dist / BLUE_LATERAL_RADIUS,
                    0.0,
                    1.0,
                )
            )
            lateral_reward = min(
                BLUE_LATERAL_COEF
                * lateral_ratio
                * (0.5 + 0.5 * proximity),
                BLUE_LATERAL_MAX,
            )
            reward += lateral_reward
            self.reward_accum['lateral'] += lateral_reward

        if contact_occurred:
            self.near_miss_armed = False
        elif min_dist <= BLUE_NEAR_MISS_ENTER_DIST:
            self.near_miss_armed = True
        elif self.near_miss_armed:
            near_miss_reward = blue_near_miss_bonus(
                self.prev_min_dist,
                min_dist,
                contact_occurred,
            )
            reward += near_miss_reward
            self.reward_accum['near_miss'] += near_miss_reward
            self.near_miss_armed = False

        post_hit_evasion = blue_post_hit_evasion_reward(
            min_dist,
            self.blue_invuln_counter,
            radial_escape_delta=blue_only_escape_delta,
        )
        reward += post_hit_evasion
        self.reward_accum['post_hit_evasion'] += post_hit_evasion

        r4 = self._compute_safety_balance(blue_pos, threat_dist)
        reward += r4
        self.reward_accum['safety_balance'] += r4

        safety_ratio, _wall_dist = self._compute_safety_ratio(blue_pos, min_dist)
        if safety_ratio > SAFETY_RATIO_THRESHOLD:
            excess = safety_ratio - SAFETY_RATIO_THRESHOLD
            r_sr = -min(SAFETY_RATIO_COEF * excess, SAFETY_RATIO_HARD_CAP)
            reward += r_sr
            self.reward_accum['safety_ratio'] += r_sr

        eff_wall, _, _ = self._compute_safety_metrics(blue_pos)
        if eff_wall < WALL_DANGER_DIST:
            base_wp = -WALL_DANGER_COEF * (WALL_DANGER_DIST - eff_wall)
            threat_factor = 1.0 + WALL_DANGER_THREAT_BOOST * max(
                0.0, 1.0 - threat_dist / max(WALL_DANGER_THREAT_MIN, 1e-6)
            )
            wp = base_wp * threat_factor
            if self.is_post_hit_episode:
                wp *= POST_HIT_WALL_PENALTY_SCALE
            reward += wp
            self.reward_accum['wall_danger'] += wp

        red_open = self._compute_red_open_fraction(blue_pos)
        r6 = BLUE_OPEN_FRACTION_COEF * red_open
        reward += r6
        self.reward_accum['open'] += r6

        encircle_pressure = self._compute_encirclement_ray_pressure(blue_pos)
        if encircle_pressure > ENCIRCLE_RAY_THRESHOLD:
            excess = encircle_pressure - ENCIRCLE_RAY_THRESHOLD
            r7 = -ENCIRCLE_RAY_PENALTY * excess
            reward += r7
            self.reward_accum['encircle_ray'] += r7

        vertical_safe_reward = blue_vertical_safe_evasion_reward(
            blue_pos,
            blue_vel,
            closest_red_pos,
            min_dist,
            encircle_pressure,
            BLUE_VERTICAL_SAFE_EVASION_WEIGHT,
            activation_dist=(
                BLUE_VERTICAL_SAFE_EVASION_ACTIVATION_DIST
            ),
            pressure_threshold=(
                BLUE_VERTICAL_SAFE_EVASION_PRESSURE_THRESHOLD
            ),
            boundary_danger_dist=(
                BLUE_VERTICAL_BOUNDARY_DANGER_DIST
            ),
            red_bias_dist=BLUE_VERTICAL_RED_BIAS_DIST,
        )
        reward += vertical_safe_reward
        self.reward_accum['vertical_safe_evasion'] += (
            vertical_safe_reward
        )

        vertical_boundary_penalty = blue_vertical_boundary_penalty(
            blue_pos,
            BLUE_VERTICAL_BOUNDARY_PENALTY_WEIGHT,
            danger_dist=BLUE_VERTICAL_BOUNDARY_DANGER_DIST,
        )
        reward += vertical_boundary_penalty
        self.reward_accum['vertical_boundary'] += (
            vertical_boundary_penalty
        )

        active_gap_rewards = (
            BLUE_VERTICAL_EVASION_WEIGHT > 0.0
            or BLUE_EMERGENCY_BREAKOUT_WEIGHT > 0.0
            or BLUE_EMERGENCY_BREAKOUT_EVENT_BONUS > 0.0
        )
        if (
            active_gap_rewards
            and encircle_pressure
            > min(
                BLUE_VERTICAL_EVASION_PRESSURE_THRESHOLD,
                BLUE_EMERGENCY_BREAKOUT_PRESSURE_THRESHOLD,
            )
        ):
            lidar_values = self._get_lidar_data(
                blue_pos,
                exclude_body=self.blue_id,
            )
            vertical_clearance = blue_vertical_lidar_clearance(
                lidar_values,
                self.lidar_directions,
                blue_vel[2],
            )
            vertical_reward = blue_vertical_evasion_reward(
                blue_vel,
                min_dist,
                encircle_pressure,
                vertical_clearance,
                BLUE_VERTICAL_EVASION_WEIGHT,
                activation_dist=(
                    BLUE_VERTICAL_EVASION_ACTIVATION_DIST
                ),
                pressure_threshold=(
                    BLUE_VERTICAL_EVASION_PRESSURE_THRESHOLD
                ),
                clearance_scale=(
                    BLUE_VERTICAL_EVASION_CLEARANCE_SCALE
                ),
            )
            reward += vertical_reward
            self.reward_accum['vertical_evasion'] += vertical_reward

            horizontal_scan = self._get_open_direction_scan(blue_pos)
            _, open_clearance = blue_open_lidar_direction(
                horizontal_scan,
                self.open_direction_scan_directions,
                horizontal_ray_count=BLUE_OPEN_DIRECTION_SCAN_RAYS,
            )
            breakout_reward = blue_emergency_breakout_reward(
                self.prev_min_dist,
                min_dist,
                encircle_pressure,
                open_clearance,
                BLUE_EMERGENCY_BREAKOUT_WEIGHT,
                activation_dist=(
                    BLUE_EMERGENCY_BREAKOUT_ACTIVATION_DIST
                ),
                pressure_threshold=(
                    BLUE_EMERGENCY_BREAKOUT_PRESSURE_THRESHOLD
                ),
                clearance_scale=(
                    BLUE_EMERGENCY_BREAKOUT_CLEARANCE_SCALE
                ),
            )
            reward += breakout_reward
            self.reward_accum['emergency_breakout'] += breakout_reward

            if contact_occurred:
                self.emergency_breakout_armed = False
            elif (
                min_dist
                <= BLUE_EMERGENCY_BREAKOUT_ACTIVATION_DIST
            ):
                self.emergency_breakout_armed = True
            breakout_bonus = blue_emergency_breakout_bonus(
                min_dist,
                encircle_pressure,
                self.emergency_breakout_armed,
                BLUE_EMERGENCY_BREAKOUT_EVENT_BONUS,
                activation_dist=(
                    BLUE_EMERGENCY_BREAKOUT_ACTIVATION_DIST
                ),
                safe_dist=BLUE_EMERGENCY_BREAKOUT_EVENT_DIST,
                pressure_threshold=(
                    BLUE_EMERGENCY_BREAKOUT_PRESSURE_THRESHOLD
                ),
            )
            if breakout_bonus > 0.0:
                reward += breakout_bonus
                self.reward_accum['breakout_event'] += breakout_bonus
                self.emergency_breakout_armed = False

        use_open_direction = (
            BLUE_OPEN_DIRECTION_WEIGHT > 0.0
            or BLUE_OPEN_DIRECTION_PENALTY_WEIGHT > 0.0
            or BLUE_OPEN_DIRECTION_PROGRESS_WEIGHT > 0.0
        )
        if (
            use_open_direction
            and encircle_pressure
            > BLUE_OPEN_DIRECTION_PRESSURE_THRESHOLD
        ):
            scan_values = self._get_open_direction_scan(blue_pos)
            open_direction, open_clearance = blue_open_lidar_direction(
                scan_values,
                self.open_direction_scan_directions,
                horizontal_ray_count=BLUE_OPEN_DIRECTION_SCAN_RAYS,
            )
            open_direction_reward = blue_open_direction_reward(
                blue_vel,
                open_direction,
                encircle_pressure,
                open_clearance,
                BLUE_OPEN_DIRECTION_WEIGHT,
                min_clearance=BLUE_OPEN_DIRECTION_MIN_CLEARANCE,
                pressure_threshold=(
                    BLUE_OPEN_DIRECTION_PRESSURE_THRESHOLD
                ),
                penalty_weight=BLUE_OPEN_DIRECTION_PENALTY_WEIGHT,
            )
            reward += open_direction_reward
            self.reward_accum['open_direction'] += (
                open_direction_reward
            )
            progress_reward = blue_open_clearance_progress_reward(
                open_clearance,
                self.prev_open_clearance,
                encircle_pressure,
                BLUE_OPEN_DIRECTION_PROGRESS_WEIGHT,
                pressure_threshold=(
                    BLUE_OPEN_DIRECTION_PRESSURE_THRESHOLD
                ),
                progress_scale=BLUE_OPEN_DIRECTION_PROGRESS_SCALE,
            )
            reward += progress_reward
            self.reward_accum['open_direction_progress'] += (
                progress_reward
            )
            self.prev_open_clearance = open_clearance
        elif use_open_direction:
            self.prev_open_clearance = np.nan

        center_reward = blue_center_reward(
            blue_pos,
            BLUE_CENTER_REWARD_WEIGHT,
            BLUE_CENTER_REWARD_RADIUS,
            encircle_pressure=encircle_pressure,
            pressure_threshold=BLUE_CENTER_PRESSURE_THRESHOLD,
        )
        reward += center_reward
        self.reward_accum['center'] += center_reward

        if (
            self.curriculum.get_blocked_reward_enabled()
            and min_dist < BLUE_BLOCKED_MAX_DIST
        ):
            emergency_factor = np.exp(-min_dist / BLUE_BLOCKED_EMERGENCY_SCALE)

            n_blocked_valid = sum(
                1
                for i in range(NUM_AGENTS)
                if (
                    current_blocked[i]
                    and red_dists[i] < BLUE_BLOCKED_MAX_DIST
                )
            )

            if n_blocked_valid > 0:
                blocked_reward = min(
                    BLUE_BLOCKED_COEF * n_blocked_valid * emergency_factor,
                    BLUE_BLOCKED_MAX,
                )
                reward += float(blocked_reward)
                self.reward_accum["blocked"] += float(blocked_reward)

            newly_blocked = current_blocked & ~self.prev_blocked
            n_newly_blocked = int(np.sum(newly_blocked))

            if n_newly_blocked > 0:
                event_bonus = min(
                    BLUE_BLOCKED_EVENT_BONUS * n_newly_blocked,
                    BLUE_BLOCKED_MAX,
                )
                reward += float(event_bonus)
                self.reward_accum["blocked"] += float(event_bonus)

        env_contacts = self._classify_blue_env_contacts()
        if env_contacts > 0:
            r9 = -BLUE_COLLISION_PENALTY * env_contacts
            reward += r9
            self.reward_accum['collision'] += r9

        if blue_speed < 0.3 and min_dist < 2.0:
            reward -= BLUE_STALL_PENALTY
            self.reward_accum['stall'] -= BLUE_STALL_PENALTY

        self.prev_blocked = current_blocked
        return reward, min_dist, current_blocked

    def reset(self):
        self.step_count = 0
        self.teacher_debug_calls = 0
        self._teacher_action_cache = None
        self._teacher_action_cache_remaining = 0
        self.agent_dead[:] = False
        self.red_hp[:] = AGENT_MAX_HP
        self.red_damage_cooldown[:] = 0
        self.red_contact_slowdown[:] = 0
        self.prev_blocked[:] = False
        self.prev_min_dist = np.inf
        self.near_miss_armed = False
        self.emergency_breakout_armed = False
        self.is_corner_episode = False
        self.is_pressure_episode = False
        self.is_post_hit_episode = False
        self.post_hit_difficulty = "none"
        self.post_hit_cooldown_bonus_armed = False

        self.blue_hp = BLUE_MAX_HP
        self.blue_invuln_counter = 0
        self.blue_hit_count = 0
        self.blue_memory_pos[:] = 0.0
        self.blue_memory_vel[:] = 0.0
        self.blue_memory_seen_step[:] = -10**9
        self.pending_recover_check = None

        self.last_blue_only_escape_delta = 0.0
        self.last_contact_reds = []
        self.last_separation_distances = []
        self.last_separation_shift = 0.0
        self.prev_open_clearance = np.nan
        self.red_policy_mode = self._select_red_policy_mode()

        for k in self.reward_accum:
            self.reward_accum[k] = 0.0

        mujoco.mj_resetData(self.model, self.data)
        blue_ratio, num_reds, _, num_obs_base, _ = self.curriculum.get_stage_config()

        def set_agent_pos(body_id, pos):
            adr = self.model.jnt_qposadr[self.model.body_jntadr[body_id]]
            self.data.qpos[adr:adr + 3] = pos

        if self.scenario_mode == "normal":
            use_pressure = False
            use_post_hit = False
            use_corner = False
        elif self.scenario_mode == "pressure":
            use_pressure = num_reds >= 3
            use_post_hit = False
            use_corner = False
        elif self.scenario_mode == "post_hit":
            use_pressure = False
            use_post_hit = num_reds >= 3
            use_corner = False
        elif self.scenario_mode == "corner":
            use_pressure = False
            use_post_hit = False
            use_corner = num_reds >= 3
        else:
            scenario_roll = float(self.rng.random())
            use_pressure = bool(
                scenario_roll < PRESSURE_TRAIN_PROB and num_reds >= 3
            )
            use_post_hit = bool(
                not use_pressure
                and scenario_roll
                < PRESSURE_TRAIN_PROB + POST_HIT_TRAIN_PROB
                and num_reds >= 3
            )
            use_corner = bool(
                not use_pressure
                and not use_post_hit
                and scenario_roll
                < PRESSURE_TRAIN_PROB
                + POST_HIT_TRAIN_PROB
                + CORNER_TRAIN_PROB
                and num_reds >= 3
            )
        self.is_corner_episode = use_corner
        self.is_pressure_episode = use_pressure
        self.is_post_hit_episode = use_post_hit
        if use_pressure or use_post_hit:
            default_obstacle_reduction = (
                PRESSURE_TRAIN_OBS_REDUCTION
                if use_pressure
                else POST_HIT_TRAIN_OBS_REDUCTION
            )
            special_obstacle_reduction = (
                default_obstacle_reduction
                if self.special_obstacle_reduction is None
                else self.special_obstacle_reduction
            )
            num_obs = max(
                2,
                num_obs_base - special_obstacle_reduction,
            )
            if use_pressure:
                (
                    blue_start,
                    scenario_red_starts,
                    self.blue_hp,
                    self.blue_hit_count,
                    self.blue_invuln_counter,
                ) = self._reset_pressure_scenario(num_reds)
            else:
                difficulty = "hard"
                (
                    blue_start,
                    scenario_red_starts,
                    self.blue_hp,
                    self.blue_hit_count,
                    self.blue_invuln_counter,
                    difficulty,
                ) = self._reset_post_hit_scenario(
                    num_reds,
                    training_curriculum=(
                        self.scenario_mode == "mixed"
                    ),
                )
                self.post_hit_difficulty = difficulty
                self.step_count = int(
                    self.rng.integers(*POST_HIT_TRAIN_STEP_RANGE)
                )
                self.post_hit_cooldown_bonus_armed = (
                    self.blue_invuln_counter > 0
                )
            if self.red_spawn_distribution == "uniform":
                scenario_red_starts = self._sample_uniform_red_starts(
                    num_reds,
                    blue_start,
                )
            set_agent_pos(self.blue_id, blue_start)

            red_starts = []
            for i, rid in enumerate(self.red_ids):
                if i < num_reds and i < len(scenario_red_starts):
                    pos = scenario_red_starts[i]
                    red_starts.append(pos)
                    set_agent_pos(rid, pos)
                else:
                    self.agent_dead[i] = True
                    self.red_hp[i] = 0.0
                    adr = self.model.jnt_qposadr[
                        self.model.body_jntadr[rid]
                    ]
                    self.data.qpos[adr:adr + 3] = [0.0, 0.0, -50.0]
        elif use_corner:
            num_obs = max(
                2,
                num_obs_base - (
                    CORNER_TRAIN_OBS_REDUCTION
                    if self.special_obstacle_reduction is None
                    else self.special_obstacle_reduction
                ),
            )
            blue_start, corner_red_starts = self._reset_corner_scenario(num_reds)
            if self.red_spawn_distribution == "uniform":
                corner_red_starts = self._sample_uniform_red_starts(
                    num_reds,
                    blue_start,
                )
            set_agent_pos(self.blue_id, blue_start)

            red_starts = []
            for i, rid in enumerate(self.red_ids):
                if i < num_reds and i < len(corner_red_starts):
                    pos = corner_red_starts[i]
                    red_starts.append(pos)
                    set_agent_pos(rid, pos)
                else:
                    self.agent_dead[i] = True
                    self.red_hp[i] = 0.0
                    adr = self.model.jnt_qposadr[self.model.body_jntadr[rid]]
                    self.data.qpos[adr:adr + 3] = [0.0, 0.0, -50.0]
        else:
            num_obs = num_obs_base
            blue_start = self.rng.uniform([-7, -7, 0.5], [7, 7, 3])
            set_agent_pos(self.blue_id, blue_start)

            red_starts = []
            for i, rid in enumerate(self.red_ids):
                if i >= num_reds:
                    self.agent_dead[i] = True
                    self.red_hp[i] = 0.0
                    adr = self.model.jnt_qposadr[self.model.body_jntadr[rid]]
                    self.data.qpos[adr:adr + 3] = [0.0, 0.0, -50.0]
                    continue
            red_starts = self._sample_uniform_red_starts(
                num_reds,
                blue_start,
            )
            for i, pos in enumerate(red_starts):
                set_agent_pos(self.red_ids[i], pos)

        self._generate_obstacles(num_obs, blue_start, red_starts)
        # 【修复】确保初始红球不重叠
        mujoco.mj_forward(self.model, self.data)
        self._apply_red_mutual_repulsion()
        mujoco.mj_forward(self.model, self.data)
        if self.blue_hit_count > 0:
            blue_pos = self.data.xpos[self.blue_id]
            start_min_dist = min(
                (
                    float(np.linalg.norm(
                        self.data.xpos[rid] - blue_pos
                    ))
                    for i, rid in enumerate(self.red_ids)
                    if not self.agent_dead[i]
                ),
                default=np.inf,
            )
            if start_min_dist <= 2.0:
                self.pending_recover_check = (
                    0,
                    blue_pos.copy(),
                    start_min_dist,
                )
        obs = self._get_blue_obs()
        self.latest_obs = obs.copy()
        return obs

    def step(self, blue_action, red_actions=None):
        """Advance the scene.

        ``red_actions`` optionally overrides the internal red policy with
        normalized actions in ``[-1, 1]``. This is used by aligned pursuer
        training so it shares the exact physics and reset path with escape
        evaluation.
        """
        self._capture_teacher_label(
            self.curriculum.stage,
            blue_action=blue_action,
        )
        self.step_count += 1
        blue_ratio, num_reds, alpha, _, _ = self.curriculum.get_stage_config()
        stage = self.curriculum.stage

        self.red_damage_cooldown = np.maximum(self.red_damage_cooldown - 1, 0)
        self.red_contact_slowdown = np.maximum(self.red_contact_slowdown - 1, 0)
        if self.blue_invuln_counter > 0:
            self.blue_invuln_counter -= 1

        blue_pos_before = self.data.xpos[self.blue_id].copy()
        red_positions_before = [
            self.data.xpos[rid].copy()
            for rid in self.red_ids
        ]

        blue_speed_limit = BLUE_SPEED_LIMIT * blue_ratio
        blue_vel = np.clip(blue_action, -1.0, 1.0) * blue_speed_limit
        safe_blue_vel = self._project_velocity_against_surfaces(
            self.data.xpos[self.blue_id],
            blue_vel,
            agent_idx=None,
            red_positions=None,
            speed_limit=blue_speed_limit,
        )
        self._set_linear_velocity(self.blue_id, safe_blue_vel)

        if red_actions is None:
            red_actions = self._compute_red_actions(alpha, stage)
        else:
            red_actions = np.asarray(red_actions, dtype=np.float64)
            if red_actions.shape != (NUM_AGENTS, 3):
                raise ValueError(
                    "red_actions must have shape "
                    f"({NUM_AGENTS}, 3), got {red_actions.shape}"
                )
            red_actions = (
                np.clip(red_actions, -1.0, 1.0) * RED_SPEED_LIMIT
            )
        r_before = [self.data.xpos[rid].copy() for rid in self.red_ids]
        for i, rid in enumerate(self.red_ids):
            if self.agent_dead[i]:
                self._set_linear_velocity(rid, np.zeros(3))
                continue
            if self.data.xpos[self.blue_id][2] > self.data.xpos[rid][2] + 0.5:
                if red_actions[i][2] < 1.0:
                    red_actions[i] = red_actions[i].copy()
                    red_actions[i][2] = max(red_actions[i][2], 1.0)
            safe_vel = self._project_velocity_against_surfaces(
                self.data.xpos[rid],
                red_actions[i],
                agent_idx=i,
                red_positions=r_before,
                speed_limit=RED_SPEED_LIMIT,
            )
            if self.red_contact_slowdown[i] > 0:
                red_speed_cap = RED_SPEED_LIMIT * RED_CONTACT_SLOWDOWN_RATIO
                vn = np.linalg.norm(safe_vel)
                if vn > red_speed_cap:
                    safe_vel = safe_vel * (red_speed_cap / vn)
            self._set_linear_velocity(rid, safe_vel)

        mujoco.mj_step(self.model, self.data)
        if CLAMP_BODY_SPEEDS:
            for i, rid in enumerate(self.red_ids):
                if not self.agent_dead[i]:
                    self._clamp_body_speed(rid, RED_SPEED_LIMIT)
            self._clamp_body_speed(
                self.blue_id,
                BLUE_SPEED_LIMIT * blue_ratio,
            )

        blue_pos_after_physics = self.data.xpos[self.blue_id].copy()
        blue_only_escape_delta = self._compute_blue_only_escape_delta(
            blue_pos_before,
            blue_pos_after_physics,
            red_positions_before,
        )

        hit_this_step = False
        contact_reds = self._check_blue_red_contact()

        if contact_reds:
            blue_only_escape_delta = None

            self._apply_position_separation(
                self.data.xpos[self.blue_id].copy(),
                contact_reds,
            )

            for rid_idx in contact_reds:
                self.red_contact_slowdown[rid_idx] = RED_CONTACT_SLOWDOWN_STEPS

            if self.blue_invuln_counter <= 0:
                self.blue_hp -= BLUE_DAMAGE_PER_HIT
                self.blue_invuln_counter = BLUE_INVULN_STEPS
                self.blue_hit_count += 1
                hit_this_step = True
        else:
            self.last_contact_reds = []
            self.last_separation_distances = []
            self.last_separation_shift = 0.0

        self._apply_red_mutual_repulsion()

        self.last_blue_only_escape_delta = (
            0.0
            if blue_only_escape_delta is None
            else float(blue_only_escape_delta)
        )

        if self.blue_hp <= 0:
            terminal = -BLUE_CAPTURE_PENALTY
            if hit_this_step:
                terminal -= BLUE_HIT_PENALTY
            self.reward_accum['terminal'] += terminal
            if hit_this_step:
                self.reward_accum['hit'] -= BLUE_HIT_PENALTY

            alive_reds = [
                rid for i, rid in enumerate(self.red_ids)
                if not self.agent_dead[i]
            ]
            if alive_reds:
                real_min_dist = min(
                    np.linalg.norm(
                        self.data.xpos[rid] - self.data.xpos[self.blue_id]
                    )
                    for rid in alive_reds
                )
            else:
                real_min_dist = 100.0

            obs = self._get_blue_obs()
            info = {
                "is_success": False,
                "is_captured": True,
                "min_dist": float(real_min_dist),
                "step_count": self.step_count,
                "alive_reds": int(NUM_AGENTS - np.sum(self.agent_dead)),
                "blue_hp": float(self.blue_hp),
                "blue_hits": self.blue_hit_count,
                "blue_only_escape_delta": float(self.last_blue_only_escape_delta),
                "contact_reds": list(self.last_contact_reds),
                "separation_shift": float(self.last_separation_shift),
                "separation_distances": list(self.last_separation_distances),
                "obstacle_stats": dict(self.obstacle_stats),
                "is_corner_episode": bool(self.is_corner_episode),
                "is_pressure_episode": bool(self.is_pressure_episode),
                "is_post_hit_episode": bool(self.is_post_hit_episode),
                "post_hit_difficulty": self.post_hit_difficulty,
                "red_spawn_distribution": self.red_spawn_distribution,
                "red_policy_mode": self.red_policy_mode,
            }
            self.latest_obs = obs.copy()
            return obs, float(terminal), True, info

        for i, rid in enumerate(self.red_ids):
            if self.agent_dead[i]:
                continue
            contacts = self._classify_red_env_contacts(i)
            if contacts["env"] or contacts["red"]:
                impact = contacts["max_normal_speed"]
                if impact > HP_IMPACT_THRESHOLD and self.red_damage_cooldown[i] == 0:
                    hp_loss = HP_LOSS_BASE + HP_LOSS_IMPACT_SCALE * (impact / RED_SPEED_LIMIT)
                    self.red_hp[i] -= hp_loss
                    self.red_damage_cooldown[i] = RED_DAMAGE_COOLDOWN_STEPS
                    if self.red_hp[i] <= 0:
                        self.agent_dead[i] = True
                        self._kill_red(rid)

        reward, min_dist, current_blocked = self._compute_blue_reward(
            blue_only_escape_delta=blue_only_escape_delta,
            contact_occurred=bool(contact_reds),
        )

        if (
            self.post_hit_cooldown_bonus_armed
            and self.blue_invuln_counter <= 0
            and not contact_reds
        ):
            cooldown_bonus = blue_post_hit_cooldown_bonus(min_dist)
            reward += cooldown_bonus
            self.reward_accum['cooldown_clear'] += cooldown_bonus
            self.post_hit_cooldown_bonus_armed = False

        self.last_blue_only_escape_delta = (
            0.0
            if blue_only_escape_delta is None
            else float(blue_only_escape_delta)
        )

        self.prev_min_dist = min_dist

        if hit_this_step:
            self.post_hit_cooldown_bonus_armed = True
            self.pending_recover_check = (
                self.step_count,
                self.data.xpos[self.blue_id].copy(),
                float(min_dist),
            )
            reward -= BLUE_HIT_PENALTY
            self.reward_accum['hit'] -= BLUE_HIT_PENALTY

        if self.pending_recover_check is not None:
            step_at_hit, _, min_dist_at_hit = self.pending_recover_check
            elapsed = self.step_count - step_at_hit
            if elapsed >= BLUE_RECOVER_WINDOW_STEPS:
                recovery_reward = blue_recovery_window_bonus(
                    self.blue_hp,
                    min_dist,
                )
                reward += recovery_reward
                self.reward_accum['recover'] += recovery_reward
                self.pending_recover_check = None

        done = False
        if self.step_count >= MAX_STEPS:
            reward += BLUE_SURVIVAL_BONUS
            self.reward_accum['terminal'] += BLUE_SURVIVAL_BONUS
            done = True

        obs = self._get_blue_obs()
        self.latest_obs = obs.copy()
        info = {
            "is_success": (self.blue_hp > 0) and self.step_count >= MAX_STEPS,
            "is_captured": self.blue_hp <= 0,
            "min_dist": float(min_dist) if np.isfinite(min_dist) else 100.0,
            "step_count": self.step_count,
            "alive_reds": int(NUM_AGENTS - np.sum(self.agent_dead)),
            "blue_hp": float(self.blue_hp),
            "blue_hits": self.blue_hit_count,
            "blue_only_escape_delta": float(self.last_blue_only_escape_delta),
            "contact_reds": list(self.last_contact_reds),
            "separation_shift": float(self.last_separation_shift),
            "separation_distances": list(self.last_separation_distances),
            "obstacle_stats": dict(self.obstacle_stats),
            "is_corner_episode": bool(self.is_corner_episode),
            "is_pressure_episode": bool(self.is_pressure_episode),
            "is_post_hit_episode": bool(self.is_post_hit_episode),
            "post_hit_difficulty": self.post_hit_difficulty,
            "red_spawn_distribution": self.red_spawn_distribution,
            "red_policy_mode": self.red_policy_mode,
        }
        return obs, float(reward), done, info


# ============================================================
# 5. 并行 VecEnv
# ============================================================
class ThreadedEscapeVecEnv(VecEnv):
    def __init__(
        self,
        num_sims,
        seed_base,
        red_model=None,
        red_vec_norm=None,
        force_red_policy_mode=None,
        stratified_policies=True,
        policy_cycle_steps=100,
        collect_teacher_data=False,
        scenario_mode="mixed",
        red_spawn_distribution="scenario",
        special_obstacle_reduction=None,
        teacher_strict_labels=False,
        teacher_label_all_states=False,
    ):
        self.num_sims = num_sims
        self.red_model_lock = threading.Lock()
        self.collect_teacher_data = collect_teacher_data
        self.teacher_observation_chunks = []
        self.teacher_action_chunks = []
        self.teacher_mask_chunks = []
        self.policy_sampler = None
        forced_mode = (
            force_red_policy_mode
            if force_red_policy_mode in SUPPORTED_RED_POLICY_MODES
            else FORCE_RED_POLICY_MODE
        )
        if stratified_policies and forced_mode is None:
            self.policy_sampler = build_policy_sampler(
                RED_POLICY_MODES,
                (
                    RED_POLICY_MAPPO_PROB,
                    RED_POLICY_RULE_PROB,
                    RED_POLICY_RANDOM_PROB,
                    RED_POLICY_FIXED_PROB,
                ),
                cycle_steps=policy_cycle_steps,
                seed=seed_base,
                mappo_available=red_model is not None,
            )
        self.masters = [
            EscapeMasterEnv(
                seed=seed_base + i,
                red_model=red_model,
                red_vec_norm=red_vec_norm,
                red_model_lock=self.red_model_lock,
                force_red_policy_mode=force_red_policy_mode,
                policy_sampler=self.policy_sampler,
                scenario_mode=scenario_mode,
                red_spawn_distribution=red_spawn_distribution,
                special_obstacle_reduction=special_obstacle_reduction,
                teacher_strict_labels=teacher_strict_labels,
                teacher_label_all_states=teacher_label_all_states,
            )
            for i in range(num_sims)
        ]
        super().__init__(
            num_sims,
            spaces.Box(low=-np.inf, high=np.inf, shape=(BLUE_TOTAL_OBS_DIM,), dtype=np.float32),
            spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32),
        )
        self.executor = ThreadPoolExecutor(max_workers=num_sims)

    def reset(self):
        return np.vstack([
            f.result()
            for f in [self.executor.submit(e.reset) for e in self.masters]
        ])

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        results = [
            f.result()
            for f in [
                self.executor.submit(e.step, self.actions[i])
                for i, e in enumerate(self.masters)
            ]
        ]
        obs = np.vstack([r[0] for r in results])
        rewards = np.array([r[1] for r in results], dtype=np.float32)
        dones = np.array([r[2] for r in results], dtype=bool)
        infos = [r[3] for r in results]
        if self.collect_teacher_data:
            pending_samples = sum(
                len(chunk) for chunk in self.teacher_mask_chunks
            )
            for master in self.masters:
                if master.last_teacher_obs is None:
                    continue
                if pending_samples >= TEACHER_MAX_PENDING_SAMPLES:
                    break
                self.teacher_observation_chunks.append(
                    master.last_teacher_obs.copy()
                )
                self.teacher_action_chunks.append(
                    master.last_teacher_actions.copy()
                )
                self.teacher_mask_chunks.append(
                    master.last_teacher_mask.copy()
                )
                pending_samples += len(master.last_teacher_mask)
        for i, res in enumerate(results):
            if res[2]:
                infos[i]["terminal_observation"] = res[0].copy()
                infos[i]["reward_breakdown"] = dict(self.masters[i].reward_accum)
                obs[i] = self.masters[i].reset()
        return obs, rewards, dones, infos

    def close(self):
        self.executor.shutdown(wait=True)

    def get_attr(self, attr_name, indices=None):
        if indices is None:
            indices = range(self.num_envs)
        elif np.isscalar(indices):
            indices = [indices]
        return [getattr(self.masters[i], attr_name, None) for i in indices]

    def set_attr(self, attr_name, value, indices=None):
        for e in self.masters:
            setattr(e, attr_name, value)

    def env_method(self, method_name, *args, **kwargs):
        return [getattr(e, method_name)(*args, **kwargs) for e in self.masters]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def set_curriculum_stage(self, stage):
        for e in self.masters:
            e.set_curriculum_stage(stage)

    def drain_teacher_data(self):
        if not self.teacher_observation_chunks:
            return None, None, None
        observations = np.concatenate(
            self.teacher_observation_chunks,
            axis=0,
        )
        actions = np.concatenate(
            self.teacher_action_chunks,
            axis=0,
        )
        masks = np.concatenate(
            self.teacher_mask_chunks,
            axis=0,
        )
        self.teacher_observation_chunks.clear()
        self.teacher_action_chunks.clear()
        self.teacher_mask_chunks.clear()
        return observations, actions, masks


class TeacherGuidedPPO(PPO):
    """PPO with replay-buffer DAgger from the predictive escape teacher."""

    def __init__(
        self,
        *args,
        teacher_bc_enabled=TEACHER_BC_ENABLED,
        teacher_bc_epochs=TEACHER_BC_EPOCHS,
        teacher_bc_batch_size=TEACHER_BC_BATCH_SIZE,
        teacher_bc_lr=TEACHER_BC_LR,
        teacher_bc_weight=TEACHER_BC_WEIGHT,
        teacher_bc_interval=TEACHER_BC_INTERVAL_UPDATES,
        teacher_bc_min_samples=TEACHER_BC_MIN_SAMPLES,
        teacher_bc_buffer_max_samples=TEACHER_BC_BUFFER_MAX_SAMPLES,
        log_std_min=PPO_LOG_STD_MIN,
        log_std_max=PPO_LOG_STD_MAX,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.teacher_bc_enabled = teacher_bc_enabled
        self.teacher_bc_epochs = teacher_bc_epochs
        self.teacher_bc_batch_size = teacher_bc_batch_size
        self.teacher_bc_lr = teacher_bc_lr
        self.teacher_bc_weight = teacher_bc_weight
        self.teacher_bc_interval = max(1, int(teacher_bc_interval))
        self.teacher_bc_min_samples = max(1, int(teacher_bc_min_samples))
        self.teacher_bc_buffer_max_samples = max(
            self.teacher_bc_min_samples,
            int(teacher_bc_buffer_max_samples),
        )
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        if self.log_std_min >= self.log_std_max:
            raise ValueError("log_std_min must be smaller than log_std_max")
        obs_dim = int(np.prod(self.observation_space.shape))
        self._teacher_observations = np.empty(
            (0, obs_dim),
            dtype=np.float32,
        )
        self._teacher_actions = np.empty((0, 3), dtype=np.float32)
        self._teacher_update_calls = 0
        self._teacher_updates = 0

    def _training_vec_env(self):
        env = self.get_env()
        return env.venv if isinstance(env, VecNormalize) else env

    def _drain_teacher_data_to_buffer(self):
        base_env = self._training_vec_env()
        if not hasattr(base_env, "drain_teacher_data"):
            return
        observations, actions, masks = base_env.drain_teacher_data()
        if observations is None:
            return

        valid = masks.reshape(-1) > 0.5
        observations = observations.reshape(valid.shape[0], -1)[valid]
        actions = actions.reshape(valid.shape[0], -1)[valid]
        if observations.shape[0] == 0:
            return

        self._teacher_observations = np.concatenate(
            [self._teacher_observations, observations],
            axis=0,
        )
        self._teacher_actions = np.concatenate(
            [self._teacher_actions, actions],
            axis=0,
        )
        overflow = (
            self._teacher_observations.shape[0]
            - self.teacher_bc_buffer_max_samples
        )
        if overflow > 0:
            self._teacher_observations = (
                self._teacher_observations[overflow:]
            )
            self._teacher_actions = self._teacher_actions[overflow:]

    def _teacher_supervised_update(
        self,
        observations,
        actions,
        *,
        epochs,
        learning_rate,
        target_mse=None,
        target_action_mse=None,
        target_norm_mse=None,
        min_epochs=1,
        tag="dagger",
    ):
        if observations.shape[0] == 0:
            return None
        env = self.get_env()
        observations = np.asarray(observations, dtype=np.float32)
        sample_weights = teacher_observation_weights(observations)
        if isinstance(env, VecNormalize) and env.norm_obs:
            observations = env.normalize_obs(observations)

        obs_tensor = th.as_tensor(
            observations,
            dtype=th.float32,
            device=self.device,
        )
        action_tensor = th.as_tensor(
            actions,
            dtype=th.float32,
            device=self.device,
        )
        weight_tensor = th.as_tensor(
            sample_weights,
            dtype=th.float32,
            device=self.device,
        )

        def weighted_mse(predicted, target, weights=None):
            if weights is None:
                weights = weight_tensor
            squared_error = th.square(predicted - target)
            if squared_error.ndim > 1:
                squared_error = squared_error.mean(
                    dim=tuple(range(1, squared_error.ndim)),
                )
            return (
                (squared_error * weights).sum()
                / th.clamp(weights.sum(), min=1e-8)
            )

        teacher_direction = F.normalize(action_tensor, dim=1, eps=1e-6)
        teacher_norm = th.linalg.vector_norm(
            action_tensor,
            dim=1,
        )

        self.policy.set_training_mode(True)
        with th.no_grad():
            initial_pred, _, _ = self.policy(
                obs_tensor,
                deterministic=True,
            )
            initial_metrics = teacher_executed_action_metrics(
                initial_pred,
                action_tensor,
                weight_tensor,
            )

        num_samples = obs_tensor.shape[0]
        batch_size = min(self.teacher_bc_batch_size, num_samples)
        min_epochs = max(1, int(min_epochs))
        best_metrics = initial_metrics
        initial_state = {
            key: value.detach().clone()
            for key, value in self.policy.state_dict().items()
        }
        best_state = initial_state
        # DAgger must not perturb PPO's optimizer moments or learning-rate
        # schedule. A short-lived optimizer also makes each distillation burst
        # independently gated and reproducible.
        optimizer = th.optim.Adam(
            self.policy.parameters(),
            lr=learning_rate,
        )
        epoch = 0
        for epoch in range(1, epochs + 1):
            permutation = th.randperm(
                num_samples,
                device=self.device,
            )
            for start in range(0, num_samples, batch_size):
                indices = permutation[start:start + batch_size]
                predicted_actions, _, _ = self.policy(
                    obs_tensor[indices],
                    deterministic=True,
                )
                executed = th.clamp(
                    predicted_actions,
                    -1.0,
                    1.0,
                )
                executed_direction = F.normalize(
                    executed,
                    dim=1,
                    eps=1e-6,
                )
                raw_direction = F.normalize(
                    predicted_actions,
                    dim=1,
                    eps=1e-6,
                )
                executed_direction_loss = weighted_mse(
                    executed_direction,
                    teacher_direction[indices],
                    weight_tensor[indices],
                )
                raw_direction_loss = weighted_mse(
                    raw_direction,
                    teacher_direction[indices],
                    weight_tensor[indices],
                )
                action_loss = weighted_mse(
                    executed,
                    action_tensor[indices],
                    weight_tensor[indices],
                )
                norm_loss = weighted_mse(
                    th.linalg.vector_norm(
                        predicted_actions,
                        dim=1,
                    ),
                    teacher_norm[indices],
                    weight_tensor[indices],
                )
                loss = self.teacher_bc_weight * (
                    executed_direction_loss
                    + TEACHER_RAW_DIRECTION_LOSS_WEIGHT
                    * raw_direction_loss
                    + TEACHER_ACTION_LOSS_WEIGHT * action_loss
                    + TEACHER_ACTION_NORM_LOSS_WEIGHT * norm_loss
                )
                optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(
                    self.policy.parameters(),
                    self.max_grad_norm,
                )
                optimizer.step()
                self._teacher_updates += 1

            with th.no_grad():
                predicted, _, _ = self.policy(
                    obs_tensor,
                    deterministic=True,
                )
                epoch_metrics = teacher_executed_action_metrics(
                    predicted,
                    action_tensor,
                    weight_tensor,
                )
            if (
                epoch_metrics["direction_mse"]
                < best_metrics["direction_mse"]
            ):
                best_metrics = epoch_metrics
                best_state = {
                    key: value.detach().clone()
                    for key, value in self.policy.state_dict().items()
                }
            if (
                epoch >= min_epochs
                and target_mse is not None
                and epoch_metrics["direction_mse"] <= target_mse
                and (
                    target_action_mse is None
                    or epoch_metrics["action_mse"] <= target_action_mse
                )
                and (
                    target_norm_mse is None
                    or epoch_metrics["executed_norm_mse"]
                    <= target_norm_mse
                )
            ):
                break

        accepted = (
            best_metrics["direction_mse"]
            <= initial_metrics["direction_mse"]
            - TEACHER_UPDATE_MIN_DIRECTION_IMPROVEMENT
        )
        self.policy.load_state_dict(best_state if accepted else initial_state)
        if not accepted:
            final_metrics = initial_metrics
        else:
            final_metrics = best_metrics

        if getattr(self, "_logger", None) is not None:
            self.logger.record(f"teacher/{tag}/samples", num_samples)
            self.logger.record(
                f"teacher/{tag}/direction_mse_before",
                initial_metrics["direction_mse"],
            )
            self.logger.record(
                f"teacher/{tag}/direction_mse_after",
                final_metrics["direction_mse"],
            )
            self.logger.record(
                f"teacher/{tag}/action_mse_before",
                initial_metrics["action_mse"],
            )
            self.logger.record(
                f"teacher/{tag}/action_mse_after",
                final_metrics["action_mse"],
            )
            self.logger.record(
                f"teacher/{tag}/executed_norm_mse_before",
                initial_metrics["executed_norm_mse"],
            )
            self.logger.record(
                f"teacher/{tag}/executed_norm_mse_after",
                final_metrics["executed_norm_mse"],
            )
            self.logger.record(
                f"teacher/{tag}/mean_raw_norm_before",
                initial_metrics["mean_raw_norm"],
            )
            self.logger.record(
                f"teacher/{tag}/mean_raw_norm_after",
                final_metrics["mean_raw_norm"],
            )
            self.logger.record(
                f"teacher/{tag}/raw_norm_mse_before",
                initial_metrics["raw_norm_mse"],
            )
            self.logger.record(
                f"teacher/{tag}/raw_norm_mse_after",
                final_metrics["raw_norm_mse"],
            )
            self.logger.record(
                f"teacher/{tag}/epochs",
                epoch,
            )
            self.logger.record(
                f"teacher/{tag}/accepted",
                float(accepted),
            )
        print(
            f"[TEACHER:{tag}] n={num_samples} | "
            f"DirMSE {initial_metrics['direction_mse']:.4f} -> "
            f"{final_metrics['direction_mse']:.4f} | "
            f"ExecActionMSE {initial_metrics['action_mse']:.3f} -> "
            f"{final_metrics['action_mse']:.3f} | "
            f"ExecNormMSE {initial_metrics['executed_norm_mse']:.3f} -> "
            f"{final_metrics['executed_norm_mse']:.3f} | "
            f"meanRawNorm {initial_metrics['mean_raw_norm']:.3f} -> "
            f"{final_metrics['mean_raw_norm']:.3f} | "
            f"update={'kept' if accepted else 'rolled_back'} | "
            f"epochs={epoch}/{epochs} | "
            f"updates={self._teacher_updates}",
            flush=True,
        )
        return final_metrics["direction_mse"]

    def pretrain_teacher(
        self,
        observations,
        actions,
        *,
        epochs=TEACHER_PRETRAIN_EPOCHS,
        learning_rate=TEACHER_PRETRAIN_LR,
        target_mse=TEACHER_PRETRAIN_TARGET_MSE,
        target_action_mse=TEACHER_PRETRAIN_TARGET_ACTION_MSE,
        target_norm_mse=TEACHER_PRETRAIN_TARGET_NORM_MSE,
        min_epochs=TEACHER_PRETRAIN_MIN_EPOCHS,
    ):
        return self._teacher_supervised_update(
            observations,
            actions,
            epochs=max(1, int(epochs)),
            learning_rate=learning_rate,
            target_mse=target_mse,
            target_action_mse=target_action_mse,
            target_norm_mse=target_norm_mse,
            min_epochs=min_epochs,
            tag="pretrain",
        )

    def _teacher_imitation_update(self):
        if not self.teacher_bc_enabled:
            return
        self._drain_teacher_data_to_buffer()
        num_samples = self._teacher_observations.shape[0]
        if num_samples < self.teacher_bc_min_samples:
            return
        if self._teacher_update_calls % self.teacher_bc_interval != 0:
            return
        self._teacher_supervised_update(
            self._teacher_observations,
            self._teacher_actions,
            epochs=self.teacher_bc_epochs,
            learning_rate=self.teacher_bc_lr,
            tag="dagger",
        )

    def reset_action_log_std(self, value):
        if value is None:
            return
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("initial log_std must be finite")
        value = float(
            np.clip(value, self.log_std_min, self.log_std_max)
        )
        with th.no_grad():
            self.policy.log_std.fill_(value)

    def clamp_action_log_std(self):
        with th.no_grad():
            self.policy.log_std.clamp_(
                self.log_std_min,
                self.log_std_max,
            )

    def train(self):
        super().train()
        # A resumed checkpoint can carry a runaway Gaussian scale. Clamping
        # keeps stochastic rollouts and PPO gradients meaningful while
        # leaving deterministic action means unchanged.
        self.clamp_action_log_std()
        self._teacher_update_calls += 1
        self._teacher_imitation_update()


def collect_teacher_dataset(
    model,
    training_env,
    num_steps,
    seed=31_337,
    rollout_mode="stochastic",
    noise_std=0.05,
    disable_action_cache=False,
    safety_intervention=False,
    intervention_distance=TEACHER_INTERVENTION_DISTANCE,
    intervention_pressure=TEACHER_INTERVENTION_PRESSURE,
    intervention_wall_clearance=(
        TEACHER_INTERVENTION_WALL_CLEARANCE
    ),
    stage=None,
):
    """Collect on-policy states and predictive teacher labels."""
    base_env = (
        training_env.venv
        if isinstance(training_env, VecNormalize)
        else training_env
    )
    if not hasattr(base_env, "drain_teacher_data"):
        raise ValueError("Training environment does not collect teacher data")

    for master in base_env.masters:
        master.set_teacher_action_cache_enabled(
            not disable_action_cache
        )
    base_env.drain_teacher_data()
    np.random.seed(seed)
    observations = []
    actions = []
    obs = training_env.reset()
    if stage is None:
        stage = base_env.masters[0].curriculum.stage
    collected_steps = 0
    collected_labels = 0
    intervention_steps = 0
    next_progress = 2_048
    while collected_steps < num_steps:
        if rollout_mode == "deterministic":
            predicted_actions, _ = model.predict(obs, deterministic=True)
        elif rollout_mode == "noisy":
            predicted_actions, _ = model.predict(obs, deterministic=True)
            predicted_actions = np.clip(
                np.asarray(predicted_actions, dtype=np.float32)
                + np.random.normal(
                    0.0,
                    float(noise_std),
                    size=np.shape(predicted_actions),
                ),
                -1.0,
                1.0,
            )
        else:
            predicted_actions, _ = model.predict(obs, deterministic=False)
        predicted_actions = np.asarray(
            predicted_actions,
            dtype=np.float32,
        ).copy()
        if safety_intervention:
            for env_index, master in enumerate(base_env.masters):
                blue_pos = master.data.xpos[master.blue_id]
                min_dist = min(
                    (
                        float(np.linalg.norm(
                            master.data.xpos[rid] - blue_pos
                        ))
                        for red_index, rid in enumerate(master.red_ids)
                        if not master.agent_dead[red_index]
                    ),
                    default=np.inf,
                )
                wall_clearance = min(
                    WALL_INNER_CENTER_LIMIT - abs(float(blue_pos[0])),
                    WALL_INNER_CENTER_LIMIT - abs(float(blue_pos[1])),
                )
                vertical_clearance = min(
                    CEILING_CENTER_LIMIT - float(blue_pos[2]),
                    float(blue_pos[2]) - FLOOR_CENTER_LIMIT,
                )
                pressure = master._compute_encirclement_ray_pressure(
                    blue_pos
                )
                should_intervene = (
                    min_dist <= intervention_distance
                    or pressure >= intervention_pressure
                    or wall_clearance <= intervention_wall_clearance
                    or vertical_clearance
                    <= intervention_wall_clearance
                )
                if should_intervene:
                    predicted_actions[env_index] = (
                        master._compute_escape_teacher_action(stage)
                    )
                    intervention_steps += 1
        obs, _, _, _ = training_env.step(predicted_actions)
        collected_steps += base_env.num_envs

        batch_obs, batch_actions, batch_masks = (
            base_env.drain_teacher_data()
        )
        if batch_obs is None:
            continue
        valid = batch_masks.reshape(-1) > 0.5
        batch_obs = batch_obs.reshape(valid.shape[0], -1)[valid]
        batch_actions = batch_actions.reshape(valid.shape[0], -1)[valid]
        observations.append(batch_obs)
        actions.append(batch_actions)
        collected_labels += batch_obs.shape[0]
        if collected_steps >= next_progress:
            print(
                f"[TEACHER:collect] progress={collected_steps}/{num_steps} "
                f"labels={collected_labels}",
                flush=True,
            )
            next_progress += 2_048

    if not observations:
        raise RuntimeError(
            "Teacher collection produced no labels; force fixed pursuers "
            "with --fixed-prob 1.0."
        )
    dataset_obs = np.concatenate(observations, axis=0).astype(np.float32)
    dataset_actions = np.concatenate(actions, axis=0).astype(np.float32)
    print(
        f"[TEACHER:collect] env_steps={collected_steps} "
        f"labels={dataset_obs.shape[0]} "
        f"label_rate={dataset_obs.shape[0] / collected_steps:.3f} "
        f"rollout={rollout_mode} "
        f"intervention={safety_intervention} "
        f"intervention_rate="
        f"{intervention_steps / max(collected_steps, 1):.3f}",
        flush=True,
    )
    return dataset_obs, dataset_actions


def collect_successful_teacher_dataset(
    stage,
    episodes,
    seed=41_337,
    scenario_mode="normal",
    red_spawn_distribution="uniform",
    special_obstacle_reduction=0,
    disable_action_cache=False,
):
    """Keep only states from teacher rollouts that survive to timeout."""
    env = EscapeMasterEnv(
        seed=seed,
        force_red_policy_mode="fixed",
        scenario_mode=scenario_mode,
        red_spawn_distribution=red_spawn_distribution,
        special_obstacle_reduction=special_obstacle_reduction,
    )
    env.set_teacher_action_cache_enabled(not disable_action_cache)
    env.set_curriculum_stage(stage)
    dataset_observations = []
    dataset_actions = []
    successful_episodes = 0
    total_steps = 0
    for episode_idx in range(episodes):
        env.set_seed(seed + episode_idx)
        obs = env.reset()
        episode_observations = []
        episode_actions = []
        done = False
        while not done:
            action = env._compute_escape_teacher_action(stage)
            episode_observations.append(obs.copy())
            episode_actions.append(action.copy())
            obs, _, done, info = env.step(action)
        total_steps += len(episode_observations)
        if info["is_success"]:
            successful_episodes += 1
            dataset_observations.extend(episode_observations)
            dataset_actions.extend(episode_actions)
        if (episode_idx + 1) % 8 == 0:
            print(
                f"[TEACHER:success] episodes={episode_idx + 1}/{episodes} "
                f"wins={successful_episodes} "
                f"labels={len(dataset_observations)}",
                flush=True,
            )

    if not dataset_observations:
        raise RuntimeError(
            "Successful teacher pretraining produced no episodes"
        )
    dataset_obs = np.asarray(
        dataset_observations,
        dtype=np.float32,
    )
    dataset_actions = np.asarray(
        dataset_actions,
        dtype=np.float32,
    )
    print(
        f"[TEACHER:success] episodes={episodes} "
        f"wins={successful_episodes} "
        f"win_rate={successful_episodes / episodes:.3f} "
        f"rollout_steps={total_steps} "
        f"labels={dataset_obs.shape[0]}",
        flush=True,
    )
    return dataset_obs, dataset_actions


# ============================================================
# 6. Callback
# ============================================================
class EscapeRefineCallback(BaseCallback):
    def __init__(self, eval_env, eval_episodes=EVAL_EPISODES,
                 eval_freq_timesteps=EVAL_FREQ_TIMESTEPS, verbose=0):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_episodes = eval_episodes
        self.eval_freq_timesteps = eval_freq_timesteps
        self.last_eval_timestep = 0
        self.best_score_per_stage = {}
        self.best_model_path = os.path.join(MODEL_DIR, f"escape_{OUTPUT_TAG}_best")
        self.best_vecnorm_path = os.path.join(MODEL_DIR, f"escape_vec_normalize_{OUTPUT_TAG}_best.pkl")
        self.consecutive_success = 0
        self.current_stage = START_STAGE
        self.entropy_coef = ENTROPY_COEF_INIT
        self.entropy_anneal_start_timestep = 0

    def _on_training_start(self):
        self.entropy_anneal_start_timestep = self.num_timesteps

    def _set_stage(self, stage):
        self.eval_env.venv.set_curriculum_stage(stage)
        self.training_env.venv.set_curriculum_stage(stage)

    def _on_step(self):
        elapsed = self.num_timesteps - self.entropy_anneal_start_timestep
        progress = min(1.0, elapsed / ENTROPY_DECAY_STEPS)
        self.entropy_coef = ENTROPY_COEF_INIT + (ENTROPY_COEF_MIN - ENTROPY_COEF_INIT) * progress
        self.model.ent_coef = self.entropy_coef
        if self.num_timesteps - self.last_eval_timestep >= self.eval_freq_timesteps:
            self.last_eval_timestep = self.num_timesteps
            self._run_evaluation(f"T={self.num_timesteps}")
        return True

    def _evaluate(self):
        start_time = time.time()
        sr_list, st_list, md_list, hits_list, bd_list = [], [], [], [], []
        corner_sr_list, non_corner_sr_list = [], []
        success_by_policy = {mode: [] for mode in RED_POLICY_MODES}
        non_corner_by_policy = {mode: [] for mode in RED_POLICY_MODES}
        episodes_done = 0
        obs = self.eval_env.reset()
        steps = [0] * NUM_SIMS
        min_dists = [np.inf] * NUM_SIMS

        while episodes_done < self.eval_episodes:
            actions, _ = self.model.predict(obs, deterministic=True)
            obs, rewards_batch, dones, infos = self.eval_env.step(actions)
            for i in range(NUM_SIMS):
                steps[i] += 1
                min_dists[i] = min(min_dists[i], infos[i]["min_dist"])
                if dones[i]:
                    success = 1.0 if infos[i]["is_success"] else 0.0
                    sr_list.append(success)
                    st_list.append(steps[i])
                    md_list.append(min_dists[i])
                    hits_list.append(infos[i].get("blue_hits", 0))
                    if infos[i].get("is_corner_episode", False):
                        corner_sr_list.append(success)
                    else:
                        non_corner_sr_list.append(success)
                    policy_mode = infos[i].get("red_policy_mode", "rule")
                    success_by_policy.setdefault(policy_mode, []).append(
                        success
                    )
                    if not infos[i].get("is_corner_episode", False):
                        non_corner_by_policy.setdefault(
                            policy_mode,
                            [],
                        ).append(success)
                    if "reward_breakdown" in infos[i]:
                        bd_list.append(infos[i]["reward_breakdown"])
                    episodes_done += 1
                    steps[i] = 0
                    min_dists[i] = np.inf

        sr = float(np.mean(sr_list))
        avg_steps = float(np.mean(st_list))
        avg_min_dist = float(np.mean(md_list))
        avg_hits = float(np.mean(hits_list))
        bd_avg = {}
        if bd_list:
            for k in bd_list[0].keys():
                bd_avg[k] = float(np.mean([b.get(k, 0.0) for b in bd_list]))
        corner_sr = float(np.mean(corner_sr_list)) if corner_sr_list else float("nan")
        non_corner_sr = float(np.mean(non_corner_sr_list)) if non_corner_sr_list else float("nan")
        policy_rates = {
            mode: (
                float(np.mean(values))
                if values
                else float("nan")
            )
            for mode, values in success_by_policy.items()
        }
        policy_counts = {
            mode: len(values)
            for mode, values in success_by_policy.items()
        }
        policy_non_corner_rates = {
            mode: (
                float(np.mean(values))
                if values
                else float("nan")
            )
            for mode, values in non_corner_by_policy.items()
        }
        return {
            "sr": sr,
            "avg_steps": avg_steps,
            "avg_min_dist": avg_min_dist,
            "avg_hits": avg_hits,
            "breakdown": bd_avg,
            "corner_sr": corner_sr,
            "non_corner_sr": non_corner_sr,
            "n_corner": len(corner_sr_list),
            "n_non_corner": len(non_corner_sr_list),
            "policy_rates": policy_rates,
            "policy_counts": policy_counts,
            "policy_non_corner_rates": policy_non_corner_rates,
            "elapsed": time.time() - start_time,
        }

    def _run_evaluation(self, label):
        evaluated_stage = self.current_stage
        metrics = self._evaluate()
        sr = metrics["sr"]
        avg_steps = metrics["avg_steps"]
        avg_min_dist = metrics["avg_min_dist"]
        avg_hits = metrics["avg_hits"]
        bd = metrics["breakdown"]
        corner_sr = metrics["corner_sr"]
        non_corner_sr = metrics["non_corner_sr"]
        n_corner = metrics["n_corner"]
        n_non_corner = metrics["n_non_corner"]
        eval_time = metrics["elapsed"]

        # Keep every periodic evaluation snapshot. The best-checkpoint gate is
        # intentionally strict, so a long refinement run must not lose all of
        # its intermediate policies when that gate is not reached.
        periodic_model_path = os.path.join(
            MODEL_DIR,
            f"escape_{OUTPUT_TAG}_eval_{self.num_timesteps}",
        )
        periodic_vecnorm_path = os.path.join(
            MODEL_DIR,
            f"escape_vec_normalize_{OUTPUT_TAG}_eval_"
            f"{self.num_timesteps}.pkl",
        )
        self.model.save(periodic_model_path)
        if isinstance(self.training_env, VecNormalize):
            self.training_env.save(periodic_vecnorm_path)
        print(
            f"💾 周期检查点: {periodic_model_path}.zip",
            flush=True,
        )

        cur = EscapeCurriculum(stage=evaluated_stage)
        _, _, _, _, threshold = cur.get_stage_config()
        policy_labels = {
            "mappo": "MAPPO追击",
            "rule": "规则追击",
            "random": "随机追击",
            "fixed": "固定追击",
        }
        for mode in RED_POLICY_MODES:
            count = metrics["policy_counts"].get(mode, 0)
            rate = metrics["policy_rates"].get(mode, float("nan"))
            if count <= 0 or not np.isfinite(rate):
                continue
            print(
                f"   [{mode.upper()}] {policy_labels[mode]}: "
                f"存活率={rate*100:.1f}% (n={count})",
                flush=True,
            )

        rule_sr = metrics["policy_rates"].get("rule", float("nan"))
        mappo_sr = metrics["policy_rates"].get("mappo", float("nan"))
        fixed_sr = metrics["policy_rates"].get("fixed", float("nan"))
        rule_non_corner = metrics["policy_non_corner_rates"].get(
            "rule",
            float("nan"),
        )
        mappo_non_corner = metrics["policy_non_corner_rates"].get(
            "mappo",
            float("nan"),
        )
        fixed_non_corner = metrics["policy_non_corner_rates"].get(
            "fixed",
            float("nan"),
        )
        judge_sr = (
            rule_non_corner
            if np.isfinite(rule_non_corner)
            else (
                rule_sr
                if np.isfinite(rule_sr)
                else non_corner_sr
            )
        )
        mappo_judge_sr = (
            mappo_non_corner
            if np.isfinite(mappo_non_corner)
            else mappo_sr
        )
        fixed_judge_sr = (
            fixed_non_corner
            if np.isfinite(fixed_non_corner)
            else fixed_sr
        )
        robust_sr = min(
            value
            for value in (
                sr,
                judge_sr,
                mappo_judge_sr,
                fixed_judge_sr,
            )
            if np.isfinite(value)
        )
        score = avg_steps + 100.0 * robust_sr

        print(
            f"\n🧪 {label} | Stage={evaluated_stage} | "
            f"存活率={sr*100:.1f}% (阈值{threshold*100:.0f}%) | "
            f"平均步数={avg_steps:.0f} | Score={score:.1f} | "
            f"最近距离={avg_min_dist:.2f}m | 平均被撞={avg_hits:.1f}次 | "
            f"Ent={self.entropy_coef:.4f} | Time={eval_time:.1f}s",
            flush=True,
        )

        # 分组统计
        if n_corner > 0:
            print(f"   📊 墙角场景: 成功率={corner_sr*100:.1f}% (n={n_corner})", flush=True)
        if n_non_corner > 0:
            print(f"   📊 正常场景: 成功率={non_corner_sr*100:.1f}% (n={n_non_corner})", flush=True)

        if bd:
            s = "   R["
            s += f"surv={bd.get('survival', 0):.1f} "
            s += f"radial={bd.get('radial', 0):.1f} "
            s += f"emerg={bd.get('emergency', 0):.1f} "
            s += f"safe={bd.get('safety_balance', 0):.1f} "
            s += f"sr={bd.get('safety_ratio', 0):.1f} "
            s += f"wall={bd.get('wall_danger', 0):.1f} "
            s += f"block={bd.get('blocked', 0):.1f} "
            s += f"encirc={bd.get('encircle_ray', 0):.1f} "
            s += f"open_dir={bd.get('open_direction', 0):.1f} "
            s += f"open_prog={bd.get('open_direction_progress', 0):.1f} "
            s += f"center={bd.get('center', 0):.1f} "
            s += f"vert_safe={bd.get('vertical_safe_evasion', 0):.1f} "
            s += f"vert_wall={bd.get('vertical_boundary', 0):.1f} "
            s += f"vert={bd.get('vertical_evasion', 0):.1f} "
            s += f"breakout={bd.get('emergency_breakout', 0):.1f} "
            s += f"breakout_evt={bd.get('breakout_event', 0):.1f} "
            s += f"lat={bd.get('lateral', 0):.1f} "
            s += f"margin={bd.get('contact_margin', 0):.1f} "
            s += f"near={bd.get('near_miss', 0):.1f} "
            s += f"evade={bd.get('post_hit_evasion', 0):.1f} "
            s += f"clear={bd.get('cooldown_clear', 0):.1f} "
            s += f"hit={bd.get('hit', 0):.1f} "
            s += f"recover={bd.get('recover', 0):.1f} "
            s += f"term={bd.get('terminal', 0):.1f}]"
            print(s, flush=True)

        # 【修复】晋级判定使用 non_corner_sr（避免墙角场景污染）
        mappo_ok = (
            not np.isfinite(mappo_sr)
            or mappo_sr >= 0.40
        )
        min_rate_failures = []
        for mode, min_rate in CHECKPOINT_POLICY_MIN_RATES.items():
            count = metrics["policy_counts"].get(mode, 0)
            rate = metrics["policy_rates"].get(mode, float("nan"))
            if count > 0 and np.isfinite(rate) and rate < min_rate:
                min_rate_failures.append(
                    f"{mode}={rate*100:.1f}%<{min_rate*100:.0f}%"
                )
        checkpoint_eligible = (
            robust_sr >= CHECKPOINT_MIN_OVERALL_RATE
            and not min_rate_failures
        )
        print(
            f"   [BEST GATE] eligible={checkpoint_eligible} | "
            f"robust_min={CHECKPOINT_MIN_OVERALL_RATE*100:.0f}%"
            + (
                " | " + ", ".join(min_rate_failures)
                if min_rate_failures
                else ""
            ),
            flush=True,
        )

        if judge_sr >= threshold and mappo_ok:
            self.consecutive_success += 1
            print(f"✅ 连续达标(正常场景): {self.consecutive_success}/{TARGET_CONSECUTIVE_EVALS}", flush=True)
            if self.consecutive_success >= TARGET_CONSECUTIVE_EVALS:
                stage_model_path = os.path.join(MODEL_DIR, f"escape_{OUTPUT_TAG}_stage{evaluated_stage}_best")
                stage_vecnorm_path = os.path.join(MODEL_DIR, f"escape_vec_normalize_{OUTPUT_TAG}_stage{evaluated_stage}_best.pkl")
                self.model.save(stage_model_path)
                if isinstance(self.training_env, VecNormalize):
                    self.training_env.save(stage_vecnorm_path)
                print(f"💾 保存阶段 {evaluated_stage} 快照", flush=True)
                if evaluated_stage in STAGE_SEQUENCE:
                    idx = STAGE_SEQUENCE.index(evaluated_stage)
                    if idx + 1 < len(STAGE_SEQUENCE):
                        self.current_stage = STAGE_SEQUENCE[idx + 1]
                        self._set_stage(self.current_stage)
                        print(f"🚀 阶段提升至 {self.current_stage}（熵保持={self.entropy_coef:.4f}）", flush=True)
                        self.last_eval_timestep = self.num_timesteps
                self.consecutive_success = 0
        else:
            self.consecutive_success = 0

        prev = self.best_score_per_stage.get(evaluated_stage)
        save_best = False
        if checkpoint_eligible and prev is None:
            save_best = True
        elif checkpoint_eligible and robust_sr > prev["sr"]:
            save_best = True
        elif (
            checkpoint_eligible
            and robust_sr == prev["sr"]
            and avg_hits < prev["hits"]
        ):
            save_best = True

        if save_best:
            self.best_score_per_stage[evaluated_stage] = {
                "sr": robust_sr,
                "hits": avg_hits,
            }
            self.model.save(self.best_model_path)
            if isinstance(self.training_env, VecNormalize):
                self.training_env.save(self.best_vecnorm_path)
            print(
                f"💾 Stage {evaluated_stage} 新最佳 "
                f"(robust_sr={robust_sr*100:.1f}%, "
                f"mappo={mappo_judge_sr*100:.1f}%, "
                f"rule={judge_sr*100:.1f}%, "
                f"fixed={fixed_judge_sr*100:.1f}%, "
                f"hits={avg_hits:.1f})",
                flush=True,
            )


# ============================================================
# 7. 加载检测
# ============================================================
def _resolve_checkpoint_file(path_or_name, default_dir, suffix=""):
    path = os.path.expanduser(str(path_or_name))
    if not os.path.isabs(path) and not os.path.dirname(path):
        path = os.path.join(default_dir, path)
    if suffix and not path.endswith(suffix):
        path += suffix
    return os.path.abspath(path)


def expand_policy_hidden_layers(model, hidden_size):
    """Expand a two-layer MLP actor/critic while preserving old behavior."""
    hidden_size = int(hidden_size)
    extractor = model.policy.mlp_extractor
    old_policy_net = extractor.policy_net
    old_value_net = extractor.value_net
    old_action_net = model.policy.action_net
    old_value_head = model.policy.value_net
    old_hidden = int(old_action_net.in_features)
    if hidden_size <= old_hidden:
        raise ValueError(
            "--expand-policy-hidden must exceed the checkpoint hidden width"
        )
    if not all(
        isinstance(layer, th.nn.Linear)
        for layer in (
            old_policy_net[0],
            old_policy_net[2],
            old_value_net[0],
            old_value_net[2],
        )
    ):
        raise TypeError("Expected linear layers in the checkpoint MLP")

    def expanded_network(old_network):
        input_dim = int(old_network[0].in_features)
        new_network = th.nn.Sequential(
            th.nn.Linear(input_dim, hidden_size),
            th.nn.Tanh(),
            th.nn.Linear(hidden_size, hidden_size),
            th.nn.Tanh(),
        ).to(
            device=old_network[0].weight.device,
            dtype=old_network[0].weight.dtype,
        )
        with th.no_grad():
            new_network[0].weight.zero_()
            new_network[0].bias.zero_()
            new_network[2].weight.zero_()
            new_network[2].bias.zero_()
            new_network[0].weight[:old_hidden, :input_dim] = (
                old_network[0].weight
            )
            new_network[0].bias[:old_hidden] = old_network[0].bias
            new_network[2].weight[:old_hidden, :old_hidden] = (
                old_network[2].weight
            )
            new_network[2].bias[:old_hidden] = old_network[2].bias
        return new_network

    def expanded_head(old_head):
        new_head = th.nn.Linear(
            hidden_size,
            int(old_head.out_features),
        ).to(
            device=old_head.weight.device,
            dtype=old_head.weight.dtype,
        )
        with th.no_grad():
            new_head.weight.zero_()
            new_head.bias.copy_(old_head.bias)
            new_head.weight[:, :old_hidden] = old_head.weight
        return new_head

    extractor.policy_net = expanded_network(old_policy_net)
    extractor.value_net = expanded_network(old_value_net)
    model.policy.action_net = expanded_head(old_action_net)
    model.policy.value_net = expanded_head(old_value_head)
    learning_rate = model.learning_rate
    if callable(learning_rate):
        learning_rate = learning_rate(1.0)
    model.policy.optimizer = th.optim.Adam(
        model.policy.parameters(),
        lr=float(learning_rate),
        eps=1e-5,
    )
    print(
        f"   Policy MLP expanded: {old_hidden}x{old_hidden} -> "
        f"{hidden_size}x{hidden_size}",
        flush=True,
    )


def check_load_available(
    model_name=None,
    vecnorm_name=None,
    *,
    allow_fallback=True,
):
    requested_model = model_name or LOAD_MODEL_NAME
    requested_vecnorm = vecnorm_name or LOAD_VECNORM_NAME
    if not requested_model or not requested_vecnorm:
        return None, None, None
    zip_path = _resolve_checkpoint_file(
        requested_model,
        MODEL_DIR,
        suffix=".zip",
    )
    model_dir = os.path.dirname(zip_path)
    pkl_path = _resolve_checkpoint_file(
        requested_vecnorm,
        model_dir,
        suffix=".pkl",
    )
    requested_tag = os.path.basename(zip_path)[:-len(".zip")]
    print(f"\n🔍 检测加载文件可用性 (优先 {requested_tag})...")
    print(f"   模型路径: {zip_path}")
    if os.path.exists(zip_path) and os.path.exists(pkl_path):
        t = datetime.datetime.fromtimestamp(os.path.getmtime(zip_path))
        print(f"   ✅ 找到 {requested_tag}: {t}")
        return zip_path, pkl_path, requested_tag

    if not allow_fallback:
        missing = [
            path
            for path in (zip_path, pkl_path)
            if not os.path.exists(path)
        ]
        raise FileNotFoundError(
            "Explicit escape checkpoint is incomplete: "
            + ", ".join(missing)
        )

    if not FALLBACK_LOAD_MODEL_NAME or not FALLBACK_LOAD_VECNORM_NAME:
        return None, None, None
    fb_zip = os.path.join(
        MODEL_DIR,
        FALLBACK_LOAD_MODEL_NAME + ".zip",
    )
    fb_pkl = os.path.join(MODEL_DIR, FALLBACK_LOAD_VECNORM_NAME)
    print(
        f"   ⚠️ {requested_tag} 不存在，"
        f"尝试回退到 {FALLBACK_LOAD_TAG}"
    )
    if os.path.exists(fb_zip) and os.path.exists(fb_pkl):
        t = datetime.datetime.fromtimestamp(os.path.getmtime(fb_zip))
        print(f"   ✅ 找到 {FALLBACK_LOAD_TAG}: {t}")
        return fb_zip, fb_pkl, FALLBACK_LOAD_TAG

    return None, None, None


def resolve_red_model_paths(model_name, vecnorm_name):
    """Find a pursuit checkpoint locally, then in the pursuit model dir."""
    if os.path.isabs(model_name):
        model_dirs = [os.path.dirname(model_name)]
        model_name = os.path.basename(model_name)
    else:
        model_dirs = [MODEL_DIR, PURSUIT_MODEL_DIR]

    for model_dir in model_dirs:
        model_path = os.path.join(model_dir, model_name)
        vecnorm_path = os.path.join(model_dir, vecnorm_name)
        if (
            os.path.exists(model_path + ".zip")
            and os.path.exists(vecnorm_path)
        ):
            return model_path, vecnorm_path
    return (
        os.path.join(model_dirs[0], model_name),
        os.path.join(model_dirs[0], vecnorm_name),
    )


# ============================================================
# 8. 主函数
# ============================================================
def main():
    global FORCE_RED_POLICY_MODE, OUTPUT_TAG
    global NUM_SIMS
    global RULE_PURSUER_SPEED_RATIO, FIXED_PURSUER_SPEED_RATIO
    global RED_POLICY_MAPPO_PROB, RED_POLICY_RULE_PROB
    global RED_POLICY_RANDOM_PROB, RED_POLICY_FIXED_PROB
    global LOAD_MODEL_NAME, LOAD_VECNORM_NAME
    global TEACHER_ACTION_LOSS_WEIGHT, TEACHER_ACTION_NORM_LOSS_WEIGHT
    global PRESSURE_TRAIN_PROB, POST_HIT_TRAIN_PROB, CORNER_TRAIN_PROB
    global ENCIRCLE_RAY_PENALTY
    global CHECKPOINT_MIN_OVERALL_RATE, CHECKPOINT_POLICY_MIN_RATES
    global BLUE_OPEN_DIRECTION_WEIGHT
    global BLUE_OPEN_DIRECTION_PENALTY_WEIGHT
    global BLUE_OPEN_DIRECTION_PROGRESS_WEIGHT
    global BLUE_OPEN_DIRECTION_PROGRESS_SCALE
    global BLUE_OPEN_DIRECTION_MIN_CLEARANCE
    global BLUE_OPEN_DIRECTION_PRESSURE_THRESHOLD
    global BLUE_CENTER_REWARD_WEIGHT, BLUE_CENTER_REWARD_RADIUS
    global BLUE_CENTER_PRESSURE_THRESHOLD
    global BLUE_VERTICAL_EVASION_WEIGHT
    global BLUE_VERTICAL_EVASION_ACTIVATION_DIST
    global BLUE_VERTICAL_EVASION_PRESSURE_THRESHOLD
    global BLUE_VERTICAL_EVASION_CLEARANCE_SCALE
    global BLUE_VERTICAL_SAFE_EVASION_WEIGHT
    global BLUE_VERTICAL_SAFE_EVASION_ACTIVATION_DIST
    global BLUE_VERTICAL_SAFE_EVASION_PRESSURE_THRESHOLD
    global BLUE_VERTICAL_BOUNDARY_PENALTY_WEIGHT
    global BLUE_VERTICAL_BOUNDARY_DANGER_DIST
    global BLUE_VERTICAL_RED_BIAS_DIST
    global BLUE_EMERGENCY_BREAKOUT_WEIGHT
    global BLUE_EMERGENCY_BREAKOUT_ACTIVATION_DIST
    global BLUE_EMERGENCY_BREAKOUT_PRESSURE_THRESHOLD
    global BLUE_EMERGENCY_BREAKOUT_CLEARANCE_SCALE
    global BLUE_EMERGENCY_BREAKOUT_EVENT_BONUS
    global BLUE_EMERGENCY_BREAKOUT_EVENT_DIST
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument(
        "--sims",
        type=int,
        default=NUM_SIMS,
        help="Number of parallel simulation environments.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override the PPO learning rate when refining a checkpoint.",
    )
    parser.add_argument(
        "--target-kl",
        type=float,
        default=None,
        help="Override the PPO target KL when refining a checkpoint.",
    )
    parser.add_argument(
        "--n-epochs",
        type=int,
        default=PPO_EPOCHS,
        help="PPO optimization epochs per rollout.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="PPO minibatch size.",
    )
    parser.add_argument(
        "--expand-policy-hidden",
        type=int,
        default=0,
        help=(
            "Expand a loaded checkpoint's two hidden MLP layers to this "
            "width before teacher pretraining."
        ),
    )
    parser.add_argument(
        "--initial-log-std",
        type=float,
        default=None,
        help=(
            "Reset the Gaussian policy log standard deviation before "
            "continuing from a checkpoint."
        ),
    )
    parser.add_argument(
        "--log-std-min",
        type=float,
        default=PPO_LOG_STD_MIN,
    )
    parser.add_argument(
        "--log-std-max",
        type=float,
        default=PPO_LOG_STD_MAX,
    )
    parser.add_argument("--start-stage", type=float, default=START_STAGE)
    parser.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=EVAL_FREQ_TIMESTEPS,
    )
    parser.add_argument(
        "--red-policy",
        choices=("mixed",) + SUPPORTED_RED_POLICY_MODES,
        default="mixed",
    )
    parser.add_argument("--output-tag", default=OUTPUT_TAG)
    parser.add_argument(
        "--load-model",
        default=None,
        help="Checkpoint stem or path to continue training from.",
    )
    parser.add_argument(
        "--load-vecnorm",
        default=LOAD_VECNORM_NAME,
        help="Matching VecNormalize checkpoint to continue training from.",
    )
    parser.add_argument(
        "--reset-lidar-normalization",
        action="store_true",
        help=(
            "Reset only the lidar slice of VecNormalize statistics. Use this "
            "when continuing a checkpoint trained before lidar self-hit was "
            "excluded."
        ),
    )
    parser.add_argument("--red-model", default=RED_MODEL_NAME)
    parser.add_argument("--red-vecnorm", default=RED_VECNORM_NAME)
    parser.add_argument(
        "--mappo-prob",
        type=float,
        default=RED_POLICY_MAPPO_PROB,
        help="Probability of training against the MAPPO pursuer.",
    )
    parser.add_argument(
        "--rule-prob",
        type=float,
        default=RED_POLICY_RULE_PROB,
        help="Probability of training against the L1-L4 rule pursuer.",
    )
    parser.add_argument(
        "--random-prob",
        type=float,
        default=RED_POLICY_RANDOM_PROB,
        help="Probability of training against the random pursuer.",
    )
    parser.add_argument(
        "--fixed-prob",
        type=float,
        default=RED_POLICY_FIXED_PROB,
        help="Probability of training against the L1 fixed pursuer.",
    )
    parser.add_argument(
        "--stratified-policies",
        action=argparse.BooleanOptionalAction,
        default=USE_STRATIFIED_POLICIES,
        help="Use quota-balanced pursuer scheduling in training and eval.",
    )
    parser.add_argument(
        "--pressure-prob",
        type=float,
        default=PRESSURE_TRAIN_PROB,
        help="Probability of a pressure start when train scenario is mixed.",
    )
    parser.add_argument(
        "--corner-prob",
        type=float,
        default=CORNER_TRAIN_PROB,
        help="Probability of a corner start when train scenario is mixed.",
    )
    parser.add_argument(
        "--post-hit-prob",
        type=float,
        default=POST_HIT_TRAIN_PROB,
        help=(
            "Probability of a two-hit cooldown start when train scenario "
            "is mixed."
        ),
    )
    parser.add_argument(
        "--train-scenario-mode",
        choices=SCENARIO_MODES,
        default="mixed",
    )
    parser.add_argument(
        "--eval-scenario-mode",
        choices=SCENARIO_MODES,
        default="normal",
    )
    parser.add_argument(
        "--red-spawn-distribution",
        choices=RED_SPAWN_DISTRIBUTIONS,
        default="uniform",
        help=(
            "Use scenario-specific close spawns or uniformly random "
            "red-agent positions across the arena."
        ),
    )
    parser.add_argument(
        "--special-obstacle-reduction",
        type=int,
        default=None,
        help=(
            "Obstacles removed from pressure/post-hit/corner starts. "
            "Use 0 to keep all Stage-9 obstacles."
        ),
    )
    parser.add_argument(
        "--checkpoint-min-overall",
        type=float,
        default=CHECKPOINT_MIN_OVERALL_RATE,
    )
    parser.add_argument(
        "--checkpoint-min-fixed",
        type=float,
        default=CHECKPOINT_POLICY_MIN_RATES["fixed"],
    )
    parser.add_argument(
        "--checkpoint-min-rule",
        type=float,
        default=CHECKPOINT_POLICY_MIN_RATES["rule"],
    )
    parser.add_argument(
        "--checkpoint-min-mappo",
        type=float,
        default=CHECKPOINT_POLICY_MIN_RATES["mappo"],
    )
    parser.add_argument(
        "--rule-speed-ratio",
        type=float,
        default=RULE_PURSUER_SPEED_RATIO,
        help="Speed multiplier for the rule-based pursuer policy.",
    )
    parser.add_argument(
        "--fixed-speed-ratio",
        type=float,
        default=FIXED_PURSUER_SPEED_RATIO,
        help="Speed multiplier for the L1 fixed pursuer policy.",
    )
    parser.add_argument(
        "--teacher-bc",
        action=argparse.BooleanOptionalAction,
        default=TEACHER_BC_ENABLED,
        help="Enable DAgger labels from the predictive fixed-pursuer escaper.",
    )
    parser.add_argument(
        "--teacher-epochs",
        type=int,
        default=TEACHER_BC_EPOCHS,
        help="Behavior-cloning epochs per PPO update.",
    )
    parser.add_argument(
        "--teacher-batch-size",
        type=int,
        default=TEACHER_BC_BATCH_SIZE,
    )
    parser.add_argument(
        "--teacher-lr",
        type=float,
        default=TEACHER_BC_LR,
    )
    parser.add_argument(
        "--teacher-weight",
        type=float,
        default=TEACHER_BC_WEIGHT,
    )
    parser.add_argument(
        "--teacher-action-loss-weight",
        type=float,
        default=TEACHER_ACTION_LOSS_WEIGHT,
    )
    parser.add_argument(
        "--teacher-norm-loss-weight",
        type=float,
        default=TEACHER_ACTION_NORM_LOSS_WEIGHT,
    )
    parser.add_argument(
        "--teacher-interval",
        type=int,
        default=TEACHER_BC_INTERVAL_UPDATES,
        help="Run one DAgger burst every N PPO updates.",
    )
    parser.add_argument(
        "--teacher-min-samples",
        type=int,
        default=TEACHER_BC_MIN_SAMPLES,
    )
    parser.add_argument(
        "--teacher-pretrain-steps",
        type=int,
        default=TEACHER_PRETRAIN_STEPS,
        help="Fixed-pursuer environment steps for teacher collection.",
    )
    parser.add_argument(
        "--teacher-pretrain-source",
        choices=("mixed", "success", "hybrid", "student"),
        default=TEACHER_PRETRAIN_SOURCE,
        help=(
            "Pretrain from all labels, successful teacher episodes, "
            "successful teacher plus student-visited states, or only "
            "student-visited states."
        ),
    )
    parser.add_argument(
        "--teacher-pretrain-dagger-rounds",
        type=int,
        default=TEACHER_PRETRAIN_DAGGER_ROUNDS,
        help=(
            "Extra hybrid collection/pretraining rounds using the latest "
            "student policy."
        ),
    )
    parser.add_argument(
        "--teacher-success-episodes",
        type=int,
        default=TEACHER_SUCCESS_EPISODES,
    )
    parser.add_argument(
        "--teacher-safety-intervention",
        action=argparse.BooleanOptionalAction,
        default=TEACHER_SAFETY_INTERVENTION,
        help=(
            "Let the teacher take over student rollouts near contact, "
            "high encirclement pressure, or boundaries, then hand control "
            "back when the state is safe."
        ),
    )
    parser.add_argument(
        "--teacher-intervention-distance",
        type=float,
        default=TEACHER_INTERVENTION_DISTANCE,
        help="Nearest-red distance that triggers teacher takeover.",
    )
    parser.add_argument(
        "--teacher-intervention-pressure",
        type=float,
        default=TEACHER_INTERVENTION_PRESSURE,
        help="Encirclement pressure that triggers teacher takeover.",
    )
    parser.add_argument(
        "--teacher-intervention-wall-clearance",
        type=float,
        default=TEACHER_INTERVENTION_WALL_CLEARANCE,
        help="Boundary clearance that triggers teacher takeover.",
    )
    parser.add_argument(
        "--teacher-dagger-rollout-mode",
        choices=("stochastic", "deterministic", "noisy"),
        default=TEACHER_DAGGER_ROLLOUT_MODE,
        help=(
            "Action distribution used to collect student DAgger states. "
            "Use deterministic or noisy to match closed-loop evaluation."
        ),
    )
    parser.add_argument(
        "--teacher-dagger-noise-std",
        type=float,
        default=TEACHER_DAGGER_NOISE_STD,
        help="Action noise standard deviation for noisy DAgger rollouts.",
    )
    parser.add_argument(
        "--teacher-dagger-disable-action-cache",
        action="store_true",
        default=TEACHER_DAGGER_DISABLE_ACTION_CACHE,
        help=(
            "Recompute teacher actions for every DAgger state instead of "
            "reusing an action for several consecutive states."
        ),
    )
    parser.add_argument(
        "--teacher-strict-labels",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Use only the teacher's selected action for DAgger labels; do "
            "not add or retain the student action as a candidate."
        ),
    )
    parser.add_argument(
        "--teacher-label-all-states",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Collect a teacher label at every fixed-pursuer state instead "
            "of only pressure, corner, close-contact, and wall states."
        ),
    )
    parser.add_argument(
        "--teacher-pretrain-epochs",
        type=int,
        default=TEACHER_PRETRAIN_EPOCHS,
    )
    parser.add_argument(
        "--teacher-pretrain-min-epochs",
        type=int,
        default=TEACHER_PRETRAIN_MIN_EPOCHS,
    )
    parser.add_argument(
        "--teacher-pretrain-lr",
        type=float,
        default=TEACHER_PRETRAIN_LR,
    )
    parser.add_argument(
        "--teacher-pretrain-target-mse",
        type=float,
        default=TEACHER_PRETRAIN_TARGET_MSE,
    )
    parser.add_argument(
        "--teacher-pretrain-target-action-mse",
        type=float,
        default=TEACHER_PRETRAIN_TARGET_ACTION_MSE,
    )
    parser.add_argument(
        "--teacher-pretrain-target-norm-mse",
        type=float,
        default=TEACHER_PRETRAIN_TARGET_NORM_MSE,
    )
    parser.add_argument(
        "--teacher-pretrain-only",
        action="store_true",
        help="Save the pretrained teacher checkpoint and skip PPO.",
    )
    parser.add_argument(
        "--blue-open-direction-weight",
        type=float,
        default=BLUE_OPEN_DIRECTION_WEIGHT,
        help=(
            "Reward moving toward the clearest horizontal lidar ray when "
            "the escape agent is highly encircled."
        ),
    )
    parser.add_argument(
        "--blue-open-direction-penalty-weight",
        type=float,
        default=BLUE_OPEN_DIRECTION_PENALTY_WEIGHT,
        help=(
            "Penalize moving away from the clearest horizontal lidar ray "
            "when the escape agent is highly encircled."
        ),
    )
    parser.add_argument(
        "--blue-open-direction-pressure-threshold",
        type=float,
        default=BLUE_OPEN_DIRECTION_PRESSURE_THRESHOLD,
        help="Encirclement pressure threshold for open-direction shaping.",
    )
    parser.add_argument(
        "--blue-open-progress-weight",
        type=float,
        default=BLUE_OPEN_DIRECTION_PROGRESS_WEIGHT,
        help=(
            "Reward increasing the best dense-scan clearance while "
            "encirclement pressure is high."
        ),
    )
    parser.add_argument(
        "--blue-open-progress-scale",
        type=float,
        default=BLUE_OPEN_DIRECTION_PROGRESS_SCALE,
        help=(
            "Normalized clearance improvement treated as a full-scale "
            "progress reward."
        ),
    )
    parser.add_argument(
        "--blue-open-min-clearance",
        type=float,
        default=BLUE_OPEN_DIRECTION_MIN_CLEARANCE,
        help=(
            "Soft clearance scale for open-direction shaping; narrow gaps "
            "remain weakly rewarded."
        ),
    )
    parser.add_argument(
        "--blue-center-reward-weight",
        type=float,
        default=BLUE_CENTER_REWARD_WEIGHT,
        help="Reward staying in the central horizontal zone.",
    )
    parser.add_argument(
        "--blue-center-radius",
        type=float,
        default=BLUE_CENTER_REWARD_RADIUS,
        help="Radius of the central-zone reward.",
    )
    parser.add_argument(
        "--blue-center-pressure-threshold",
        type=float,
        default=BLUE_CENTER_PRESSURE_THRESHOLD,
        help=(
            "Only award the central-zone reward at or below this "
            "encirclement pressure."
        ),
    )
    parser.add_argument(
        "--blue-vertical-evasion-weight",
        type=float,
        default=BLUE_VERTICAL_EVASION_WEIGHT,
        help=(
            "Per-step reward for moving vertically toward clear lidar space "
            "while closely encircled."
        ),
    )
    parser.add_argument(
        "--blue-vertical-activation-dist",
        type=float,
        default=BLUE_VERTICAL_EVASION_ACTIVATION_DIST,
        help="Nearest-pursuer distance where vertical shaping starts.",
    )
    parser.add_argument(
        "--blue-vertical-pressure-threshold",
        type=float,
        default=BLUE_VERTICAL_EVASION_PRESSURE_THRESHOLD,
        help="Minimum encirclement pressure for vertical shaping.",
    )
    parser.add_argument(
        "--blue-vertical-clearance-scale",
        type=float,
        default=BLUE_VERTICAL_EVASION_CLEARANCE_SCALE,
        help="Lidar clearance treated as full scale for vertical shaping.",
    )
    parser.add_argument(
        "--blue-vertical-safe-evasion-weight",
        type=float,
        default=BLUE_VERTICAL_SAFE_EVASION_WEIGHT,
        help=(
            "Reward safe up/down motion away from the nearest pursuer or "
            "vertical boundary while closely encircled."
        ),
    )
    parser.add_argument(
        "--blue-vertical-safe-activation-dist",
        type=float,
        default=BLUE_VERTICAL_SAFE_EVASION_ACTIVATION_DIST,
        help="Nearest-pursuer distance where safe vertical shaping starts.",
    )
    parser.add_argument(
        "--blue-vertical-safe-pressure-threshold",
        type=float,
        default=BLUE_VERTICAL_SAFE_EVASION_PRESSURE_THRESHOLD,
        help="Minimum encirclement pressure for safe vertical shaping.",
    )
    parser.add_argument(
        "--blue-vertical-boundary-penalty",
        type=float,
        default=BLUE_VERTICAL_BOUNDARY_PENALTY_WEIGHT,
        help="Per-step penalty for dwelling near the ceiling or floor.",
    )
    parser.add_argument(
        "--blue-vertical-boundary-danger-dist",
        type=float,
        default=BLUE_VERTICAL_BOUNDARY_DANGER_DIST,
        help="Vertical distance from a boundary treated as dangerous.",
    )
    parser.add_argument(
        "--blue-vertical-red-bias-dist",
        type=float,
        default=BLUE_VERTICAL_RED_BIAS_DIST,
        help=(
            "Dead band before rewarding motion away from the nearest "
            "pursuer's vertical position."
        ),
    )
    parser.add_argument(
        "--blue-breakout-weight",
        type=float,
        default=BLUE_EMERGENCY_BREAKOUT_WEIGHT,
        help=(
            "Per-step reward for increasing separation through a visible "
            "horizontal opening under high pressure."
        ),
    )
    parser.add_argument(
        "--blue-breakout-activation-dist",
        type=float,
        default=BLUE_EMERGENCY_BREAKOUT_ACTIVATION_DIST,
        help="Nearest-pursuer distance that arms emergency breakout.",
    )
    parser.add_argument(
        "--blue-breakout-pressure-threshold",
        type=float,
        default=BLUE_EMERGENCY_BREAKOUT_PRESSURE_THRESHOLD,
        help="Minimum encirclement pressure for emergency breakout.",
    )
    parser.add_argument(
        "--blue-breakout-clearance-scale",
        type=float,
        default=BLUE_EMERGENCY_BREAKOUT_CLEARANCE_SCALE,
        help="Horizontal opening width treated as full scale.",
    )
    parser.add_argument(
        "--blue-breakout-event-bonus",
        type=float,
        default=BLUE_EMERGENCY_BREAKOUT_EVENT_BONUS,
        help="One-shot reward for crossing out of the contact envelope.",
    )
    parser.add_argument(
        "--blue-breakout-event-dist",
        type=float,
        default=BLUE_EMERGENCY_BREAKOUT_EVENT_DIST,
        help="Nearest-pursuer distance that completes a breakout event.",
    )
    parser.add_argument(
        "--encircle-ray-penalty",
        type=float,
        default=ENCIRCLE_RAY_PENALTY,
        help=(
            "Per-step encirclement-pressure penalty. Set to 0 to isolate "
            "the open-direction rewards."
        ),
    )
    args = parser.parse_args()
    if args.learning_rate is not None and args.learning_rate <= 0.0:
        raise ValueError("--learning-rate must be positive")
    if args.sims <= 0:
        raise ValueError("--sims must be positive")
    if args.target_kl is not None and args.target_kl <= 0.0:
        raise ValueError("--target-kl must be positive")
    if args.n_epochs <= 0:
        raise ValueError("--n-epochs must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.expand_policy_hidden < 0:
        raise ValueError("--expand-policy-hidden must be non-negative")
    if args.expand_policy_hidden > 0 and not args.load_model:
        raise ValueError(
            "--expand-policy-hidden requires --load-model"
        )
    if (
        args.initial_log_std is not None
        and not np.isfinite(args.initial_log_std)
    ):
        raise ValueError("--initial-log-std must be finite")
    if args.log_std_min >= args.log_std_max:
        raise ValueError("--log-std-min must be smaller than --log-std-max")
    if not 0.0 < args.rule_speed_ratio <= 1.0:
        raise ValueError("--rule-speed-ratio must be in (0, 1]")
    if not 0.0 < args.fixed_speed_ratio <= 1.0:
        raise ValueError("--fixed-speed-ratio must be in (0, 1]")
    if not 0.0 <= args.pressure_prob <= 1.0:
        raise ValueError("--pressure-prob must be in [0, 1]")
    if not 0.0 <= args.corner_prob <= 1.0:
        raise ValueError("--corner-prob must be in [0, 1]")
    if not 0.0 <= args.post_hit_prob <= 1.0:
        raise ValueError("--post-hit-prob must be in [0, 1]")
    if (
        args.special_obstacle_reduction is not None
        and not 0 <= args.special_obstacle_reduction <= MAX_OBSTACLES
    ):
        raise ValueError(
            "--special-obstacle-reduction must be in "
            f"[0, {MAX_OBSTACLES}]"
        )
    if (
        args.pressure_prob
        + args.post_hit_prob
        + args.corner_prob
        > 1.0 + 1e-9
    ):
        raise ValueError(
            "--pressure-prob + --post-hit-prob + --corner-prob "
            "must not exceed 1"
        )
    if not 0.0 <= args.checkpoint_min_overall <= 1.0:
        raise ValueError("--checkpoint-min-overall must be in [0, 1]")
    if not 0.0 <= args.checkpoint_min_fixed <= 1.0:
        raise ValueError("--checkpoint-min-fixed must be in [0, 1]")
    train_learning_rate = (
        args.learning_rate
        if args.learning_rate is not None
        else LEARNING_RATE
    )
    train_target_kl = (
        args.target_kl
        if args.target_kl is not None
        else TARGET_KL
    )
    if args.teacher_epochs <= 0:
        raise ValueError("--teacher-epochs must be positive")
    if args.teacher_batch_size <= 0:
        raise ValueError("--teacher-batch-size must be positive")
    if args.teacher_lr <= 0.0:
        raise ValueError("--teacher-lr must be positive")
    if args.teacher_weight < 0.0:
        raise ValueError("--teacher-weight must be non-negative")
    if args.teacher_action_loss_weight < 0.0:
        raise ValueError(
            "--teacher-action-loss-weight must be non-negative"
        )
    if args.teacher_norm_loss_weight < 0.0:
        raise ValueError(
            "--teacher-norm-loss-weight must be non-negative"
        )
    if args.teacher_interval <= 0:
        raise ValueError("--teacher-interval must be positive")
    if args.teacher_min_samples <= 0:
        raise ValueError("--teacher-min-samples must be positive")
    if args.teacher_pretrain_steps < 0:
        raise ValueError("--teacher-pretrain-steps must be non-negative")
    if args.teacher_success_episodes <= 0:
        raise ValueError("--teacher-success-episodes must be positive")
    if args.teacher_pretrain_epochs <= 0:
        raise ValueError("--teacher-pretrain-epochs must be positive")
    if not 1 <= args.teacher_pretrain_min_epochs <= (
        args.teacher_pretrain_epochs
    ):
        raise ValueError(
            "--teacher-pretrain-min-epochs must be between 1 and "
            "--teacher-pretrain-epochs"
        )
    if args.teacher_pretrain_lr <= 0.0:
        raise ValueError("--teacher-pretrain-lr must be positive")
    if args.teacher_pretrain_target_mse <= 0.0:
        raise ValueError(
            "--teacher-pretrain-target-mse must be positive"
        )
    if args.teacher_pretrain_target_action_mse <= 0.0:
        raise ValueError(
            "--teacher-pretrain-target-action-mse must be positive"
        )
    if args.teacher_pretrain_target_norm_mse <= 0.0:
        raise ValueError(
            "--teacher-pretrain-target-norm-mse must be positive"
        )
    if (
        args.teacher_pretrain_source in ("hybrid", "student")
        and args.teacher_pretrain_steps <= 0
    ):
        raise ValueError(
            "hybrid/student teacher pretraining requires "
            "--teacher-pretrain-steps > 0"
        )
    if args.teacher_pretrain_dagger_rounds < 0:
        raise ValueError(
            "--teacher-pretrain-dagger-rounds must be non-negative"
        )
    if args.teacher_dagger_noise_std < 0.0:
        raise ValueError(
            "--teacher-dagger-noise-std must be non-negative"
        )
    if args.teacher_intervention_distance <= 0.0:
        raise ValueError(
            "--teacher-intervention-distance must be positive"
        )
    if not 0.0 <= args.teacher_intervention_pressure <= 1.0:
        raise ValueError(
            "--teacher-intervention-pressure must be in [0, 1]"
        )
    if args.teacher_intervention_wall_clearance < 0.0:
        raise ValueError(
            "--teacher-intervention-wall-clearance must be non-negative"
        )
    if (
        args.teacher_safety_intervention
        and not args.teacher_strict_labels
    ):
        raise ValueError(
            "--teacher-safety-intervention requires "
            "--teacher-strict-labels so takeover labels come from the "
            "teacher rather than retaining the student action"
        )
    if args.blue_open_direction_weight < 0.0:
        raise ValueError(
            "--blue-open-direction-weight must be non-negative"
        )
    if args.blue_open_direction_penalty_weight < 0.0:
        raise ValueError(
            "--blue-open-direction-penalty-weight must be non-negative"
        )
    if args.blue_open_progress_weight < 0.0:
        raise ValueError(
            "--blue-open-progress-weight must be non-negative"
        )
    if args.blue_open_progress_scale <= 0.0:
        raise ValueError("--blue-open-progress-scale must be positive")
    if not 0.0 <= args.blue_open_direction_pressure_threshold < 1.0:
        raise ValueError(
            "--blue-open-direction-pressure-threshold must be in [0, 1)"
        )
    if not 0.0 <= args.blue_open_min_clearance < 1.0:
        raise ValueError(
            "--blue-open-min-clearance must be in [0, 1)"
        )
    if args.blue_center_reward_weight < 0.0:
        raise ValueError(
            "--blue-center-reward-weight must be non-negative"
        )
    if args.blue_center_radius <= 0.0:
        raise ValueError("--blue-center-radius must be positive")
    if not 0.0 <= args.blue_center_pressure_threshold <= 1.0:
        raise ValueError(
            "--blue-center-pressure-threshold must be in [0, 1]"
        )
    if args.blue_vertical_evasion_weight < 0.0:
        raise ValueError(
            "--blue-vertical-evasion-weight must be non-negative"
        )
    if args.blue_vertical_activation_dist <= EMERGENCY_THRESHOLD:
        raise ValueError(
            "--blue-vertical-activation-dist must be greater than "
            "EMERGENCY_THRESHOLD"
        )
    if not 0.0 <= args.blue_vertical_pressure_threshold < 1.0:
        raise ValueError(
            "--blue-vertical-pressure-threshold must be in [0, 1)"
        )
    if args.blue_vertical_clearance_scale <= 0.0:
        raise ValueError(
            "--blue-vertical-clearance-scale must be positive"
        )
    if args.blue_vertical_safe_evasion_weight < 0.0:
        raise ValueError(
            "--blue-vertical-safe-evasion-weight must be non-negative"
        )
    if (
        args.blue_vertical_safe_activation_dist
        <= EMERGENCY_THRESHOLD
    ):
        raise ValueError(
            "--blue-vertical-safe-activation-dist must be greater than "
            "EMERGENCY_THRESHOLD"
        )
    if not 0.0 <= args.blue_vertical_safe_pressure_threshold < 1.0:
        raise ValueError(
            "--blue-vertical-safe-pressure-threshold must be in [0, 1)"
        )
    if args.blue_vertical_boundary_penalty < 0.0:
        raise ValueError(
            "--blue-vertical-boundary-penalty must be non-negative"
        )
    if args.blue_vertical_boundary_danger_dist <= 0.0:
        raise ValueError(
            "--blue-vertical-boundary-danger-dist must be positive"
        )
    if args.blue_vertical_red_bias_dist <= 0.0:
        raise ValueError(
            "--blue-vertical-red-bias-dist must be positive"
        )
    if args.blue_breakout_weight < 0.0:
        raise ValueError("--blue-breakout-weight must be non-negative")
    if args.blue_breakout_activation_dist <= 0.0:
        raise ValueError(
            "--blue-breakout-activation-dist must be positive"
        )
    if not 0.0 <= args.blue_breakout_pressure_threshold < 1.0:
        raise ValueError(
            "--blue-breakout-pressure-threshold must be in [0, 1)"
        )
    if args.blue_breakout_clearance_scale <= 0.0:
        raise ValueError(
            "--blue-breakout-clearance-scale must be positive"
        )
    if args.blue_breakout_event_bonus < 0.0:
        raise ValueError(
            "--blue-breakout-event-bonus must be non-negative"
        )
    if args.blue_breakout_event_dist <= args.blue_breakout_activation_dist:
        raise ValueError(
            "--blue-breakout-event-dist must be greater than "
            "--blue-breakout-activation-dist"
        )
    if args.encircle_ray_penalty < 0.0:
        raise ValueError("--encircle-ray-penalty must be non-negative")
    if (
        args.teacher_pretrain_dagger_rounds > 0
        and args.teacher_pretrain_source not in ("hybrid", "student")
    ):
        raise ValueError(
            "DAgger pretraining rounds require "
            "--teacher-pretrain-source hybrid or student"
        )
    teacher_pretrain_requested = (
        args.teacher_pretrain_steps > 0
        or args.teacher_pretrain_source in ("success", "hybrid")
    )
    if teacher_pretrain_requested and not args.teacher_bc:
        raise ValueError("Teacher pretraining requires --teacher-bc")
    policy_probabilities = np.array(
        [
            args.mappo_prob,
            args.rule_prob,
            args.random_prob,
            args.fixed_prob,
        ],
        dtype=np.float64,
    )
    if np.any(policy_probabilities < 0.0) or policy_probabilities.sum() <= 0.0:
        raise ValueError(
            "Pursuer policy probabilities must be non-negative and sum > 0"
        )

    FORCE_RED_POLICY_MODE = (
        None if args.red_policy == "mixed" else args.red_policy
    )
    if FORCE_RED_POLICY_MODE is not None:
        policy_probabilities = np.array(
            [
                float(mode == FORCE_RED_POLICY_MODE)
                for mode in RED_POLICY_MODES
            ],
            dtype=np.float64,
        )
    OUTPUT_TAG = args.output_tag
    NUM_SIMS = args.sims
    LOAD_MODEL_NAME = args.load_model
    LOAD_VECNORM_NAME = args.load_vecnorm
    TEACHER_ACTION_LOSS_WEIGHT = args.teacher_action_loss_weight
    TEACHER_ACTION_NORM_LOSS_WEIGHT = args.teacher_norm_loss_weight
    RULE_PURSUER_SPEED_RATIO = args.rule_speed_ratio
    FIXED_PURSUER_SPEED_RATIO = args.fixed_speed_ratio
    PRESSURE_TRAIN_PROB = args.pressure_prob
    POST_HIT_TRAIN_PROB = args.post_hit_prob
    CORNER_TRAIN_PROB = args.corner_prob
    ENCIRCLE_RAY_PENALTY = args.encircle_ray_penalty
    CHECKPOINT_MIN_OVERALL_RATE = args.checkpoint_min_overall
    CHECKPOINT_POLICY_MIN_RATES = {
        **CHECKPOINT_POLICY_MIN_RATES,
        "mappo": args.checkpoint_min_mappo,
        "rule": args.checkpoint_min_rule,
        "fixed": args.checkpoint_min_fixed,
    }
    BLUE_OPEN_DIRECTION_WEIGHT = args.blue_open_direction_weight
    BLUE_OPEN_DIRECTION_PENALTY_WEIGHT = (
        args.blue_open_direction_penalty_weight
    )
    BLUE_OPEN_DIRECTION_PROGRESS_WEIGHT = (
        args.blue_open_progress_weight
    )
    BLUE_OPEN_DIRECTION_PROGRESS_SCALE = (
        args.blue_open_progress_scale
    )
    BLUE_OPEN_DIRECTION_MIN_CLEARANCE = args.blue_open_min_clearance
    BLUE_OPEN_DIRECTION_PRESSURE_THRESHOLD = (
        args.blue_open_direction_pressure_threshold
    )
    BLUE_CENTER_REWARD_WEIGHT = args.blue_center_reward_weight
    BLUE_CENTER_REWARD_RADIUS = args.blue_center_radius
    BLUE_CENTER_PRESSURE_THRESHOLD = (
        args.blue_center_pressure_threshold
    )
    BLUE_VERTICAL_EVASION_WEIGHT = (
        args.blue_vertical_evasion_weight
    )
    BLUE_VERTICAL_EVASION_ACTIVATION_DIST = (
        args.blue_vertical_activation_dist
    )
    BLUE_VERTICAL_EVASION_PRESSURE_THRESHOLD = (
        args.blue_vertical_pressure_threshold
    )
    BLUE_VERTICAL_EVASION_CLEARANCE_SCALE = (
        args.blue_vertical_clearance_scale
    )
    BLUE_VERTICAL_SAFE_EVASION_WEIGHT = (
        args.blue_vertical_safe_evasion_weight
    )
    BLUE_VERTICAL_SAFE_EVASION_ACTIVATION_DIST = (
        args.blue_vertical_safe_activation_dist
    )
    BLUE_VERTICAL_SAFE_EVASION_PRESSURE_THRESHOLD = (
        args.blue_vertical_safe_pressure_threshold
    )
    BLUE_VERTICAL_BOUNDARY_PENALTY_WEIGHT = (
        args.blue_vertical_boundary_penalty
    )
    BLUE_VERTICAL_BOUNDARY_DANGER_DIST = (
        args.blue_vertical_boundary_danger_dist
    )
    BLUE_VERTICAL_RED_BIAS_DIST = args.blue_vertical_red_bias_dist
    BLUE_EMERGENCY_BREAKOUT_WEIGHT = args.blue_breakout_weight
    BLUE_EMERGENCY_BREAKOUT_ACTIVATION_DIST = (
        args.blue_breakout_activation_dist
    )
    BLUE_EMERGENCY_BREAKOUT_PRESSURE_THRESHOLD = (
        args.blue_breakout_pressure_threshold
    )
    BLUE_EMERGENCY_BREAKOUT_CLEARANCE_SCALE = (
        args.blue_breakout_clearance_scale
    )
    BLUE_EMERGENCY_BREAKOUT_EVENT_BONUS = (
        args.blue_breakout_event_bonus
    )
    BLUE_EMERGENCY_BREAKOUT_EVENT_DIST = (
        args.blue_breakout_event_dist
    )
    probability_sum = float(policy_probabilities.sum())
    RED_POLICY_MAPPO_PROB = float(args.mappo_prob / probability_sum)
    RED_POLICY_RULE_PROB = float(args.rule_prob / probability_sum)
    RED_POLICY_RANDOM_PROB = float(args.random_prob / probability_sum)
    RED_POLICY_FIXED_PROB = float(args.fixed_prob / probability_sum)

    print(f"🚀 逃逸模型训练启动 (Sims: {NUM_SIMS}) [{OUTPUT_TAG}]")
    print(
        f"   从 {args.load_model or LOAD_TAG} 加载，"
        f"起始阶段 {args.start_stage}"
    )
    print(f"   阶段序列: {STAGE_SEQUENCE}")
    print(
        f"   红球策略池: MAPPO={RED_POLICY_MAPPO_PROB:.1f}, "
        f"规则={RED_POLICY_RULE_PROB:.1f}, "
        f"随机={RED_POLICY_RANDOM_PROB:.1f}, "
        f"固定={RED_POLICY_FIXED_PROB:.1f}, "
        f"分层={args.stratified_policies}"
    )
    print(
        f"   规则追击速度={RULE_PURSUER_SPEED_RATIO:.2f}x, "
        f"固定追击速度={FIXED_PURSUER_SPEED_RATIO:.2f}x"
    )
    print(
        f"   固定追击教师 DAgger: enabled={args.teacher_bc}, "
        f"epochs={args.teacher_epochs}, lr={args.teacher_lr}, "
        f"weight={args.teacher_weight}, "
        f"interval={args.teacher_interval}, "
        f"min_samples={args.teacher_min_samples}"
    )
    print(
        f"   教师独立预热: steps={args.teacher_pretrain_steps}, "
        f"source={args.teacher_pretrain_source}, "
        f"action_reuse={TEACHER_ACTION_REUSE_STEPS}, "
        f"dagger_cache="
        f"{not args.teacher_dagger_disable_action_cache}, "
        f"strict_labels={args.teacher_strict_labels}, "
        f"all_state_labels={args.teacher_label_all_states}, "
        f"dagger_rounds={args.teacher_pretrain_dagger_rounds}, "
        f"success_episodes={args.teacher_success_episodes}, "
        f"safety_intervention={args.teacher_safety_intervention}, "
        f"intervention=({args.teacher_intervention_distance}, "
        f"{args.teacher_intervention_pressure}, "
        f"{args.teacher_intervention_wall_clearance}), "
        f"epochs={args.teacher_pretrain_epochs}, "
        f"min_epochs={args.teacher_pretrain_min_epochs}, "
        f"lr={args.teacher_pretrain_lr}, "
        f"target=({args.teacher_pretrain_target_mse}, "
        f"{args.teacher_pretrain_target_action_mse}, "
        f"{args.teacher_pretrain_target_norm_mse}), "
        f"action_weight={args.teacher_action_loss_weight}, "
        f"norm_weight={args.teacher_norm_loss_weight}"
    )
    print(f"   观测维度: {BLUE_TOTAL_OBS_DIM}")
    print(f"   墙角专项训练: prob={CORNER_TRAIN_PROB}, "
          f"wall_clear={CORNER_TRAIN_WALL_CLEARANCE}, "
          f"red_dist={CORNER_TRAIN_RED_DIST}, "
          f"spread={CORNER_TRAIN_RED_ANGLE_SPREAD}°±{CORNER_TRAIN_RED_ANGLE_JITTER}°, "
          f"obs_reduction={CORNER_TRAIN_OBS_REDUCTION}, "
          f"z_jitter={CORNER_TRAIN_RED_Z_JITTER}")
    print(
        f"   场景模式: train={args.train_scenario_mode}, "
        f"eval={args.eval_scenario_mode}, "
        f"red_spawn={args.red_spawn_distribution}, "
        f"special_obs_reduction={args.special_obstacle_reduction}"
    )
    print(
        f"   混合起点: pressure={PRESSURE_TRAIN_PROB:.2f}, "
        f"post_hit={POST_HIT_TRAIN_PROB:.2f}, "
        f"corner={CORNER_TRAIN_PROB:.2f}"
    )
    print(
        f"   新奖励项: open_direction={BLUE_OPEN_DIRECTION_WEIGHT:.3f}, "
        f"open_penalty={BLUE_OPEN_DIRECTION_PENALTY_WEIGHT:.3f}, "
        f"open_progress={BLUE_OPEN_DIRECTION_PROGRESS_WEIGHT:.3f}, "
        f"center={BLUE_CENTER_REWARD_WEIGHT:.3f}, "
        f"vertical={BLUE_VERTICAL_EVASION_WEIGHT:.3f}, "
        f"vertical_dist={BLUE_VERTICAL_EVASION_ACTIVATION_DIST:.2f}, "
        f"vertical_pressure="
        f"{BLUE_VERTICAL_EVASION_PRESSURE_THRESHOLD:.2f}, "
        f"vertical_safe={BLUE_VERTICAL_SAFE_EVASION_WEIGHT:.3f}, "
        f"vertical_safe_dist="
        f"{BLUE_VERTICAL_SAFE_EVASION_ACTIVATION_DIST:.2f}, "
        f"vertical_safe_pressure="
        f"{BLUE_VERTICAL_SAFE_EVASION_PRESSURE_THRESHOLD:.2f}, "
        f"vertical_boundary="
        f"{BLUE_VERTICAL_BOUNDARY_PENALTY_WEIGHT:.3f}, "
        f"vertical_boundary_dist="
        f"{BLUE_VERTICAL_BOUNDARY_DANGER_DIST:.2f}, "
        f"vertical_red_bias={BLUE_VERTICAL_RED_BIAS_DIST:.2f}, "
        f"breakout={BLUE_EMERGENCY_BREAKOUT_WEIGHT:.3f}, "
        f"breakout_event={BLUE_EMERGENCY_BREAKOUT_EVENT_BONUS:.3f}, "
        f"breakout_dist="
        f"{BLUE_EMERGENCY_BREAKOUT_ACTIVATION_DIST:.2f}, "
        f"breakout_event_dist="
        f"{BLUE_EMERGENCY_BREAKOUT_EVENT_DIST:.2f}, "
        f"center_radius={BLUE_CENTER_REWARD_RADIUS:.2f}, "
        f"center_pressure={BLUE_CENTER_PRESSURE_THRESHOLD:.2f}, "
        f"open_pressure={BLUE_OPEN_DIRECTION_PRESSURE_THRESHOLD:.2f}, "
        f"open_clearance_scale={BLUE_OPEN_DIRECTION_MIN_CLEARANCE:.2f}, "
        f"open_progress_scale={BLUE_OPEN_DIRECTION_PROGRESS_SCALE:.2f}, "
        f"encircle_penalty={ENCIRCLE_RAY_PENALTY:.2f}"
    )
    print(f"   晋级判定: 用 non_corner_sr（不污染）")
    print(f"   EVAL_EPISODES: {args.eval_episodes}")
    print(f"   连续达标要求: {TARGET_CONSECUTIVE_EVALS} 次")

    load_zip, load_pkl, actual_tag = check_load_available(
        args.load_model,
        LOAD_VECNORM_NAME,
        allow_fallback=args.load_model is None,
    )

    red_model = None
    red_vec_norm = None
    red_model_path = None
    red_vecnorm_path = None
    if args.red_model and args.red_vecnorm:
        red_model_path, red_vecnorm_path = resolve_red_model_paths(
            args.red_model,
            args.red_vecnorm,
        )
        if (
            not os.path.exists(red_model_path + ".zip")
            and args.red_model == RED_MODEL_NAME
            and RED_FALLBACK_MODEL_NAME
        ):
            red_model_path, red_vecnorm_path = resolve_red_model_paths(
                RED_FALLBACK_MODEL_NAME,
                RED_FALLBACK_VECNORM_NAME,
            )
    if red_model_path and os.path.exists(red_model_path + ".zip"):
        try:
            red_model = PPO.load(red_model_path, device="cpu")
            print(f"✅ 追击模型加载成功: {red_model_path}")
        except Exception as e:
            print(f"⚠️ 追击模型加载失败: {e}")
            red_model = None
        if red_model is not None:
            if os.path.exists(red_vecnorm_path):
                try:
                    class _DummyVecEnv:
                        def __init__(self):
                            self.observation_space = spaces.Box(
                                low=-np.inf,
                                high=np.inf,
                                shape=(RED_TOTAL_OBS_DIM,),
                                dtype=np.float32,
                            )
                            self.action_space = spaces.Box(
                                low=-1.0,
                                high=1.0,
                                shape=(3,),
                                dtype=np.float32,
                            )
                            self.num_envs = 1
                            self.render_mode = None

                    red_vec_norm = VecNormalize.load(red_vecnorm_path, _DummyVecEnv())
                    red_vec_norm.training = False
                    red_vec_norm.norm_reward = False
                except Exception as e:
                    print(f"⚠️ 归一化加载失败: {e}")
                    print(f"⚠️ 禁用追击模型")
                    red_model = None
                    red_vec_norm = None
            else:
                print(f"⚠️ 未找到追击归一化，禁用追击模型")
                red_model = None
                red_vec_norm = None

    if load_zip is not None:
        print(f"\n📦 从 {actual_tag} 继续训练")
        training_env = VecNormalize.load(
            load_pkl,
            ThreadedEscapeVecEnv(
                num_sims=NUM_SIMS,
                seed_base=1000,
                red_model=red_model,
                red_vec_norm=red_vec_norm,
                stratified_policies=args.stratified_policies,
                policy_cycle_steps=100,
                collect_teacher_data=args.teacher_bc,
                scenario_mode=args.train_scenario_mode,
                red_spawn_distribution=args.red_spawn_distribution,
                special_obstacle_reduction=(
                    args.special_obstacle_reduction
                ),
                teacher_strict_labels=args.teacher_strict_labels,
                teacher_label_all_states=args.teacher_label_all_states,
            ),
        )
        training_env.training = True
        training_env.norm_obs = True
        training_env.norm_reward = False
        if args.reset_lidar_normalization:
            training_env.obs_rms.mean[
                BLUE_LIDAR_START:BLUE_LIDAR_END
            ] = 0.5
            training_env.obs_rms.var[
                BLUE_LIDAR_START:BLUE_LIDAR_END
            ] = 0.08
            print(
                "   🔧 已重置蓝球 lidar 归一化切片: "
                f"[{BLUE_LIDAR_START}, {BLUE_LIDAR_END}), "
                "mean=0.5, var=0.08"
            )

        model = TeacherGuidedPPO.load(
            load_zip,
            env=training_env,
            device="cpu",
            teacher_bc_enabled=args.teacher_bc,
            teacher_bc_epochs=args.teacher_epochs,
            teacher_bc_batch_size=args.teacher_batch_size,
            teacher_bc_lr=args.teacher_lr,
            teacher_bc_weight=args.teacher_weight,
            teacher_bc_interval=args.teacher_interval,
            teacher_bc_min_samples=args.teacher_min_samples,
            teacher_bc_buffer_max_samples=(
                TEACHER_BC_BUFFER_MAX_SAMPLES
            ),
            log_std_min=args.log_std_min,
            log_std_max=args.log_std_max,
        )
        model.learning_rate = train_learning_rate
        model.lr_schedule = get_schedule_fn(train_learning_rate)
        model.clip_range = get_schedule_fn(CLIP_RANGE)
        model.target_kl = train_target_kl
        model.n_epochs = args.n_epochs
        model.batch_size = args.batch_size
        model.n_steps = 4096
        model.ent_coef = ENTROPY_COEF_INIT
        model.reset_action_log_std(args.initial_log_std)
        if args.expand_policy_hidden > 0:
            expand_policy_hidden_layers(
                model,
                args.expand_policy_hidden,
            )
        for pg in model.policy.optimizer.param_groups:
            pg["lr"] = train_learning_rate

        eval_env = VecNormalize.load(
            load_pkl,
            ThreadedEscapeVecEnv(
                num_sims=NUM_SIMS,
                seed_base=26_210,
                red_model=red_model,
                red_vec_norm=red_vec_norm,
                stratified_policies=args.stratified_policies,
                policy_cycle_steps=max(1, args.eval_episodes),
                scenario_mode=args.eval_scenario_mode,
                red_spawn_distribution=args.red_spawn_distribution,
                special_obstacle_reduction=(
                    args.special_obstacle_reduction
                ),
                teacher_strict_labels=args.teacher_strict_labels,
                teacher_label_all_states=args.teacher_label_all_states,
            ),
        )
        eval_env.training = False
        eval_env.norm_reward = False
        eval_env.obs_rms = training_env.obs_rms
        eval_env.ret_rms = training_env.ret_rms
    else:
        print(f"\n🚀 从零初始化")
        training_env = VecNormalize(
            ThreadedEscapeVecEnv(
                num_sims=NUM_SIMS,
                seed_base=1000,
                red_model=red_model,
                red_vec_norm=red_vec_norm,
                stratified_policies=args.stratified_policies,
                policy_cycle_steps=100,
                collect_teacher_data=args.teacher_bc,
                scenario_mode=args.train_scenario_mode,
                red_spawn_distribution=args.red_spawn_distribution,
                special_obstacle_reduction=(
                    args.special_obstacle_reduction
                ),
                teacher_strict_labels=args.teacher_strict_labels,
                teacher_label_all_states=args.teacher_label_all_states,
            ),
            training=True,
            norm_obs=True,
            norm_reward=False,
        )
        eval_env = VecNormalize(
            ThreadedEscapeVecEnv(
                num_sims=NUM_SIMS,
                seed_base=26_210,
                red_model=red_model,
                red_vec_norm=red_vec_norm,
                stratified_policies=args.stratified_policies,
                policy_cycle_steps=max(1, args.eval_episodes),
                scenario_mode=args.eval_scenario_mode,
                red_spawn_distribution=args.red_spawn_distribution,
                special_obstacle_reduction=(
                    args.special_obstacle_reduction
                ),
                teacher_strict_labels=args.teacher_strict_labels,
                teacher_label_all_states=args.teacher_label_all_states,
            ),
            training=False,
            norm_obs=True,
            norm_reward=False,
        )
        eval_env.obs_rms = training_env.obs_rms
        eval_env.ret_rms = training_env.ret_rms
        model = TeacherGuidedPPO(
            "MlpPolicy",
            training_env,
            learning_rate=train_learning_rate,
            n_steps=4096,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=0.995,
            gae_lambda=0.95,
            clip_range=get_schedule_fn(CLIP_RANGE),
            target_kl=train_target_kl,
            ent_coef=ENTROPY_COEF_INIT,
            vf_coef=0.5,
            max_grad_norm=0.5,
            verbose=0,
            device="cpu",
            teacher_bc_enabled=args.teacher_bc,
            teacher_bc_epochs=args.teacher_epochs,
            teacher_bc_batch_size=args.teacher_batch_size,
            teacher_bc_lr=args.teacher_lr,
            teacher_bc_weight=args.teacher_weight,
            teacher_bc_interval=args.teacher_interval,
            teacher_bc_min_samples=args.teacher_min_samples,
            teacher_bc_buffer_max_samples=(
                TEACHER_BC_BUFFER_MAX_SAMPLES
            ),
            log_std_min=args.log_std_min,
            log_std_max=args.log_std_max,
        )
        if args.initial_log_std is not None:
            model.reset_action_log_std(args.initial_log_std)

    callback = EscapeRefineCallback(
        eval_env=eval_env,
        eval_episodes=args.eval_episodes,
        eval_freq_timesteps=args.eval_freq,
    )
    callback.current_stage = args.start_stage
    training_env.venv.set_curriculum_stage(args.start_stage)
    eval_env.venv.set_curriculum_stage(args.start_stage)
    print(f"🚀 起始阶段: {args.start_stage}")

    if teacher_pretrain_requested:
        # Pretraining must not change the normalization checkpoint that the
        # loaded student was evaluated with.
        training_env.training = False
        if RED_POLICY_FIXED_PROB < 0.999:
            print(
                "⚠️ 教师预热会混合其他追击策略；建议 "
                "--fixed-prob 1.0 以获得稳定标签。"
            )

        def run_teacher_pretraining(observations, actions):
            model.pretrain_teacher(
                observations,
                actions,
                epochs=args.teacher_pretrain_epochs,
                learning_rate=args.teacher_pretrain_lr,
                target_mse=args.teacher_pretrain_target_mse,
                target_action_mse=(
                    args.teacher_pretrain_target_action_mse
                ),
                target_norm_mse=(
                    args.teacher_pretrain_target_norm_mse
                ),
                min_epochs=args.teacher_pretrain_min_epochs,
            )

        if args.teacher_pretrain_source == "success":
            pretrain_obs, pretrain_actions = (
                collect_successful_teacher_dataset(
                    args.start_stage,
                    args.teacher_success_episodes,
                    scenario_mode=args.train_scenario_mode,
                    red_spawn_distribution=(
                        args.red_spawn_distribution
                    ),
                    special_obstacle_reduction=(
                        args.special_obstacle_reduction
                    ),
                    disable_action_cache=(
                        args.teacher_dagger_disable_action_cache
                    ),
                )
            )
            run_teacher_pretraining(pretrain_obs, pretrain_actions)
        elif args.teacher_pretrain_source in ("hybrid", "student"):
            if args.teacher_pretrain_source == "hybrid":
                success_obs, success_actions = (
                    collect_successful_teacher_dataset(
                        args.start_stage,
                        args.teacher_success_episodes,
                        scenario_mode=args.train_scenario_mode,
                        red_spawn_distribution=(
                            args.red_spawn_distribution
                        ),
                        special_obstacle_reduction=(
                            args.special_obstacle_reduction
                        ),
                        disable_action_cache=(
                            args.teacher_dagger_disable_action_cache
                        ),
                    )
                )
            else:
                success_obs = np.empty(
                    (0, BLUE_TOTAL_OBS_DIM),
                    dtype=np.float32,
                )
                success_actions = np.empty(
                    (0, 3),
                    dtype=np.float32,
                )
            for round_index in range(
                args.teacher_pretrain_dagger_rounds + 1
            ):
                student_obs, student_actions = collect_teacher_dataset(
                    model,
                    training_env,
                    args.teacher_pretrain_steps,
                    rollout_mode=args.teacher_dagger_rollout_mode,
                    noise_std=args.teacher_dagger_noise_std,
                    disable_action_cache=(
                        args.teacher_dagger_disable_action_cache
                    ),
                    safety_intervention=(
                        args.teacher_safety_intervention
                    ),
                    intervention_distance=(
                        args.teacher_intervention_distance
                    ),
                    intervention_pressure=(
                        args.teacher_intervention_pressure
                    ),
                    intervention_wall_clearance=(
                        args.teacher_intervention_wall_clearance
                    ),
                    stage=args.start_stage,
                )
                pretrain_obs = np.concatenate(
                    [success_obs, student_obs],
                    axis=0,
                )
                pretrain_actions = np.concatenate(
                    [success_actions, student_actions],
                    axis=0,
                )
                print(
                    f"[TEACHER:hybrid] round="
                    f"{round_index + 1}/"
                    f"{args.teacher_pretrain_dagger_rounds + 1} "
                    f"success={success_obs.shape[0]} "
                    f"student={student_obs.shape[0]} "
                    f"total={pretrain_obs.shape[0]} "
                    f"rollout={args.teacher_dagger_rollout_mode}",
                    flush=True,
                )
                run_teacher_pretraining(
                    pretrain_obs,
                    pretrain_actions,
                )
                if round_index < args.teacher_pretrain_dagger_rounds:
                    round_model_path = os.path.join(
                        MODEL_DIR,
                        f"escape_{OUTPUT_TAG}_teacher_round_"
                        f"{round_index + 1}",
                    )
                    round_vecnorm_path = os.path.join(
                        MODEL_DIR,
                        f"escape_vec_normalize_{OUTPUT_TAG}_"
                        f"teacher_round_{round_index + 1}.pkl",
                    )
                    model.save(round_model_path)
                    training_env.save(round_vecnorm_path)
                    print(
                        f"💾 DAgger 轮次检查点: "
                        f"{round_model_path}.zip",
                        flush=True,
                    )
        else:
            pretrain_obs, pretrain_actions = collect_teacher_dataset(
                model,
                training_env,
                args.teacher_pretrain_steps,
                rollout_mode=args.teacher_dagger_rollout_mode,
                noise_std=args.teacher_dagger_noise_std,
                disable_action_cache=(
                    args.teacher_dagger_disable_action_cache
                ),
                safety_intervention=args.teacher_safety_intervention,
                intervention_distance=(
                    args.teacher_intervention_distance
                ),
                intervention_pressure=(
                    args.teacher_intervention_pressure
                ),
                intervention_wall_clearance=(
                    args.teacher_intervention_wall_clearance
                ),
                stage=args.start_stage,
            )
            run_teacher_pretraining(pretrain_obs, pretrain_actions)
        pretrain_model_path = os.path.join(
            MODEL_DIR,
            f"escape_{OUTPUT_TAG}_teacher_pretrain",
        )
        pretrain_vecnorm_path = os.path.join(
            MODEL_DIR,
            f"escape_vec_normalize_{OUTPUT_TAG}_teacher_pretrain.pkl",
        )
        model.save(pretrain_model_path)
        training_env.save(pretrain_vecnorm_path)
        print(
            f"💾 教师预热检查点: {pretrain_model_path}.zip",
            flush=True,
        )
        if args.teacher_pretrain_only:
            training_env.close()
            eval_env.close()
            print("✅ 教师预热完成，跳过 PPO")
            return
        training_env.training = True

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callback,
            reset_num_timesteps=False,
        )
    except KeyboardInterrupt:
        print("\n🛑 训练中断")
    finally:
        model.save(os.path.join(MODEL_DIR, f"escape_{OUTPUT_TAG}_last"))
        training_env.save(os.path.join(MODEL_DIR, f"escape_vec_normalize_{OUTPUT_TAG}_last.pkl"))
        training_env.close()
        eval_env.close()
        print("✅ 训练结束")


if __name__ == "__main__":
    main()
