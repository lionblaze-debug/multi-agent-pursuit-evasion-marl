import argparse
import importlib.util
import itertools
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple
from concurrent.futures import ThreadPoolExecutor
import threading

import gymnasium as gym
import mujoco
import numpy as np
import torch as th
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

import escape_policies

# ============================================================
# 1. PATHS AND FIXED INTERFACE
# ============================================================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(ROOT_DIR)
MODEL_DIR = os.path.join(ROOT_DIR, "model")
GRAPH_DIR = os.path.join(ROOT_DIR, "graph")
ESCAPE_MODEL_DIRS = (
    MODEL_DIR,
)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)

NUM_SIMS = 8
DECIMATION_STEPS = 5

MAX_OBSTACLES = 12
NUM_AGENTS = 3
MAX_STEPS = 1200
RED_SPEED_LIMIT = 2.0

# Blue uses a stage-specific fraction of the red speed.  Giving the evader a
# permanent 10% speed advantage made repeated contacts impossible after a hit.
BLUE_SPEED_LIMIT = RED_SPEED_LIMIT

AGENT_RADIUS = 0.35
LIDAR_MAX_RANGE = 10.0

LIDAR_RAYS = 64
BLUE_TRACK_MEMORY_STEPS = 100
LOCAL_DIM = (
    3
    + 3 * (NUM_AGENTS - 1)
    + 2
    + 1
    + LIDAR_RAYS
    + 1
    + 3
    + 3
    + 1
    + 1
)
GLOBAL_DIM = 0
TOTAL_OBS_DIM = LOCAL_DIM

WALL_INNER_CENTER_LIMIT = 10.0 - 0.5 - AGENT_RADIUS
CEILING_CENTER_LIMIT = 5.5 - 0.1 - AGENT_RADIUS
FLOOR_CENTER_LIMIT = AGENT_RADIUS

# Continue from the strongest Stage 35 policy and optimize the generalist
# policy pool without overwriting the previous checkpoint.
START_STAGE = 9
LOAD_MODEL_NAME = None
LOAD_VECNORM_NAME = None
OUTPUT_TAG = "code3_lidar_pursuit_v1"
TOTAL_TIMESTEPS = 2_000_000

# Prefer the current rule-pool escaper. Legacy checkpoints remain available by
# passing --escape-model/--escape-vecnorm explicitly.
ESCAPE_MODEL_NAME = None
ESCAPE_VECNORM_NAME = None
ESCAPE_TOTAL_OBS_DIM = 0
FORCE_BLUE_POLICY_MODE = None
BLUE_POLICY_FIXED_PROB = 0.55
BLUE_POLICY_ESCAPE_PROB = 0.0
BLUE_POLICY_RULE_PROB = 0.45
BLUE_POLICY_MODES = ("fixed", "escape", "rule")
USE_STRATIFIED_POLICIES = True

# Pursuer fine-tuning uses the exact Stage 9 escape environment.
ALIGNED_ESCAPE_STAGE = 9
ALIGNED_ESCAPE_FIXED_PROB = 0.55
ALIGNED_ESCAPE_RULE_PROB = 0.45
ALIGNED_SURROUND_BINS = 16
ALIGNED_SURROUND_RADIUS = 4.0
ALIGNED_SURROUND_PROGRESS_COEF = 2.0
ALIGNED_SURROUND_HOLD_REWARD = 0.04
ALIGNED_DIST_FAR_COEF = 2.0
ALIGNED_DIST_NEAR_COEF = 4.0
ALIGNED_HIT_REWARD = 8.0
ALIGNED_CAPTURE_REWARD = 40.0
ALIGNED_TIME_PENALTY = 0.01
ALIGNED_ACTION_DIFF_PENALTY = 0.03


def _load_escape_training_module():
    path = os.path.join(PROJECT_DIR, "code3", "train.py")
    spec = importlib.util.spec_from_file_location(
        "code3_escape_train",
        path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load escape environment from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# The baseline reaches the blue agent but cannot convert repeated contacts.
# Start some fixed-escaper episodes in a three-pursuer close ring, with one
# attacker already touching. HP=66 trains contacts two and three; HP=32
# trains the finishing contact after an invulnerability window.
SCENARIO_MODES = ("mixed", "normal", "close_contact")
CLOSE_CONTACT_TRAIN_PROB = 0.55
CLOSE_CONTACT_RED_RING = (0.66, 1.15, 1.65)
CLOSE_CONTACT_ANGLE_JITTER = np.deg2rad(12.0)
CLOSE_CONTACT_FINISH_INVULN_STEPS = (12, 28)
CLOSE_CONTACT_BLUE_HP = (100.0, 66.0, 32.0)
CLOSE_CONTACT_BLUE_HP_PROBS = (0.25, 0.45, 0.30)
CORNER_TRAIN_PROB = 0.25
CORNER_WALL_CLEARANCE = (0.35, 0.70)
CORNER_RED_DIST = (0.95, 1.65)
CORNER_RED_ANGLE_SPREAD = np.deg2rad(60.0)
CORNER_RED_ANGLE_JITTER = np.deg2rad(6.0)

# DAgger-style expert labels produced only for fixed-escaper training
# episodes. The learner still generates all rollout states; the rule teacher
# only supplies action targets for an auxiliary behavior-cloning update.
TEACHER_BC_ENABLED = True
TEACHER_BC_EPOCHS = 8
TEACHER_BC_BATCH_SIZE = 1024
TEACHER_BC_LR = 2.5e-4
TEACHER_BC_WEIGHT = 1.0
TEACHER_PURSUER_SPEED_RATIO = 1.0


class StratifiedPolicySampler:
    """Thread-safe, quota-balanced policy scheduler.

    Each full cycle contains the exact largest-remainder allocation, while
    spreading modes evenly instead of producing long contiguous blocks.
    """

    def __init__(
        self,
        modes: Sequence[str],
        probabilities: Sequence[float],
        cycle_steps: int,
        seed: int = 0,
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

    def next(self) -> str:
        with self._lock:
            mode = self.cycle[self._cursor]
            self._cursor = (self._cursor + 1) % len(self.cycle)
            self.counts[mode] += 1
            return mode


def build_policy_sampler(
    modes: Sequence[str],
    probabilities: Sequence[float],
    cycle_steps: int,
    seed: int,
    escape_model_available: bool,
) -> Optional[StratifiedPolicySampler]:
    active_modes = []
    active_probs = []
    for mode, prob in zip(modes, probabilities):
        if mode == "escape" and not escape_model_available:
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

# ============================================================
# 2. TRAINING SETTINGS
# ============================================================
LEARNING_RATE = 1.0e-4
ENTROPY_COEF_INIT = 0.01
ENTROPY_COEF_MIN = 0.003
ENTROPY_DECAY_STEPS = 2_000_000
CLIP_RANGE = 0.20
TARGET_KL = 0.03
PPO_EPOCHS = 4
N_STEPS = 1024
BATCH_SIZE = 1024
PPO_LOG_STD_MIN = -2.0
PPO_LOG_STD_MAX = 0.5
GAMMA = 0.995
GAE_LAMBDA = 0.95

EVAL_FREQ_TIMESTEPS = 100_000
EVAL_EPISODES = 32
EVAL_SEED_BASE = 26_210
TARGET_SUCCESS_RATE = 0.50
TARGET_CONSECUTIVE_EVALS = 1
FINAL_CONSECUTIVE_EVALS = 2
POLICY_TARGET_RATES = {
    "fixed": 0.70,
    "escape": 0.45,
    "rule": 0.60,
}
CHECKPOINT_MIN_OVERALL_RATE = 0.65
CHECKPOINT_POLICY_MIN_RATES = {
    "fixed": 0.65,
    "escape": 0.40,
    "rule": 0.55,
}

# ============================================================
# 3. SAFETY, HP & MECHANISMS
# ============================================================
SAFETY_WARN_CLEARANCE = 1.00
SAFETY_CONTACT_CLEARANCE = 0.12
SAFETY_INFLUENCE_RANGE = 0.4

AGENT_MAX_HP = 100.0
HP_LOSS_BASE = 2.0
HP_LOSS_IMPACT_SCALE = 18.0

# A fatal collision is bad, but it must not dominate the sparse capture signal.
DEATH_PENALTY = 20.0

# 狂暴机制效果为 0（与逃逸环境一致）
FRENZY_START_DIST = 2.5
FRENZY_FULL_DIST = 0.8
FRENZY_MAX_REDUCTION = 0.0
FRENZY_MAX_ARMOR = 0.0

CAPTURE_BASE_REWARD = 0.0
CAPTURE_URGENCY_BONUS_MAX = 0.0

# 蓝球 HP 机制（与逃逸环境一致）
BLUE_MAX_HP = 100.0
# Match the escape environment: three contacts capture the blue agent.
BLUE_DAMAGE_PER_HIT = 34.0
BLUE_INVULN_STEPS = 30

# Keep contact pairs close enough that the attacker can re-pressure the target.
SEPARATION_TARGET_DIST = 0.80
SEPARATION_MARGIN = 0.03
SEPARATION_MAX_ITER = 8

# The old 30-step slowdown let a faster blue immediately break every contact.
RED_CONTACT_SLOWDOWN_RATIO = 1.0
RED_CONTACT_SLOWDOWN_STEPS = 0

# 红球互斥（与逃逸环境一致）
RED_MUTUAL_MIN_SEP_RATIO = 1.0

# ============================================================
# 4. REWARD PARAMETERS
# ============================================================
DIST_FAR_COEF = 2.0
DIST_NEAR_COEF = 4.0
DIST_PROGRESS_CLIP = 0.30
BLOCKED_DIRECT_CHASE_MULTIPLIER = 0.35
WAYPOINT_PROGRESS_COEF = 2.5
WAYPOINT_PROGRESS_CLIP = 0.12
VISIBILITY_RECOVERY_REWARD = 0.25

ESCAPE_DIRECTION_COUNT = 36
ESCAPE_LOOKAHEAD = 4.5
ESCAPE_OPEN_THRESHOLD = 0.45
OBSTACLE_MIN_OPEN_WEIGHT = 0.35
COVERAGE_ANGLE_SIGMA = np.deg2rad(52.0)
COVERAGE_POTENTIAL_COEF = 3.0
COVERAGE_REWARD_CLIP = 0.05

COLLAPSE_ARC_START = np.deg2rad(150.0)
COLLAPSE_ARC_FULL = np.deg2rad(285.0)
COLLAPSE_MAX_PENALTY = 0.15
COLLAPSE_MIN_VISIBLE_AGENTS = 2
COLLAPSE_MIN_OPEN_FRACTION = 0.35

SUPPORT_TARGET_MIN_SEPARATION = np.deg2rad(55.0)
SUPPORT_PROGRESS_COEF = 2.0
SUPPORT_REWARD_CLIP = 0.03

ATTACK_SOFTMAX_TEMPERATURE = 0.35
ATTACK_EXTRA_PROGRESS_COEF = 3.0
ATTACK_READY_COVERAGE = 0.43
ATTACK_READY_OPEN_FRACTION = 0.48
ATTACK_NO_PROGRESS_EPS = 0.025
ATTACK_NO_PROGRESS_GRACE = 30
ATTACK_NO_PROGRESS_STEP = 0.006
ATTACK_NO_PROGRESS_MAX = 0.25

TIME_PENALTY = 0.015
WAYPOINT_MARGIN = 0.90
WAYPOINT_REACHED_DISTANCE = 0.50
WAYPOINT_REPLAN_STEPS = 14
WAYPOINT_PROGRESS_EPS = 0.015
WAYPOINT_PATH_SAMPLES = 10

SURROUND_RAY_COUNT = 32
SURROUND_RAY_MAX_DIST = 1.8
SURROUND_COVERAGE_ANGLE = np.deg2rad(25.0)
SURROUND_EFFECTIVE_DIST = 3.0
SURROUND_DISTANCE_DECAY = 2.0
SURROUND_REWARD_COEF = 1.50
SURROUND_PROGRESS_CLIP = 0.20
SURROUND_HOLD_THRESHOLD = 0.45
SURROUND_HOLD_REWARD = 0.08
SURROUND_CHASE_ROLE_COEF = 0.8
SURROUND_SUPPORT_ROLE_CHASE_COEF = 1.5
SURROUND_SURROUND_COEF = 1.0
SURROUND_VISIBLE_MAX_DIST = 6.0

FINAL_COORDINATION_REWARD = 0.20
FINAL_COORDINATION_MIN_HITS = 2

OBSTACLE_PENALTY_COEF = 4.0
OBSTACLE_DETOUR_REWARD_COEF = 0.30
CHASE_BLOCKED_MULTIPLIER = 0.3

PROXIMITY_RANGE = 2.0
PROXIMITY_COEF_CLOSEST = 0.10
PROXIMITY_COEF_OTHER = 0.05
STALL_PENALTY = 0.10
STALL_SPEED_THRESHOLD = 0.4

# 撞击/捕获奖励
BLUE_HIT_REWARD = 15.0
BLUE_CAPTURE_REWARD = 250.0
# The third hit is the observed failure point. Increase credit as the chase
# progresses without changing the capture condition.
BLUE_HIT_REWARD_MULTIPLIERS = (1.0, 2.0, 3.0)
CAPTURE_PROGRESS_REWARD = 0.05


def blue_hit_reward_multiplier(hits_landed):
    hit_index = min(
        max(int(hits_landed), 1),
        len(BLUE_HIT_REWARD_MULTIPLIERS),
    ) - 1
    return BLUE_HIT_REWARD_MULTIPLIERS[hit_index]


def fixed_rule_recontact_reward(
    distance,
    invuln_counter,
    steps_since_hit,
):
    """Return dense re-pressure shaping for the fixed-flee matchup."""
    if steps_since_hit < 0 or distance >= FIXED_RULE_RECONTACT_RADIUS:
        return 0.0
    proximity = 1.0 - float(distance) / FIXED_RULE_RECONTACT_RADIUS
    reward = FIXED_RULE_RECONTACT_REWARD * proximity * proximity
    if (
        invuln_counter > 0
        and invuln_counter <= FIXED_RULE_FINAL_PRESSURE_STEPS
    ):
        reward -= FIXED_RULE_FINAL_PRESSURE_PENALTY * proximity
    return float(reward)


def surround_open_reward(
    previous_degree,
    current_degree,
    visible_agents,
    closest_distance,
    hits_landed,
):
    """Reward closing the radar-weighted escape corridor as a team."""
    if (
        visible_agents < 2
        or closest_distance > SURROUND_EFFECTIVE_DIST
    ):
        return 0.0

    current_degree = float(np.clip(current_degree, 0.0, 1.0))
    if previous_degree is None:
        delta = 0.0
    else:
        previous_degree = float(np.clip(previous_degree, 0.0, 1.0))
        delta = float(
            np.clip(
                current_degree - previous_degree,
                -SURROUND_PROGRESS_CLIP,
                SURROUND_PROGRESS_CLIP,
            )
        )

    reward = SURROUND_REWARD_COEF * delta
    if current_degree > SURROUND_HOLD_THRESHOLD:
        hold = (
            (current_degree - SURROUND_HOLD_THRESHOLD)
            / (1.0 - SURROUND_HOLD_THRESHOLD)
        )
        reward += SURROUND_HOLD_REWARD * hold

    if hits_landed >= FINAL_COORDINATION_MIN_HITS:
        reward += FINAL_COORDINATION_REWARD * current_degree
    return float(reward)


# Dense pressure signal only after a hit. This teaches the closest pursuer to
# stay in re-contact range while the 30-step hit cooldown expires.
POST_HIT_PRESSURE_RADIUS = 1.35
POST_HIT_PRESSURE_REWARD = 0.12
POST_HIT_OVERDUE_STEPS = 36
POST_HIT_OVERDUE_PENALTY = 0.04
POST_HIT_OVERDUE_MAX = 0.80

# Fixed flee keeps all three pursuers in contact range while the hit cooldown
# expires. Reward re-pressure throughout that window so the final contact is
# not represented only by a sparse hit signal.
FIXED_RULE_RECONTACT_RADIUS = 1.10
FIXED_RULE_RECONTACT_REWARD = 0.50
FIXED_RULE_FINAL_PRESSURE_STEPS = 8
FIXED_RULE_FINAL_PRESSURE_PENALTY = 0.60

ACTION_DIFF_PENALTY = 0.03

WALL_HIT_REWARD_PENALTY_BASE = 2.0
WALL_HIT_REWARD_PENALTY_IMPACT = 1.0

# ============================================================
# 5. MUJOCO MODEL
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
    <mujoco model="stage21_ultra7_master">
        <option timestep="0.02" gravity="0 0 -9.81"/>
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

class CurriculumManager:
    def __init__(self):
        self.stage, self.max_stage = START_STAGE, 35

    def get_stage_config(self):
        # (blue_moving, obstacles, min_start_dist, capture_radius,
        #  blue_speed_ratio, escape_probability)
        configs = {
            21: (True, 3, 5.5, 1.55, 0.45, 0.00),
            22: (True, 4, 5.2, 1.50, 0.50, 0.00),
            23: (True, 4, 5.0, 1.48, 0.55, 0.00),
            24: (True, 5, 4.8, 1.45, 0.60, 0.00),
            25: (True, 5, 4.6, 1.42, 0.65, 0.00),
            26: (True, 6, 4.5, 1.38, 0.70, 0.00),
            27: (True, 6, 4.4, 1.35, 0.75, 0.15),
            28: (True, 7, 4.2, 1.32, 0.80, 0.20),
            29: (True, 7, 4.1, 1.28, 0.85, 0.25),
            30: (True, 8, 4.0, 1.25, 0.88, 0.30),
            31: (True, 8, 3.9, 1.22, 0.90, 0.35),
            32: (True, 8, 3.8, 1.20, 0.92, 0.40),
            33: (True, 8, 3.7, 1.17, 0.94, 0.45),
            34: (True, 8, 3.6, 1.14, 0.97, 0.50),
            35: (True, 8, 3.5, 1.10, 1.00, 0.50),
        }
        return configs.get(self.stage, configs[self.max_stage])

# ============================================================
# 6. 逃逸模型的 Dummy VecEnv
# ============================================================
class _EscapeDummyVecEnv:
    def __init__(self, obs_dim):
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(obs_dim,), dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(3,), dtype=np.float32,
        )
        self.num_envs = 1
        self.render_mode = None

# ============================================================
# 7. MASTER ENVIRONMENT
# ============================================================
class MultiChaseMasterEnv:
    def __init__(self, seed: Optional[int] = None,
                 escape_model=None, escape_vec_norm=None,
                 escape_model_lock=None, policy_sampler=None,
                 scenario_mode: str = "mixed"):
        if scenario_mode not in SCENARIO_MODES:
            raise ValueError(
                f"scenario_mode must be one of {SCENARIO_MODES}"
            )
        self.xml = generate_base_xml()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.curriculum = CurriculumManager()
        self.rng = np.random.default_rng(seed)

        self.escape_model = escape_model
        self.escape_vec_norm = escape_vec_norm
        self.escape_model_lock = (
            escape_model_lock if escape_model_lock is not None else threading.Lock()
        )
        self.policy_sampler = policy_sampler
        self.scenario_mode = scenario_mode

        self.red_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"red_{i}") for i in range(NUM_AGENTS)]
        self.blue_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "blue")
        self.obs_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obs_{i}") for i in range(MAX_OBSTACLES)]
        self.red_geom_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"red_geom_{i}") for i in range(NUM_AGENTS)]
        self.blue_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "blue_geom")
        self.obs_geom_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"obs_geom_{i}") for i in range(MAX_OBSTACLES)]
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.wall_geom_ids = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in ("wall_n", "wall_s", "wall_e", "wall_w")}
        self.ceiling_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ceiling")

        self.lidar_directions = self._build_lidar_directions()
        self.escape_angles = np.linspace(0.0, 2.0 * np.pi, ESCAPE_DIRECTION_COUNT, endpoint=False)

        self.cached_metrics = None
        self.cached_attack_weights = np.zeros(NUM_AGENTS)
        self.cached_support_targets = {}
        self.cached_old_wp_distances = [None] * NUM_AGENTS
        self.cached_coverage_reward = 0.0
        self.cached_collapse_penalty = 0.0
        self.prev_actions = np.zeros((NUM_AGENTS, 3), dtype=np.float64)

        self.agent_hp = np.full(NUM_AGENTS, AGENT_MAX_HP, dtype=np.float64)
        self.agent_dead = np.zeros(NUM_AGENTS, dtype=bool)

        self.blue_hp = BLUE_MAX_HP
        self.blue_invuln_counter = 0
        self.red_contact_slowdown = np.zeros(NUM_AGENTS, dtype=np.int32)
        self.blue_policy_mode = "fixed"

        self.active_obstacles = []
        self.step_count = 0
        self.prev_dist = np.zeros(NUM_AGENTS, dtype=np.float64)
        self.prev_coverage_score = 0.0
        self.ever_in_capture_zone = [False] * NUM_AGENTS
        self.contact_steps = np.zeros(NUM_AGENTS, dtype=np.int32)
        self.prev_visibility = [True] * NUM_AGENTS

        self.agent_waypoints = [None] * NUM_AGENTS
        self.agent_waypoint_obstacle = [None] * NUM_AGENTS
        self.waypoint_stall_steps = np.zeros(NUM_AGENTS, dtype=np.int32)
        self.waypoint_best_distance = np.full(NUM_AGENTS, np.inf, dtype=np.float64)

        self.attack_no_progress_steps = 0
        self.best_attack_min_dist = np.inf
        self.episode_fatal_occurred = False

        self.latest_obs = None
        self.last_teacher_obs = None
        self.last_teacher_actions = None
        self.last_teacher_mask = None

    def set_seed(self, seed: int): self.rng = np.random.default_rng(seed)

    def _linear_velocity(self, body_id: int) -> np.ndarray:
        dof_adr = self.model.jnt_dofadr[self.model.body_jntadr[body_id]]
        return self.data.qvel[dof_adr : dof_adr + 3].copy()

    def _set_linear_velocity(self, body_id: int, velocity: np.ndarray):
        dof_adr = self.model.jnt_dofadr[self.model.body_jntadr[body_id]]
        self.data.qvel[dof_adr : dof_adr + 3] = velocity

    @staticmethod
    def _build_lidar_directions() -> np.ndarray:
        z_diag, xy_diag = np.sin(np.pi / 4.0), np.cos(np.pi / 4.0)
        d = []
        for a in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False): d.append([np.cos(a), np.sin(a), 0.0])
        for a in np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False): d.append([xy_diag * np.cos(a), xy_diag * np.sin(a), z_diag])
        for a in np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False): d.append([xy_diag * np.cos(a), xy_diag * np.sin(a), -z_diag])
        return np.asarray(d, dtype=np.float64)

    def _generate_obstacles(self, num_obs: int, blue_start: np.ndarray, red_starts: List[np.ndarray]) -> None:
        obstacle_data = []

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

        cells = [(-8+i*4, -4+i*4, -6+j*4, -2+j*4) for i in range(4) for j in range(3)]
        self.rng.shuffle(cells)

        for idx, cat in enumerate(categories):
            if idx >= MAX_OBSTACLES:
                break
            body_id, geom_id = self.obs_ids[idx], self.obs_geom_ids[idx]
            sx = self.rng.uniform(0.6, 1.2)
            sy = self.rng.uniform(0.6, 1.2)

            if cat == "through":
                sz = 2.75
                z_center = 2.75
            elif cat == "hanging":
                z_min, z_max = 1.0, 5.5
                sz = (z_max - z_min) / 2.0
                z_center = (z_min + z_max) / 2.0
            elif cat == "standing":
                z_min, z_max = 0.0, 4.5
                sz = (z_max - z_min) / 2.0
                z_center = (z_min + z_max) / 2.0
            else:
                total_h = self.rng.uniform(0.8, 2.0)
                sz = total_h / 2.0
                z_center = self.rng.uniform(sz + 0.1, 5.5 - sz - 0.1)

            size = np.array([sx, sy, sz])
            self.model.geom_size[geom_id] = size

            placed = False
            for x_min, x_max, y_min, y_max in cells:
                for _ in range(30):
                    low_x, high_x = x_min + sx, x_max - sx
                    low_y, high_y = y_min + sy, y_max - sy
                    if low_x >= high_x or low_y >= high_y:
                        continue
                    pos = np.array([self.rng.uniform(low_x, high_x),
                                    self.rng.uniform(low_y, high_y),
                                    z_center])
                    if np.linalg.norm(pos[:2] - blue_start[:2]) >= 3.5 and \
                       all(np.linalg.norm(pos[:2] - rp[:2]) >= 3.5 for rp in red_starts):
                        if not any(abs(pos[0]-o["pos"][0]) < size[0]+o["size"][0]+1 and
                                   abs(pos[1]-o["pos"][1]) < size[1]+o["size"][1]+1
                                   for o in obstacle_data):
                            self.model.body_pos[body_id] = pos
                            self.model.geom_contype[geom_id] = 1
                            self.model.geom_conaffinity[geom_id] = 1
                            obstacle_data.append({
                                "index": idx,
                                "body_id": body_id,
                                "pos": pos.copy(),
                                "size": size.copy(),
                                "cat": cat,
                            })
                            placed = True
                            break
                if placed:
                    break

            if not placed:
                self.model.body_pos[body_id] = np.array([0, 0, -50.0])
                self.model.geom_contype[geom_id] = 0
                self.model.geom_conaffinity[geom_id] = 0

        for idx in range(len(categories), MAX_OBSTACLES):
            self.model.body_pos[self.obs_ids[idx]] = np.array([0, 0, -50.0])
            self.model.geom_contype[self.obs_geom_ids[idx]] = 0
            self.model.geom_conaffinity[self.obs_geom_ids[idx]] = 0

        self.active_obstacles = obstacle_data

    def _get_lidar_data(self, ego_pos: np.ndarray) -> np.ndarray:
        values = np.empty(16, dtype=np.float64)
        geomid = np.array([-1], dtype=np.int32)
        for idx, d in enumerate(self.lidar_directions):
            dist = mujoco.mj_ray(self.model, self.data, ego_pos, d, None, 1, -1, geomid)
            values[idx] = dist if 0.0 < dist < LIDAR_MAX_RANGE else LIDAR_MAX_RANGE
        return values / LIDAR_MAX_RANGE

    def _get_obs(self) -> np.ndarray:
        red_s = [np.concatenate((self.data.xpos[rid], self.data.cvel[rid][:3])) for rid in self.red_ids]
        blue_s = np.concatenate((self.data.xpos[self.blue_id], self.data.cvel[self.blue_id][:3]))
        obs_s = np.concatenate([self.data.xpos[bid] for bid in self.obs_ids])
        global_state = np.concatenate(red_s + [blue_s] + [obs_s]).astype(np.float32)

        observations, b_pos, b_vel = [], self.data.xpos[self.blue_id], self.data.cvel[self.blue_id][:3]
        for i, rid in enumerate(self.red_ids):
            e_pos, e_vel, e_quat = self.data.xpos[rid], self.data.cvel[rid][:3], self.data.xquat[rid]
            team_rel = []
            for j, oid in enumerate(self.red_ids):
                if i != j:
                    if self.agent_dead[j]: team_rel.append([0.0, 0.0, -5.0])
                    else: team_rel.append((self.data.xpos[oid] - e_pos) / 10.0)
            lidar = self._get_lidar_data(e_pos)
            qw, qx, qy, qz = e_quat
            sy, cy = 2.0*(qw*qz + qx*qy), 1.0 - 2.0*(qy*qy + qz*qz)
            norm = np.sqrt(sy**2 + cy**2) + 1e-8
            local_obs = np.concatenate([(b_pos-e_pos)/10.0, (b_vel-e_vel)/5.0, e_vel,
                                        [np.linalg.norm(b_pos-e_pos)/10.0, self.step_count/MAX_STEPS],
                                        lidar, np.concatenate(team_rel), [sy/norm, cy/norm]]).astype(np.float32)
            observations.append(np.concatenate([local_obs, global_state]))
        return np.asarray(observations, dtype=np.float32)

    def _get_escape_obs(self) -> np.ndarray:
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
            # exclude_body 避免射线打到红球自己
            red_blocked[i] = 1.0 if self._is_line_blocked(b_pos, r_pos, exclude_body=self.red_ids[i]) else 0.0
        lidar = self._get_lidar_data(b_pos)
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

    def _project_velocity_escape_compat(self, point, velocity, speed_limit):
        SAFETY_CONTACT_CLEARANCE_ESC = 0.05
        SAFETY_INFLUENCE_RANGE_ESC = 0.30
        HARD_KEEP = 0.0

        vel = np.asarray(velocity, dtype=np.float64).copy()
        surfaces = self._all_safety_surfaces(point, SAFETY_WARN_CLEARANCE)

        hard_normals = []
        soft_surfaces = []
        for surf in surfaces:
            c = float(surf["clearance"])
            n = np.asarray(surf["normal"], dtype=np.float64)
            n = n / (np.linalg.norm(n) + 1e-8)
            if c <= SAFETY_CONTACT_CLEARANCE_ESC:
                hard_normals.append((n, c))
            elif c <= SAFETY_INFLUENCE_RANGE_ESC:
                soft_surfaces.append((n, c))

        for n, _ in hard_normals:
            v_n = float(np.dot(vel, n))
            if v_n < 0.0:
                vel -= v_n * n * (1.0 - HARD_KEEP)

        for n, c in soft_surfaces:
            v_n = float(np.dot(vel, n))
            if v_n < 0.0:
                ratio = (c - SAFETY_CONTACT_CLEARANCE_ESC) / max(
                    1e-6, SAFETY_INFLUENCE_RANGE_ESC - SAFETY_CONTACT_CLEARANCE_ESC
                )
                ratio = float(np.clip(ratio, 0.0, 1.0))
                vel -= v_n * (1.0 - ratio) * n

        sp = np.linalg.norm(vel)
        if sp > speed_limit:
            vel *= speed_limit / sp
        return vel

    def _blue_escape_policy(self) -> None:
        if self.escape_model is None:
            self._blue_fixed_policy()
            return

        _, _, _, _, speed_ratio, _ = self.curriculum.get_stage_config()
        speed_limit = BLUE_SPEED_LIMIT * speed_ratio
        obs = self._get_escape_obs()
        with self.escape_model_lock:
            if self.escape_vec_norm is not None:
                norm_obs = self.escape_vec_norm.normalize_obs(obs[None, :])
            else:
                norm_obs = obs[None, :]
            action, _ = self.escape_model.predict(norm_obs, deterministic=True)
        action = np.clip(np.asarray(action).reshape(-1, 3)[0], -1.0, 1.0)

        b_pos = self.data.xpos[self.blue_id].copy()
        requested_vel = action * speed_limit
        safe_vel = self._project_velocity_escape_compat(
            b_pos, requested_vel, speed_limit
        )
        self._set_linear_velocity(self.blue_id, safe_vel)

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

    def _project_velocity_against_surfaces(self, point, velocity, contact_steps, agent_idx=None, red_positions=None):
        vel = np.asarray(velocity, dtype=np.float64).copy()
        surfaces = self._all_safety_surfaces(point, SAFETY_WARN_CLEARANCE, agent_idx, red_positions)
        for surf in surfaces:
            clearance, normal = float(surf["clearance"]), np.asarray(surf["normal"], dtype=np.float64)
            normal /= (np.linalg.norm(normal) + 1e-8)
            v_n = np.dot(vel, normal)
            if v_n < 0:
                if clearance <= SAFETY_CONTACT_CLEARANCE:
                    vel -= v_n * normal
                elif clearance <= SAFETY_INFLUENCE_RANGE:
                    ratio = (clearance - SAFETY_CONTACT_CLEARANCE) / (SAFETY_INFLUENCE_RANGE - SAFETY_CONTACT_CLEARANCE)
                    vel -= v_n * (1.0 - ratio) * normal
        speed = np.linalg.norm(vel)
        if speed > RED_SPEED_LIMIT: vel *= RED_SPEED_LIMIT / speed
        return vel

    def _classify_agent_contacts(self, agent_idx: int) -> Dict[str, float]:
        a_geom = self.red_geom_ids[agent_idx]
        res = {"env": 0.0, "red": 0.0, "max_normal_speed": 0.0}
        vel = self._linear_velocity(self.red_ids[agent_idx])
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if a_geom not in (c.geom1, c.geom2): continue
            o_geom = c.geom2 if c.geom1 == a_geom else c.geom1
            if o_geom == self.floor_geom_id or o_geom == self.blue_geom_id: continue
            if o_geom in self.red_geom_ids: res["red"] = 1.0
            else: res["env"] = 1.0
            normal = np.asarray(c.frame[:3], dtype=np.float64)
            nn = np.linalg.norm(normal)
            if nn > 1e-8: res["max_normal_speed"] = max(res["max_normal_speed"], abs(float(np.dot(vel, normal / nn))))
        return res

    # 加 exclude_body 参数，避免射线打到红球自己
    def _is_line_blocked(self, start: np.ndarray, end: np.ndarray, exclude_body: int = -1) -> bool:
        direction = end - start
        dist = np.linalg.norm(direction)
        if dist < 1e-6:
            return False
        direction = direction / dist
        geomid = np.array([-1], dtype=np.int32)
        ray_dist = mujoco.mj_ray(self.model, self.data, start, direction, None, 1, exclude_body, geomid)
        return 0.0 < ray_dist < dist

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

    def _apply_position_separation(self, contact_reds):
        blue_pos = self.data.xpos[self.blue_id].copy()

        limit = WALL_INNER_CENTER_LIMIT - SEPARATION_MARGIN
        z_min = FLOOR_CENTER_LIMIT + SEPARATION_MARGIN
        z_max = CEILING_CENTER_LIMIT - SEPARATION_MARGIN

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
                relative_velocity = self._linear_velocity(rid) - self._linear_velocity(self.blue_id)
                vn = float(np.linalg.norm(relative_velocity))
                if vn > 1e-8:
                    direction = relative_velocity / vn
                else:
                    direction = np.array([1.0, 0.0, 0.0])

            required_shift = max(0.0, SEPARATION_TARGET_DIST - dist)
            if required_shift <= 1e-8:
                continue

            new_red_pos = red_pos + direction * required_shift
            new_red_pos[0] = np.clip(new_red_pos[0], -limit, limit)
            new_red_pos[1] = np.clip(new_red_pos[1], -limit, limit)
            new_red_pos[2] = np.clip(new_red_pos[2], z_min, z_max)

            for _ in range(SEPARATION_MAX_ITER):
                in_obs, push_dir, push_dist = self._point_in_obstacle(new_red_pos)
                if not in_obs:
                    break
                push_dist = max(float(push_dist), SEPARATION_MARGIN)
                new_red_pos = new_red_pos + push_dir * push_dist
                new_red_pos[0] = np.clip(new_red_pos[0], -limit, limit)
                new_red_pos[1] = np.clip(new_red_pos[1], -limit, limit)
                new_red_pos[2] = np.clip(new_red_pos[2], z_min, z_max)

            adr = self.model.jnt_qposadr[self.model.body_jntadr[rid]]
            self.data.qpos[adr:adr + 3] = new_red_pos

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
                i, j = alive_idxs[a], alive_idxs[b]
                ri, rj = self.red_ids[i], self.red_ids[j]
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

    def _compute_surround_info(self, blue_pos: np.ndarray, blue_vel: np.ndarray):
        angles = np.linspace(0, 2*np.pi, SURROUND_RAY_COUNT, endpoint=False)
        dirs = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1)
        vel_2d = blue_vel[:2]
        speed = np.linalg.norm(vel_2d)
        if speed < 0.1:
            vel_weights = np.ones(SURROUND_RAY_COUNT)
        else:
            vel_unit = vel_2d / speed
            cos_angles = dirs[:, :2] @ vel_unit
            vel_weights = np.maximum(0.0, cos_angles)
            vel_weights = 0.2 + 0.8 * vel_weights
        open_weights = np.ones(SURROUND_RAY_COUNT)
        for idx in range(SURROUND_RAY_COUNT):
            dir_vec = dirs[idx]
            geomid = np.array([-1], dtype=np.int32)
            ray_dist = mujoco.mj_ray(self.model, self.data, blue_pos, dir_vec, None, 1, -1, geomid)
            if ray_dist < 0 or ray_dist > SURROUND_RAY_MAX_DIST:
                open_weights[idx] = 1.0
            else:
                open_weights[idx] = min(1.0, ray_dist / SURROUND_RAY_MAX_DIST)
        weights = vel_weights * open_weights
        weights = weights / (np.sum(weights) + 1e-8)
        return dirs, weights

    def _corner_start(self):
        corner_signs = np.array(
            [(1, 1), (1, -1), (-1, 1), (-1, -1)],
            dtype=np.float64,
        )
        sx, sy = corner_signs[int(self.rng.integers(0, 4))]
        wall_clear_x = self.rng.uniform(*CORNER_WALL_CLEARANCE)
        wall_clear_y = self.rng.uniform(*CORNER_WALL_CLEARANCE)
        blue_start = np.array(
            [
                sx * (WALL_INNER_CENTER_LIMIT - wall_clear_x),
                sy * (WALL_INNER_CENTER_LIMIT - wall_clear_y),
                self.rng.uniform(0.8, 1.3),
            ],
            dtype=np.float64,
        )

        escape_angle = np.arctan2(-sy, -sx)
        angles = (
            escape_angle
            + np.array((-1.0, 0.0, 1.0)) * CORNER_RED_ANGLE_SPREAD
            + self.rng.uniform(
                -CORNER_RED_ANGLE_JITTER,
                CORNER_RED_ANGLE_JITTER,
                size=NUM_AGENTS,
            )
        )
        distances = self.rng.uniform(
            *CORNER_RED_DIST,
            size=NUM_AGENTS,
        )
        red_starts = []
        for angle, distance in zip(angles, distances):
            red_pos = blue_start + np.array(
                [distance * np.cos(angle), distance * np.sin(angle), 0.0]
            )
            red_pos[:2] = np.clip(red_pos[:2], -8.5, 8.5)
            red_pos[2] = float(
                np.clip(
                    blue_start[2] + self.rng.uniform(-0.12, 0.12),
                    0.5,
                    3.0,
                )
            )
            red_starts.append(red_pos)
        return blue_start, red_starts

    def reset(self) -> np.ndarray:
        self.step_count = 0
        self.prev_dist[:] = 0.0
        self.prev_actions[:] = 0.0
        self.agent_hp[:] = AGENT_MAX_HP
        self.agent_dead[:] = False
        self.contact_steps[:] = 0
        self.episode_fatal_occurred = False
        self.ever_in_capture_zone = [False] * NUM_AGENTS
        self.is_close_contact_episode = False
        self.is_corner_episode = False

        self.blue_hp = BLUE_MAX_HP
        self.blue_invuln_counter = 0
        self.red_contact_slowdown[:] = 0
        self.steps_since_hit = -1
        self.prev_surround_degree = None

        self.blue_policy_mode = self._select_blue_policy_mode()

        mujoco.mj_resetData(self.model, self.data)
        _, num_obs, min_dist, _, _, _ = self.curriculum.get_stage_config()
        use_corner = False
        if self.scenario_mode == "normal":
            use_close_contact = False
        elif self.scenario_mode == "close_contact":
            use_close_contact = self.blue_policy_mode == "fixed"
        else:
            scenario_roll = float(self.rng.random())
            use_corner = bool(
                self.blue_policy_mode == "fixed"
                and scenario_roll < CORNER_TRAIN_PROB
            )
            use_close_contact = bool(
                self.blue_policy_mode == "fixed"
                and not use_corner
                and scenario_roll
                < CORNER_TRAIN_PROB + CLOSE_CONTACT_TRAIN_PROB
            )
        self.is_close_contact_episode = bool(use_close_contact)
        self.is_corner_episode = bool(use_corner)

        if use_close_contact:
            b_start = self.rng.uniform([-6.5, -6.5, 0.7], [6.5, 6.5, 2.4])
            self.blue_hp = float(
                self.rng.choice(
                    CLOSE_CONTACT_BLUE_HP,
                    p=CLOSE_CONTACT_BLUE_HP_PROBS,
                )
            )
            if self.blue_hp >= BLUE_MAX_HP:
                self.blue_invuln_counter = 0
            elif self.blue_hp > BLUE_DAMAGE_PER_HIT:
                self.blue_invuln_counter = 0
            else:
                self.blue_invuln_counter = int(
                    self.rng.integers(*CLOSE_CONTACT_FINISH_INVULN_STEPS)
                )

            base_angle = self.rng.uniform(0.0, 2.0 * np.pi)
            r_starts = []
            for ring_index, distance in enumerate(CLOSE_CONTACT_RED_RING):
                angle = (
                    base_angle
                    + ring_index * 2.0 * np.pi / NUM_AGENTS
                    + self.rng.uniform(
                        -CLOSE_CONTACT_ANGLE_JITTER,
                        CLOSE_CONTACT_ANGLE_JITTER,
                    )
                )
                pos = b_start + np.array(
                    [distance * np.cos(angle), distance * np.sin(angle), 0.0]
                )
                pos[:2] = np.clip(pos[:2], -8.0, 8.0)
                pos[2] = np.clip(
                    b_start[2] + self.rng.uniform(-0.08, 0.08),
                    0.5,
                    3.0,
                )
                r_starts.append(pos)
        elif use_corner:
            b_start, r_starts = self._corner_start()
        else:
            b_start = self.rng.uniform([-7, -7, 0.5], [7, 7, 3])
            r_starts = []
            for _ in self.red_ids:
                while True:
                    pos = self.rng.uniform([-8, -8, 0.5], [8, 8, 3])
                    if np.linalg.norm(pos - b_start) > min_dist:
                        r_starts.append(pos)
                        break

        blue_adr = self.model.jnt_qposadr[
            self.model.body_jntadr[self.blue_id]
        ]
        self.data.qpos[blue_adr : blue_adr + 3] = b_start
        for rid, pos in zip(self.red_ids, r_starts):
            red_adr = self.model.jnt_qposadr[
                self.model.body_jntadr[rid]
            ]
            self.data.qpos[red_adr : red_adr + 3] = pos

        self._generate_obstacles(num_obs, b_start, r_starts)
        mujoco.mj_forward(self.model, self.data)
        self._apply_red_mutual_repulsion()
        mujoco.mj_forward(self.model, self.data)
        self.prev_dist[:] = [
            np.linalg.norm(self.data.xpos[rid] - self.data.xpos[self.blue_id])
            for rid in self.red_ids
        ]
        self.latest_obs = self._get_obs()
        self.last_teacher_obs = None
        self.last_teacher_actions = None
        self.last_teacher_mask = None
        return self.latest_obs

    def _blue_fixed_policy(self) -> None:
        blue_moving, _, _, _, b_ratio, _ = self.curriculum.get_stage_config()
        if not blue_moving: return
        b_pos = self.data.xpos[self.blue_id]
        esc = np.zeros(3)
        for i, rid in enumerate(self.red_ids):
            if not self.agent_dead[i]:
                v = b_pos - self.data.xpos[rid]
                esc += v / (np.linalg.norm(v) + 1e-6)
        for i, lim in enumerate([8.0, 8.0, 4.5, 0.8]):
            if i < 2: esc[i] += 1.5 if b_pos[i] < -lim else (-1.5 if b_pos[i] > lim else 0)
            else: esc[2] += 1.5 if b_pos[2] < 0.8 else (-1.5 if b_pos[2] > 4.5 else 0)
        self._set_linear_velocity(self.blue_id, (esc / (np.linalg.norm(esc) + 1e-6)) * BLUE_SPEED_LIMIT * b_ratio)

    def _select_blue_policy_mode(self) -> str:
        if FORCE_BLUE_POLICY_MODE in BLUE_POLICY_MODES:
            if (
                FORCE_BLUE_POLICY_MODE != "escape"
                or self.escape_model is not None
            ):
                return FORCE_BLUE_POLICY_MODE

        if self.policy_sampler is not None:
            return self.policy_sampler.next()

        modes = list(BLUE_POLICY_MODES)
        probabilities = np.array(
            [
                BLUE_POLICY_FIXED_PROB,
                (
                    BLUE_POLICY_ESCAPE_PROB
                    if self.escape_model is not None
                    else 0.0
                ),
                BLUE_POLICY_RULE_PROB,
            ],
            dtype=np.float64,
        )
        probabilities /= np.sum(probabilities)
        return str(self.rng.choice(modes, p=probabilities))

    def _blue_rule_policy(self) -> None:
        blue_moving, _, _, _, b_ratio, _ = self.curriculum.get_stage_config()
        if not blue_moving:
            return

        b_pos = self.data.xpos[self.blue_id].copy()
        alive_red_positions = [
            self.data.xpos[rid].copy()
            for i, rid in enumerate(self.red_ids)
            if not self.agent_dead[i]
        ]
        if alive_red_positions:
            threat_centroid = np.mean(alive_red_positions, axis=0)
            escape_dir = b_pos - threat_centroid
        else:
            escape_dir = np.zeros(3)

        norm = np.linalg.norm(escape_dir)
        if norm > 1e-8:
            escape_dir /= norm
        else:
            escape_dir = np.array([1.0, 0.0, 0.0])

        for surface in self._all_safety_surfaces(b_pos, threshold=1.5):
            clearance = float(surface["clearance"])
            if clearance >= 0.8 or surface["type"] not in ("wall", "obstacle"):
                continue
            normal = np.asarray(surface["normal"], dtype=np.float64)
            normal /= np.linalg.norm(normal) + 1e-8
            escape_dir += normal * (0.8 - clearance) * 2.0

        norm = np.linalg.norm(escape_dir)
        if norm > 1e-8:
            escape_dir /= norm
        else:
            escape_dir = np.array([1.0, 0.0, 0.0])

        speed_limit = BLUE_SPEED_LIMIT * b_ratio
        safe_vel = self._project_velocity_escape_compat(
            b_pos,
            escape_dir * speed_limit,
            speed_limit,
        )
        self._set_linear_velocity(self.blue_id, safe_vel)

    def _rule_l1_chase(self, red_pos, blue_pos):
        delta = blue_pos - red_pos
        distance = np.linalg.norm(delta)
        if distance <= 1e-6:
            return np.zeros(3)
        return (delta / distance) * RED_SPEED_LIMIT

    def _rule_l2_avoid(self, red_idx, proposed_vel):
        red_pos = self.data.xpos[self.red_ids[red_idx]]
        speed = np.linalg.norm(proposed_vel)
        if speed < 1e-6:
            return proposed_vel
        direction = proposed_vel / speed
        geomid = np.array([-1], dtype=np.int32)
        ray_dist = mujoco.mj_ray(
            self.model,
            self.data,
            red_pos,
            direction,
            None,
            1,
            -1,
            geomid,
        )
        if 0 < ray_dist < 1.5:
            surfaces = self._all_safety_surfaces(
                red_pos,
                threshold=1.5,
                agent_idx=red_idx,
            )
            if surfaces:
                nearest = min(
                    surfaces,
                    key=lambda surface: surface["clearance"],
                )
                normal = np.asarray(nearest["normal"], dtype=np.float64)
                normal /= np.linalg.norm(normal) + 1e-8
                tangent = np.cross(normal, np.array([0.0, 0.0, 1.0]))
                tangent_norm = np.linalg.norm(tangent)
                if tangent_norm > 1e-6:
                    tangent /= tangent_norm
                    if np.dot(tangent, direction) < 0:
                        tangent = -tangent
                    proposed_vel = (
                        proposed_vel
                        + tangent
                        * (1.5 - ray_dist)
                        * RED_SPEED_LIMIT
                        * 0.5
                    )
        return proposed_vel

    def _rule_l3_predictive(
        self,
        red_pos,
        blue_pos,
        blue_vel,
        lookahead=0.5,
    ):
        distance = np.linalg.norm(blue_pos - red_pos)
        if distance < 0.1:
            return np.zeros(3)
        time_to_target = distance / RED_SPEED_LIMIT
        predicted = blue_pos + blue_vel * time_to_target * lookahead
        delta = predicted - red_pos
        norm = np.linalg.norm(delta)
        return (
            (delta / norm) * RED_SPEED_LIMIT
            if norm > 1e-6
            else np.zeros(3)
        )

    def _compute_teacher_actions(self, stage):
        """Return the L4 rule-pursuer action normalized to the policy range."""
        blue_pos = self.data.xpos[self.blue_id].copy()
        blue_vel = self._linear_velocity(self.blue_id)
        red_positions = [
            self.data.xpos[red_id].copy()
            for red_id in self.red_ids
        ]
        alive = [
            idx for idx in range(NUM_AGENTS)
            if not self.agent_dead[idx]
        ]
        velocities = np.zeros((NUM_AGENTS, 3), dtype=np.float64)
        if not alive:
            return velocities

        use_predictive_chase = stage >= 4
        ordered = sorted(
            (
                (idx, np.linalg.norm(red_positions[idx] - blue_pos))
                for idx in alive
            ),
            key=lambda item: item[1],
        )
        closest_idx = ordered[0][0]
        support_indices = [item[0] for item in ordered[1:]]

        for idx in alive:
            if idx == closest_idx:
                if use_predictive_chase:
                    velocity = self._rule_l3_predictive(
                        red_positions[idx],
                        blue_pos,
                        blue_vel,
                    )
                else:
                    velocity = self._rule_l1_chase(
                        red_positions[idx],
                        blue_pos,
                    )
            else:
                blue_speed = np.linalg.norm(blue_vel)
                if blue_speed > 0.5:
                    forward = blue_vel / blue_speed
                else:
                    forward = np.array([1.0, 0.0, 0.0])
                left = np.array([-forward[1], forward[0], 0.0])
                side = (
                    1.0
                    if support_indices.index(idx) % 2 == 0
                    else -1.0
                )
                target = blue_pos + side * left * 1.5 + forward * 1.0
                delta = target - red_positions[idx]
                distance = np.linalg.norm(delta)
                if distance > 1e-6:
                    velocity = (delta / distance) * RED_SPEED_LIMIT
                else:
                    velocity = self._rule_l1_chase(
                        red_positions[idx],
                        blue_pos,
                    )

            velocity = self._rule_l2_avoid(idx, velocity)
            velocity *= TEACHER_PURSUER_SPEED_RATIO
            velocities[idx] = velocity / RED_SPEED_LIMIT

        return np.clip(velocities, -1.0, 1.0).astype(np.float32)

    def step(self, actions):
        if self.blue_policy_mode == "fixed" and self.latest_obs is not None:
            self.last_teacher_obs = self.latest_obs.copy()
            self.last_teacher_actions = self._compute_teacher_actions(
                self.curriculum.stage
            )
            self.last_teacher_mask = (~self.agent_dead).astype(np.float32)
        else:
            self.last_teacher_obs = None
            self.last_teacher_actions = None
            self.last_teacher_mask = None

        self.step_count += 1
        if self.steps_since_hit >= 0:
            self.steps_since_hit += 1
        b_before = self.data.xpos[self.blue_id].copy()
        r_before = [self.data.xpos[rid].copy() for rid in self.red_ids]

        self.red_contact_slowdown = np.maximum(self.red_contact_slowdown - 1, 0)
        if self.blue_invuln_counter > 0:
            self.blue_invuln_counter -= 1

        for i, rid in enumerate(self.red_ids):
            if self.agent_dead[i]:
                self._set_linear_velocity(rid, np.zeros(3))
                continue
            req = np.clip(actions[i], -1.0, 1.0) * RED_SPEED_LIMIT
            if b_before[2] > self.data.xpos[rid][2] + 0.5:
                req[2] = max(req[2], 1.0)
            safe_vel = self._project_velocity_against_surfaces(
                self.data.xpos[rid], req, int(self.contact_steps[i]),
                agent_idx=i, red_positions=r_before
            )
            if self.red_contact_slowdown[i] > 0:
                cap = RED_SPEED_LIMIT * RED_CONTACT_SLOWDOWN_RATIO
                vn = np.linalg.norm(safe_vel)
                if vn > cap:
                    safe_vel = safe_vel * (cap / vn)
            self._set_linear_velocity(rid, safe_vel)

        if self.blue_policy_mode == "escape":
            self._blue_escape_policy()
        elif self.blue_policy_mode == "rule":
            self._blue_rule_policy()
        else:
            self._blue_fixed_policy()

        mujoco.mj_step(self.model, self.data)
        # Keep the curriculum's speed ratios as hard limits after integration.
        # Gravity can otherwise push the instantaneous 3-D speed above the
        # velocity requested by either policy.
        for i, rid in enumerate(self.red_ids):
            if not self.agent_dead[i]:
                self._clamp_body_speed(rid, RED_SPEED_LIMIT)
        self._clamp_body_speed(self.blue_id, BLUE_SPEED_LIMIT)

        hit_this_step = False
        hit_agent_idx = -1
        contact_reds = self._check_blue_red_contact()

        if contact_reds:
            self._apply_position_separation(contact_reds)
            for rid_idx in contact_reds:
                self.red_contact_slowdown[rid_idx] = RED_CONTACT_SLOWDOWN_STEPS
            if self.blue_invuln_counter <= 0:
                self.blue_hp -= BLUE_DAMAGE_PER_HIT
                self.blue_invuln_counter = BLUE_INVULN_STEPS
                hit_this_step = True
                hit_agent_idx = contact_reds[0]
                self.steps_since_hit = 0

        self._apply_red_mutual_repulsion()

        obs = self._get_obs()
        _, _, _, cap_rad, _, _ = self.curriculum.get_stage_config()
        b_pos = self.data.xpos[self.blue_id].copy()
        b_vel = self.data.cvel[self.blue_id][:3].copy()
        r_pos = [self.data.xpos[rid].copy() for rid in self.red_ids]

        dirs, dir_weights = self._compute_surround_info(b_pos, b_vel)

        red_visible = []
        red_dist_to_blue = []
        for i in range(NUM_AGENTS):
            if self.agent_dead[i]:
                red_visible.append(False)
                red_dist_to_blue.append(np.inf)
            else:
                dist = np.linalg.norm(r_pos[i] - b_pos)
                red_dist_to_blue.append(dist)
                if dist < SURROUND_VISIBLE_MAX_DIST and dist < SURROUND_EFFECTIVE_DIST:
                    blocked = self._is_line_blocked(r_pos[i], b_pos, exclude_body=self.red_ids[i])
                    red_visible.append(not blocked)
                else:
                    red_visible.append(False)

        alive_indices = [idx for idx in range(NUM_AGENTS) if not self.agent_dead[idx]]
        closest_red_idx = min(alive_indices, key=lambda idx: red_dist_to_blue[idx]) if alive_indices else -1

        coverage_contrib = np.zeros((NUM_AGENTS, SURROUND_RAY_COUNT), dtype=np.float64)
        for i in range(NUM_AGENTS):
            if not red_visible[i]:
                continue
            vec_red = r_pos[i] - b_pos
            dist = red_dist_to_blue[i]
            if dist < 1e-3:
                continue
            red_dir = vec_red / dist
            dot_products = dirs @ red_dir
            angles = np.arccos(np.clip(dot_products, -1.0, 1.0))
            cover_mask = angles < SURROUND_COVERAGE_ANGLE
            dist_weight = np.exp(-(dist / SURROUND_DISTANCE_DECAY) ** 2)
            coverage_contrib[i, cover_mask] = dist_weight

        covered = np.any(coverage_contrib > 0, axis=0)
        total_weight = np.sum(dir_weights) + 1e-8
        surround_degree = np.sum(dir_weights * covered) / total_weight

        rewards = np.zeros(NUM_AGENTS, dtype=np.float64)
        dones = np.zeros(NUM_AGENTS, dtype=bool)
        # ``cap_rad`` remains a shaping/reporting distance. Actual capture is
        # HP-based so training matches the escape environment's three-hit
        # rule instead of rewarding a policy for merely hovering nearby.
        capture_candidates = []
        capture_agent_idx = (
            min(capture_candidates, key=lambda idx: red_dist_to_blue[idx])
            if capture_candidates else -1
        )
        blue_captured = self.blue_hp <= 0
        if blue_captured and closest_red_idx >= 0:
            capture_agent_idx = closest_red_idx

        hits_landed_so_far = max(
            0,
            int(
                round(
                    (BLUE_MAX_HP - self.blue_hp)
                    / BLUE_DAMAGE_PER_HIT
                )
            ),
        )

        # 撞击奖励
        if hit_this_step and hit_agent_idx >= 0:
            hits_landed = max(
                1,
                int(
                    round(
                        (BLUE_MAX_HP - self.blue_hp)
                        / BLUE_DAMAGE_PER_HIT
                    )
                ),
            )
            multiplier = blue_hit_reward_multiplier(hits_landed)
            hit_reward = BLUE_HIT_REWARD * multiplier
            for idx in alive_indices:
                if idx == hit_agent_idx:
                    rewards[idx] += hit_reward
                else:
                    rewards[idx] += hit_reward * 0.2

        visible_agent_count = sum(red_visible)
        closest_distance = (
            red_dist_to_blue[closest_red_idx]
            if closest_red_idx >= 0
            else float("inf")
        )
        shared_surround_reward = surround_open_reward(
            self.prev_surround_degree,
            surround_degree,
            visible_agent_count,
            closest_distance,
            hits_landed_so_far,
        )
        self.prev_surround_degree = float(surround_degree)

        # 撞击后立即更新 prev_dist
        if contact_reds:
            for i in range(NUM_AGENTS):
                if not self.agent_dead[i]:
                    b_now = self.data.xpos[self.blue_id]
                    r_now = self.data.xpos[self.red_ids[i]]
                    self.prev_dist[i] = float(np.linalg.norm(r_now - b_now))

        for i, rid in enumerate(self.red_ids):
            if self.agent_dead[i]: continue

            dist = float(red_dist_to_blue[i])
            speed = np.linalg.norm(self._linear_velocity(rid))
            reward = 0.0

            progress = self.prev_dist[i] - dist
            progress = float(np.clip(
                progress, -DIST_PROGRESS_CLIP, DIST_PROGRESS_CLIP
            ))

            frenzy = 0.0
            if dist <= FRENZY_FULL_DIST: frenzy = 1.0
            elif dist < FRENZY_START_DIST: frenzy = (FRENZY_START_DIST - dist) / (FRENZY_START_DIST - FRENZY_FULL_DIST)
            frenzy_pen_mult = max(1.0 - FRENZY_MAX_REDUCTION, 1.0 - frenzy)
            frenzy_dmg_mult = max(1.0 - FRENZY_MAX_ARMOR, 1.0 - frenzy)

            # Potential-style progress only. Absolute distance/proximity
            # bonuses let the policy earn more by orbiting than by capturing.
            progress_coef = DIST_NEAR_COEF if dist < 2.0 else DIST_FAR_COEF
            reward += progress_coef * progress
            reward += shared_surround_reward

            if (
                self.blue_invuln_counter > 0
                and i == closest_red_idx
                and dist < POST_HIT_PRESSURE_RADIUS
            ):
                pressure = 1.0 - dist / POST_HIT_PRESSURE_RADIUS
                reward += POST_HIT_PRESSURE_REWARD * pressure * pressure

            if (
                self.blue_policy_mode == "fixed"
                and i == closest_red_idx
            ):
                reward += fixed_rule_recontact_reward(
                    dist,
                    self.blue_invuln_counter,
                    self.steps_since_hit,
                )

            if (
                self.steps_since_hit > POST_HIT_OVERDUE_STEPS
                and self.blue_invuln_counter <= 0
            ):
                overdue = min(
                    POST_HIT_OVERDUE_MAX,
                    (
                        self.steps_since_hit - POST_HIT_OVERDUE_STEPS
                    ) * POST_HIT_OVERDUE_PENALTY,
                )
                reward -= overdue

            surfaces = self._all_safety_surfaces(r_pos[i], threshold=1.5, agent_idx=i, red_positions=r_pos)
            for surf in surfaces:
                c = surf["clearance"]
                if surf["type"] in ("wall", "ceiling", "obstacle"):
                    if c < 0.6:
                        penalty_factor = ((0.6 - c) / 0.6) ** 2
                        reward -= OBSTACLE_PENALTY_COEF * penalty_factor * (1.0 + 0.5 * speed)
                elif surf["type"] == "teammate" and c < 0.5:
                    reward -= 2.0 * ((0.5 - c) / 0.5) ** 2

            if speed > 0.3:
                nearest_surf = min(self._all_safety_surfaces(r_pos[i], threshold=1.2, agent_idx=i, red_positions=r_pos),
                                   key=lambda s: s["clearance"], default=None)
                if nearest_surf and nearest_surf["clearance"] < 0.5:
                    n = np.asarray(nearest_surf["normal"])
                    dot = np.dot(self._linear_velocity(rid), -n) / speed
                    if dot > 0.3:
                        reward -= 3.0 * dot * (0.5 - nearest_surf["clearance"]) / 0.5

            if self._is_line_blocked(r_pos[i], b_pos, exclude_body=self.red_ids[i]):
                surfaces_blocking = self._all_safety_surfaces(r_pos[i], threshold=1.5, agent_idx=i, red_positions=r_pos)
                if surfaces_blocking:
                    nearest_obs = min(surfaces_blocking, key=lambda s: s["clearance"])
                    n = np.asarray(nearest_obs["normal"])
                    n = n / (np.linalg.norm(n) + 1e-8)
                    vel_dir = self._linear_velocity(rid)
                    vel_norm = np.linalg.norm(vel_dir)
                    if vel_norm > 0.3:
                        vel_dir = vel_dir / vel_norm
                        normal_component = np.dot(vel_dir, n)
                        tangential_component = np.linalg.norm(vel_dir - normal_component * n)
                        reward += OBSTACLE_DETOUR_REWARD_COEF * tangential_component
                        if normal_component > 0:
                            reward -= 2.0 * normal_component

            if dist > cap_rad and dist < PROXIMITY_RANGE and speed < STALL_SPEED_THRESHOLD:
                reward -= STALL_PENALTY

            # Penalize abrupt control changes without suppressing movement.
            action_diff = float(np.linalg.norm(actions[i] - self.prev_actions[i]))
            reward -= ACTION_DIFF_PENALTY * action_diff
            self.prev_actions[i] = actions[i].copy()

            # HP 碰撞（撞墙/撞红球）
            contacts = self._classify_agent_contacts(i)
            if contacts["env"] or contacts["red"]:
                impact = contacts["max_normal_speed"]
                hp_loss = (HP_LOSS_BASE + HP_LOSS_IMPACT_SCALE * (impact / RED_SPEED_LIMIT)) * frenzy_dmg_mult
                self.agent_hp[i] -= hp_loss
                # Keep impact penalties below the dense chase signal.
                reward -= WALL_HIT_REWARD_PENALTY_BASE + WALL_HIT_REWARD_PENALTY_IMPACT * (impact / RED_SPEED_LIMIT)
                if self.agent_hp[i] <= 0:
                    self.agent_dead[i] = True
                    reward -= DEATH_PENALTY
                    self.data.qpos[self.model.jnt_qposadr[self.model.body_jntadr[rid]] : self.model.jnt_qposadr[self.model.body_jntadr[rid]] + 3] = [0.0, 0.0, -50.0]
                    self._set_linear_velocity(rid, np.zeros(3))
                    self.episode_fatal_occurred = True
                    rewards[i] += reward
                    continue

            reward -= TIME_PENALTY
            rewards[i] += reward
            self.prev_dist[i] = dist

        final_alive_indices = [
            idx for idx in range(NUM_AGENTS) if not self.agent_dead[idx]
        ]
        if final_alive_indices:
            avg_reward = np.mean([rewards[idx] for idx in final_alive_indices])
            for idx in final_alive_indices:
                rewards[idx] = 0.7 * rewards[idx] + 0.3 * avg_reward

        if blue_captured:
            urgency = max(0.0, 1.0 - self.step_count / MAX_STEPS)
            total_success = BLUE_CAPTURE_REWARD * (0.75 + 0.55 * urgency)
            if final_alive_indices:
                for idx in final_alive_indices:
                    share = 0.55 if idx == capture_agent_idx else 0.45 / max(
                        1, len(final_alive_indices) - 1
                    )
                    rewards[idx] += total_success * share
            dones[:] = True

        if self.step_count >= MAX_STEPS:
            dones[:] = True
        if not final_alive_indices:
            dones[:] = True

        common_info = {
            "is_success": blue_captured,
            "alive_agents": len(final_alive_indices),
            "episode_fatal_collision": self.episode_fatal_occurred,
            "blue_hp": float(self.blue_hp),
            "blue_policy_mode": self.blue_policy_mode,
            "is_close_contact_episode": self.is_close_contact_episode,
            "is_corner_episode": self.is_corner_episode,
            "steps_since_hit": self.steps_since_hit,
            "surround_degree": float(surround_degree),
            "surround_reward": float(shared_surround_reward),
            "capture_radius": float(cap_rad),
            "capture_distance": (
                float(red_dist_to_blue[capture_agent_idx])
                if capture_agent_idx >= 0 else float("nan")
            ),
        }
        self.latest_obs = obs
        return obs, rewards.astype(np.float32), dones, [dict(common_info) for _ in range(NUM_AGENTS)]

    def _clamp_body_speed(self, body_id: int, speed_limit: float) -> None:
        velocity = self._linear_velocity(body_id)
        speed = float(np.linalg.norm(velocity))
        if speed > speed_limit:
            self._set_linear_velocity(
                body_id, velocity * (speed_limit / speed)
            )

# ============================================================
# 8. THREADED PARALLEL VECENV
# ============================================================
class ThreadedMAPPOVecEnv(VecEnv):
    def __init__(self, num_sims: int, seed_base: int,
                 escape_model=None, escape_vec_norm=None,
                 stratified_policies: bool = True,
                 policy_cycle_steps: int = 100,
                 collect_teacher_data: bool = False,
                 scenario_mode: str = "mixed"):
        self.num_sims, self.n_agents = num_sims, NUM_AGENTS
        self.escape_model_lock = threading.Lock()
        self.collect_teacher_data = collect_teacher_data
        self.teacher_observation_chunks = []
        self.teacher_action_chunks = []
        self.teacher_mask_chunks = []
        self.policy_sampler = None
        if stratified_policies and FORCE_BLUE_POLICY_MODE is None:
            self.policy_sampler = build_policy_sampler(
                BLUE_POLICY_MODES,
                (
                    BLUE_POLICY_FIXED_PROB,
                    BLUE_POLICY_ESCAPE_PROB,
                    BLUE_POLICY_RULE_PROB,
                ),
                cycle_steps=policy_cycle_steps,
                seed=seed_base,
                escape_model_available=escape_model is not None,
            )
        self.masters = [
            MultiChaseMasterEnv(
                seed=seed_base + i,
                escape_model=escape_model,
                escape_vec_norm=escape_vec_norm,
                escape_model_lock=self.escape_model_lock,
                policy_sampler=self.policy_sampler,
                scenario_mode=scenario_mode,
            )
            for i in range(num_sims)
        ]
        super().__init__(
            num_sims * NUM_AGENTS,
            spaces.Box(low=-np.inf, high=np.inf, shape=(TOTAL_OBS_DIM,), dtype=np.float32),
            spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32),
        )
        self.executor = ThreadPoolExecutor(max_workers=num_sims)

    def reset(self):
        return np.vstack([f.result() for f in [self.executor.submit(e.reset) for e in self.masters]])

    def step_async(self, actions): self.actions = actions
    def step_wait(self):
        chunks = np.split(self.actions, self.num_sims)
        results = [f.result() for f in [self.executor.submit(e.step, chunks[i]) for i, e in enumerate(self.masters)]]
        if self.collect_teacher_data:
            for master in self.masters:
                if master.last_teacher_obs is not None:
                    self.teacher_observation_chunks.append(
                        master.last_teacher_obs.copy()
                    )
                    self.teacher_action_chunks.append(
                        master.last_teacher_actions.copy()
                    )
                    self.teacher_mask_chunks.append(
                        master.last_teacher_mask.copy()
                    )
        obs = np.vstack([r[0] for r in results])
        rewards = np.concatenate([r[1] for r in results])
        dones = np.concatenate([r[2] for r in results])
        infos = []
        for r in results:
            infos.extend(r[3])
        for i, res in enumerate(results):
            if np.all(res[2]):
                for j in range(self.n_agents):
                    infos[i * self.n_agents + j]["terminal_observation"] = res[0][j].copy()
                obs[i * self.n_agents : (i + 1) * self.n_agents] = self.masters[i].reset()
        return obs, rewards, dones, infos

    def close(self): self.executor.shutdown(wait=True)
    def get_attr(self, attr_name, indices=None): return [getattr(self.masters[0], attr_name, None)] * self.num_envs
    def set_attr(self, attr_name, value, indices=None):
        for e in self.masters: setattr(e, attr_name, value)
    def env_method(self, method_name, *method_args, **method_kwargs):
        return [getattr(e, method_name)(*method_args, **method_kwargs) for e in self.masters for _ in range(self.n_agents)]
    def env_is_wrapped(self, wrapper_class, indices=None): return [False] * self.num_envs
    def set_curriculum_stage(self, stage: int):
        for e in self.masters: e.curriculum.stage = stage
    def drain_teacher_data(self):
        if not self.teacher_observation_chunks:
            return None, None, None
        observations = np.concatenate(self.teacher_observation_chunks, axis=0)
        actions = np.concatenate(self.teacher_action_chunks, axis=0)
        masks = np.concatenate(self.teacher_mask_chunks, axis=0)
        self.teacher_observation_chunks.clear()
        self.teacher_action_chunks.clear()
        self.teacher_mask_chunks.clear()
        return observations, actions, masks


class AlignedEscapePursuitVecEnv(VecEnv):
    """MAPPO pursuer training inside the exact escape-evaluation scene."""

    def __init__(
        self,
        num_sims: int,
        seed_base: int,
        fixed_prob: float = ALIGNED_ESCAPE_FIXED_PROB,
        rule_prob: float = ALIGNED_ESCAPE_RULE_PROB,
        stratified_policies: bool = True,
        policy_cycle_steps: int = 100,
        collect_teacher_data: bool = False,
    ):
        self.num_sims = int(num_sims)
        self.n_agents = int(NUM_AGENTS)
        self.escape_train = _load_escape_training_module()
        self.escape_train.RULE_PURSUER_SPEED_RATIO = float(
            self.escape_train.RULE_PURSUER_SPEED_RATIO
        )
        self.escape_train.FIXED_PURSUER_SPEED_RATIO = float(
            self.escape_train.FIXED_PURSUER_SPEED_RATIO
        )
        self.escape_stage = int(ALIGNED_ESCAPE_STAGE)
        self.observation_layout = (
            escape_policies.EscapeObservationLayout.from_training_module(
                self.escape_train
            )
        )

        probabilities = np.asarray(
            [fixed_prob, rule_prob],
            dtype=np.float64,
        )
        if np.any(probabilities < 0.0) or probabilities.sum() <= 0.0:
            raise ValueError(
                "Aligned escape probabilities must be non-negative "
                "and sum > 0"
            )
        probabilities /= probabilities.sum()
        self.policy_modes = ("fixed", "rule")
        self.policy_sampler = None
        if stratified_policies and np.count_nonzero(probabilities) > 1:
            self.policy_sampler = StratifiedPolicySampler(
                self.policy_modes,
                probabilities,
                cycle_steps=policy_cycle_steps,
                seed=seed_base,
            )
        else:
            self.default_policy_mode = self.policy_modes[
                int(np.argmax(probabilities))
            ]

        self.masters = [
            self.escape_train.EscapeMasterEnv(
                seed=seed_base + index,
                force_red_policy_mode="fixed",
                scenario_mode="mixed",
                red_spawn_distribution="uniform",
                special_obstacle_reduction=0,
            )
            for index in range(self.num_sims)
        ]
        for master in self.masters:
            master.set_curriculum_stage(self.escape_stage)

        self.current_policy = np.empty(self.num_sims, dtype=object)
        self.prev_distances = np.full(
            (self.num_sims, self.n_agents),
            np.inf,
            dtype=np.float64,
        )
        self.prev_coverage = np.zeros(self.num_sims, dtype=np.float64)
        self.prev_actions = [
            np.zeros((self.n_agents, 3), dtype=np.float64)
            for _ in range(self.num_sims)
        ]
        self.collect_teacher_data = bool(collect_teacher_data)
        self.teacher_observations = []
        self.teacher_actions = []
        self.teacher_masks = []
        super().__init__(
            self.num_sims * self.n_agents,
            spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.escape_train.RED_TOTAL_OBS_DIM,),
                dtype=np.float32,
            ),
            spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(3,),
                dtype=np.float32,
            ),
        )
        self.executor = ThreadPoolExecutor(max_workers=self.num_sims)

    def _select_escape_policy(self):
        if self.policy_sampler is not None:
            return self.policy_sampler.next()
        return self.default_policy_mode

    def _blue_action(self, master):
        observation = master._get_blue_obs()[None, :]
        if master.blue_policy_mode == "rule":
            return escape_policies.rule_escape_actions(
                observation,
                self.observation_layout,
            )[0]
        return escape_policies.fixed_escape_actions(
            observation,
            self.observation_layout,
        )[0]

    @staticmethod
    def _min_distance(master):
        blue_pos = master.data.xpos[master.blue_id]
        distances = [
            float(np.linalg.norm(master.data.xpos[rid] - blue_pos))
            for index, rid in enumerate(master.red_ids)
            if not master.agent_dead[index]
        ]
        return min(distances) if distances else 100.0

    @staticmethod
    def _distances(master):
        blue_pos = master.data.xpos[master.blue_id]
        distances = np.full(NUM_AGENTS, np.inf, dtype=np.float64)
        for index, rid in enumerate(master.red_ids):
            if not master.agent_dead[index]:
                distances[index] = np.linalg.norm(
                    master.data.xpos[rid] - blue_pos
                )
        return distances

    def _ring_coverage(self, master):
        if np.all(master.agent_dead):
            return 0.0
        blue_pos = master.data.xpos[master.blue_id]
        occupied = set()
        for index, rid in enumerate(master.red_ids):
            if master.agent_dead[index]:
                continue
            relative = master.data.xpos[rid] - blue_pos
            distance = float(np.linalg.norm(relative[:2]))
            if distance > ALIGNED_SURROUND_RADIUS or distance < 1e-6:
                continue
            angle = np.arctan2(relative[1], relative[0])
            bin_index = int(
                np.floor(
                    (angle + np.pi)
                    / (2.0 * np.pi)
                    * ALIGNED_SURROUND_BINS
                )
            ) % ALIGNED_SURROUND_BINS
            occupied.add(bin_index)
        return len(occupied) / ALIGNED_SURROUND_BINS

    def _reset_sim(self, index):
        master = self.masters[index]
        master.blue_policy_mode = self._select_escape_policy()
        master.reset()
        self.current_policy[index] = master.blue_policy_mode
        self.prev_distances[index] = self._distances(master)
        self.prev_coverage[index] = self._ring_coverage(master)
        self.prev_actions[index][:] = 0.0
        return master._get_red_obs_for_model()

    def _step_sim(self, index, red_actions):
        master = self.masters[index]
        red_actions = np.asarray(red_actions, dtype=np.float64)
        if red_actions.shape != (NUM_AGENTS, 3):
            raise ValueError(
                "red actions must have shape "
                f"({NUM_AGENTS}, 3), got {red_actions.shape}"
            )
        red_actions = np.clip(red_actions, -1.0, 1.0)
        teacher_observation = None
        teacher_action = None
        teacher_mask = None
        if self.collect_teacher_data:
            teacher_observation = master._get_red_obs_for_model()
            teacher_action = np.clip(
                master._compute_rule_actions(
                    master.curriculum.max_stage,
                    speed_ratio=self.escape_train.RULE_PURSUER_SPEED_RATIO,
                )
                / self.escape_train.RED_SPEED_LIMIT,
                -1.0,
                1.0,
            ).astype(np.float32)
            teacher_mask = (~master.agent_dead).astype(np.float32)
        blue_action = self._blue_action(master)
        hp_before = master.red_hp.copy()
        hits_before = int(master.blue_hit_count)

        _, _, done, info = master.step(
            blue_action,
            red_actions=red_actions,
        )

        distances = self._distances(master)
        coverage = self._ring_coverage(master)
        rewards = np.zeros(NUM_AGENTS, dtype=np.float64)
        valid_before = np.isfinite(self.prev_distances[index])
        valid_after = np.isfinite(distances)
        progress = np.zeros(NUM_AGENTS, dtype=np.float64)
        progress[valid_before & valid_after] = np.clip(
            self.prev_distances[index][valid_before & valid_after]
            - distances[valid_before & valid_after],
            -0.30,
            0.30,
        )
        for agent_index in range(NUM_AGENTS):
            if not valid_after[agent_index]:
                continue
            coefficient = (
                ALIGNED_DIST_NEAR_COEF
                if distances[agent_index] < 2.0
                else ALIGNED_DIST_FAR_COEF
            )
            rewards[agent_index] += coefficient * progress[agent_index]

        coverage_delta = coverage - self.prev_coverage[index]
        shared_coverage_reward = (
            ALIGNED_SURROUND_PROGRESS_COEF * coverage_delta
        )
        if coverage >= 0.45 and self._min_distance(master) <= (
            ALIGNED_SURROUND_RADIUS
        ):
            shared_coverage_reward += ALIGNED_SURROUND_HOLD_REWARD
        rewards += shared_coverage_reward

        hit_delta = max(0, int(master.blue_hit_count) - hits_before)
        if hit_delta > 0:
            contacts = set(int(value) for value in master.last_contact_reds)
            for agent_index in range(NUM_AGENTS):
                rewards[agent_index] += (
                    ALIGNED_HIT_REWARD
                    if agent_index in contacts
                    else 0.25 * ALIGNED_HIT_REWARD
                )

        red_hp_loss = np.maximum(hp_before - master.red_hp, 0.0)
        rewards -= 0.2 * red_hp_loss
        rewards -= ALIGNED_TIME_PENALTY
        rewards -= ALIGNED_ACTION_DIFF_PENALTY * np.linalg.norm(
            red_actions - self.prev_actions[index],
            axis=1,
        )

        if (
            not done
            and master.blue_invuln_counter > 0
            and self._min_distance(master) < 1.35
        ):
            rewards += 0.03

        captured = bool(info.get("is_captured", False))
        if captured:
            urgency = max(
                0.0,
                1.0 - master.step_count / float(MAX_STEPS),
            )
            rewards += ALIGNED_CAPTURE_REWARD * (0.8 + 0.4 * urgency)

        alive = np.isfinite(distances)
        if np.any(alive):
            rewards[alive] = (
                0.7 * rewards[alive] + 0.3 * rewards[alive].mean()
            )

        observation = master._get_red_obs_for_model()
        common_info = {
            "is_success": captured,
            "is_captured": captured,
            "escaper_survived": bool(
                info.get("is_success", False)
            ),
            "alive_agents": int(np.sum(~master.agent_dead)),
            "episode_fatal_collision": bool(
                np.any(master.agent_dead)
            ),
            "blue_hp": float(master.blue_hp),
            "blue_hits": int(master.blue_hit_count),
            "blue_policy_mode": str(master.blue_policy_mode),
            "step_count": int(master.step_count),
            "min_dist": float(self._min_distance(master)),
            "surround_degree": float(coverage),
            "obstacle_stats": dict(master.obstacle_stats),
            "red_spawn_distribution": (
                master.red_spawn_distribution
            ),
        }

        self.prev_distances[index] = distances
        self.prev_coverage[index] = coverage
        self.prev_actions[index] = red_actions.copy()

        terminal_observation = observation.copy() if done else None
        if done:
            observation = self._reset_sim(index)
        infos = [dict(common_info) for _ in range(NUM_AGENTS)]
        return (
            observation,
            rewards.astype(np.float32),
            done,
            infos,
            terminal_observation,
            teacher_observation,
            teacher_action,
            teacher_mask,
        )

    def reset(self):
        return np.vstack(
            [
                future.result()
                for future in [
                    self.executor.submit(self._reset_sim, index)
                    for index in range(self.num_sims)
                ]
            ]
        )

    def step_async(self, actions):
        self.actions = np.asarray(actions, dtype=np.float64)

    def step_wait(self):
        action_chunks = np.split(self.actions, self.num_sims)
        results = [
            future.result()
            for future in [
                self.executor.submit(
                    self._step_sim,
                    index,
                    action_chunks[index],
                )
                for index in range(self.num_sims)
            ]
        ]
        observations = np.vstack([result[0] for result in results])
        rewards = np.concatenate([result[1] for result in results])
        dones = np.repeat(
            np.asarray([result[2] for result in results], dtype=bool),
            self.n_agents,
        )
        infos = []
        teacher_observations = []
        teacher_actions = []
        teacher_masks = []
        for sim_index, result in enumerate(results):
            if result[5] is not None:
                teacher_observations.append(result[5])
                teacher_actions.append(result[6])
                teacher_masks.append(result[7])
            for agent_index in range(self.n_agents):
                info = dict(result[3][agent_index])
                if result[4] is not None:
                    info["terminal_observation"] = result[4][
                        agent_index
                    ].copy()
                infos.append(info)
        if teacher_observations:
            self.teacher_observations.append(
                np.concatenate(teacher_observations, axis=0)
            )
            self.teacher_actions.append(
                np.concatenate(teacher_actions, axis=0)
            )
            self.teacher_masks.append(
                np.concatenate(teacher_masks, axis=0)
            )
        return observations, rewards, dones, infos

    def close(self):
        self.executor.shutdown(wait=True)

    def get_attr(self, attr_name, indices=None):
        if indices is None:
            indices = range(self.num_envs)
        elif np.isscalar(indices):
            indices = [indices]
        return [
            getattr(self.masters[int(index) // self.n_agents], attr_name)
            for index in indices
        ]

    def set_attr(self, attr_name, value, indices=None):
        for master in self.masters:
            setattr(master, attr_name, value)

    def env_method(self, method_name, *args, **kwargs):
        return [
            getattr(master, method_name)(*args, **kwargs)
            for master in self.masters
            for _ in range(self.n_agents)
        ]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def set_curriculum_stage(self, stage):
        for master in self.masters:
            master.set_curriculum_stage(self.escape_stage)

    def drain_teacher_data(self):
        if not self.teacher_observations:
            return None, None, None
        observations = np.concatenate(
            self.teacher_observations,
            axis=0,
        )
        actions = np.concatenate(self.teacher_actions, axis=0)
        masks = np.concatenate(self.teacher_masks, axis=0)
        self.teacher_observations.clear()
        self.teacher_actions.clear()
        self.teacher_masks.clear()
        return observations, actions, masks


class TeacherGuidedPPO(PPO):
    """PPO with an auxiliary DAgger behavior-cloning update."""

    def __init__(
        self,
        *args,
        teacher_bc_enabled=True,
        teacher_bc_epochs=TEACHER_BC_EPOCHS,
        teacher_bc_batch_size=TEACHER_BC_BATCH_SIZE,
        teacher_bc_lr=TEACHER_BC_LR,
        teacher_bc_weight=TEACHER_BC_WEIGHT,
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
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        if self.log_std_min >= self.log_std_max:
            raise ValueError("log_std_min must be smaller than log_std_max")
        self._teacher_updates = 0

    def _training_vec_env(self):
        env = self.get_env()
        return env.venv if isinstance(env, VecNormalize) else env

    def _teacher_imitation_update(self):
        if not self.teacher_bc_enabled:
            return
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

        env = self.get_env()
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
        teacher_direction = F.normalize(action_tensor, dim=1, eps=1e-6)
        self.policy.set_training_mode(True)
        optimizer = self.policy.optimizer
        old_learning_rates = [
            group["lr"] for group in optimizer.param_groups
        ]
        for group in optimizer.param_groups:
            group["lr"] = self.teacher_bc_lr

        with th.no_grad():
            initial_pred, _, _ = self.policy(obs_tensor, deterministic=True)
            initial_direction_mse = F.mse_loss(
                F.normalize(initial_pred, dim=1, eps=1e-6),
                teacher_direction,
            ).item()
            initial_action_mse = F.mse_loss(
                th.clamp(initial_pred, -1.0, 1.0),
                action_tensor,
            ).item()

        num_samples = obs_tensor.shape[0]
        batch_size = min(self.teacher_bc_batch_size, num_samples)
        try:
            for _ in range(self.teacher_bc_epochs):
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
                    predicted_direction = F.normalize(
                        predicted_actions,
                        dim=1,
                        eps=1e-6,
                    )
                    imitation_loss = F.mse_loss(
                        predicted_direction,
                        teacher_direction[indices],
                    )
                    loss = self.teacher_bc_weight * imitation_loss
                    optimizer.zero_grad()
                    loss.backward()
                    th.nn.utils.clip_grad_norm_(
                        self.policy.parameters(),
                        self.max_grad_norm,
                    )
                    optimizer.step()
                    self._teacher_updates += 1
        finally:
            for group, learning_rate in zip(
                optimizer.param_groups,
                old_learning_rates,
            ):
                group["lr"] = learning_rate

        with th.no_grad():
            final_pred, _, _ = self.policy(obs_tensor, deterministic=True)
            final_direction_mse = F.mse_loss(
                F.normalize(final_pred, dim=1, eps=1e-6),
                teacher_direction,
            ).item()
            final_action_mse = F.mse_loss(
                th.clamp(final_pred, -1.0, 1.0),
                action_tensor,
            ).item()

        self.logger.record("teacher/samples", num_samples)
        self.logger.record(
            "teacher/direction_mse_before",
            initial_direction_mse,
        )
        self.logger.record(
            "teacher/direction_mse_after",
            final_direction_mse,
        )
        self.logger.record("teacher/clipped_action_mse", final_action_mse)
        self.logger.record("teacher/updates", self._teacher_updates)
        print(
            f"[TEACHER] n={num_samples} | "
            f"DirMSE {initial_direction_mse:.4f} -> "
            f"{final_direction_mse:.4f} | "
            f"ActionMSE {initial_action_mse:.3f} -> "
            f"{final_action_mse:.3f} | "
            f"updates={self._teacher_updates}"
        )

    def reset_action_log_std(self, value):
        if value is None:
            return
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("initial log_std must be finite")
        value = float(np.clip(value, self.log_std_min, self.log_std_max))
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
        # preserves deterministic means while keeping PPO rollouts usable.
        self.clamp_action_log_std()
        self._teacher_imitation_update()

# ============================================================
# 9. CALLBACK
# ============================================================
def set_vec_env_curriculum(env, stage: int) -> None:
    """Apply a curriculum stage through VecNormalize/the threaded base env."""
    base_env = env.venv if isinstance(env, VecNormalize) else env
    if hasattr(base_env, "set_curriculum_stage"):
        base_env.set_curriculum_stage(stage)
    elif hasattr(env, "env_method"):
        env.env_method("set_curriculum_stage", stage)
    else:
        raise AttributeError(f"{type(env).__name__} cannot set curriculum stage")


class DeterministicRefineCallback(BaseCallback):
    def __init__(
        self,
        eval_env,
        eval_episodes=EVAL_EPISODES,
        eval_freq_timesteps=EVAL_FREQ_TIMESTEPS,
        max_stage=35,
        terminate_on_max_stage=True,
        verbose=0,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_episodes = eval_episodes
        self.eval_freq_timesteps = eval_freq_timesteps
        self.max_stage = int(max_stage)
        self.terminate_on_max_stage = bool(terminate_on_max_stage)
        self.last_eval_timestep = -eval_freq_timesteps
        self.best_score = -np.inf
        self.consecutive_success_count = 0
        self.current_stage = START_STAGE
        self.entropy_coef = ENTROPY_COEF_INIT
        # 记录当前训练起点，用于 Ent 衰减
        self._entropy_start_timestep = 0

    def _on_training_start(self):
        self._entropy_start_timestep = self.num_timesteps
        self.model.ent_coef = ENTROPY_COEF_INIT
        set_vec_env_curriculum(self.eval_env, self.current_stage)
        set_vec_env_curriculum(self.training_env, self.current_stage)
        self.best_score = -np.inf
        print(f"开始阶段 {self.current_stage} 训练")

    def _save_best(self, stage: int, global_name: bool = False) -> None:
        stage_model = os.path.join(
            MODEL_DIR, f"mappo_{OUTPUT_TAG}_stage_{stage}_best"
        )
        stage_vecnorm = os.path.join(
            MODEL_DIR, f"vec_normalize_{OUTPUT_TAG}_stage_{stage}_best.pkl"
        )
        self.model.save(stage_model)
        if isinstance(self.training_env, VecNormalize):
            self.training_env.save(stage_vecnorm)
        if global_name:
            self.model.save(os.path.join(MODEL_DIR, f"mappo_{OUTPUT_TAG}_best"))
            if isinstance(self.training_env, VecNormalize):
                self.training_env.save(
                    os.path.join(MODEL_DIR, f"vec_normalize_{OUTPUT_TAG}_best.pkl")
                )

    def _on_step(self) -> bool:
        # 用相对起始步数衰减 Ent，避免 checkpoint 恢复时 Ent 被锁死
        elapsed = self.num_timesteps - self._entropy_start_timestep
        progress = min(1.0, elapsed / ENTROPY_DECAY_STEPS)
        self.entropy_coef = ENTROPY_COEF_INIT + (ENTROPY_COEF_MIN - ENTROPY_COEF_INIT) * progress
        self.model.ent_coef = self.entropy_coef

        if self.num_timesteps - self.last_eval_timestep >= self.eval_freq_timesteps:
            self.last_eval_timestep = self.num_timesteps
            return self._run_evaluation(f"T={self.num_timesteps}")
        return True

    def _evaluate(self):
        start_time = time.time()
        sv_all = []
        success_by_policy = {mode: [] for mode in BLUE_POLICY_MODES}
        fatal_v, alive_v = [], []
        rv = []
        obs = self.eval_env.reset()
        sim_rewards = np.zeros(NUM_SIMS, dtype=np.float64)
        episodes_completed = 0
        while episodes_completed < self.eval_episodes:
            actions, _ = self.model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = self.eval_env.step(actions)
            for i in range(NUM_SIMS):
                sim_rewards[i] += np.mean(rewards[i*NUM_AGENTS : (i+1)*NUM_AGENTS])
                if np.all(dones[i*NUM_AGENTS : (i+1)*NUM_AGENTS]):
                    info = infos[i*NUM_AGENTS]
                    success = 1.0 if info.get("is_success") else 0.0
                    sv_all.append(success)
                    policy_mode = info.get("blue_policy_mode", "fixed")
                    success_by_policy.setdefault(policy_mode, []).append(success)
                    fatal_v.append(1.0 if info.get("episode_fatal_collision") else 0.0)
                    alive_v.append(float(info.get("alive_agents", NUM_AGENTS)) / NUM_AGENTS)
                    rv.append(sim_rewards[i])
                    sim_rewards[i] = 0.0
                    episodes_completed += 1
                    if episodes_completed >= self.eval_episodes: break
        sr_all = float(np.mean(sv_all)) if sv_all else 0.0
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
        fatal = float(np.mean(fatal_v)) if fatal_v else 0.0
        alive = float(np.mean(alive_v)) if alive_v else 0.0
        avg_rew = float(np.mean(rv)) if rv else 0.0
        finite_policy_rates = [
            rate
            for rate in policy_rates.values()
            if np.isfinite(rate)
        ]
        worst_policy_rate = (
            min(finite_policy_rates)
            if finite_policy_rates
            else sr_all
        )
        score = (
            sr_all
            + 0.5 * worst_policy_rate
            + 0.3 * alive
            - 0.2 * fatal
        )
        return {
            "sr_all": sr_all,
            "policy_rates": policy_rates,
            "policy_counts": policy_counts,
            "worst_policy_rate": worst_policy_rate,
            "fatal": fatal,
            "alive": alive,
            "score": score,
            "avg_rew": avg_rew,
            "elapsed": time.time() - start_time,
        }

    def _run_evaluation(self, label):
        metrics = self._evaluate()
        sr_all = metrics["sr_all"]
        fatal = metrics["fatal"]
        alive = metrics["alive"]
        score = metrics["score"]
        avg_rew = metrics["avg_rew"]
        t_cost = metrics["elapsed"]

        print(f"\n[EVAL] {label} | SR={sr_all*100:.1f}% | Surv={alive*100:.1f}% | "
              f"Fatal={fatal*100:.1f}% | Rew={avg_rew:.0f} | "
              f"Time={t_cost:.1f}s | Ent={self.entropy_coef:.4f}")
        policy_labels = {
            "fixed": "固定逃逸",
            "escape": "逃逸模型",
            "rule": "规则逃逸",
        }
        for mode in BLUE_POLICY_MODES:
            count = metrics["policy_counts"].get(mode, 0)
            rate = metrics["policy_rates"].get(mode, float("nan"))
            if count <= 0 or not np.isfinite(rate):
                continue
            target = POLICY_TARGET_RATES[mode]
            status = "OK" if rate >= target else "LOW"
            print(
                f"   [{mode.upper()}] {policy_labels[mode]}: "
                f"{rate*100:.1f}% (n={count}, target={target*100:.0f}%, "
                f"{status})"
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
            sr_all >= CHECKPOINT_MIN_OVERALL_RATE
            and not min_rate_failures
        )
        print(
            f"   [BEST GATE] eligible={checkpoint_eligible} | "
            f"overall_min={CHECKPOINT_MIN_OVERALL_RATE*100:.0f}%"
            + (
                " | " + ", ".join(min_rate_failures)
                if min_rate_failures
                else ""
            )
        )

        required = (
            FINAL_CONSECUTIVE_EVALS
            if self.current_stage >= 35
            else TARGET_CONSECUTIVE_EVALS
        )
        policy_targets_met = True
        for mode, target in POLICY_TARGET_RATES.items():
            count = metrics["policy_counts"].get(mode, 0)
            rate = metrics["policy_rates"].get(mode, float("nan"))
            if count > 0 and np.isfinite(rate) and rate < target:
                policy_targets_met = False
                break

        if sr_all >= TARGET_SUCCESS_RATE and policy_targets_met:
            self.consecutive_success_count += 1
            print(
                f"连续达标(混合且分策略门槛): "
                f"{self.consecutive_success_count}/{required}"
            )
            if self.consecutive_success_count >= required:
                self._save_best(
                    self.current_stage,
                    global_name=self.current_stage >= self.max_stage,
                )
                next_stage = min(
                    self.current_stage + 1,
                    self.max_stage,
                )
                if next_stage > self.current_stage:
                    self.current_stage = next_stage
                    set_vec_env_curriculum(self.eval_env, self.current_stage)
                    set_vec_env_curriculum(self.training_env, self.current_stage)
                    self.consecutive_success_count = 0
                    self.best_score = -np.inf
                    print(f"阶段提升至 {self.current_stage}")
                else:
                    print(
                        f"阶段{self.max_stage}达标"
                        + (
                            "，停止训练"
                            if self.terminate_on_max_stage
                            else "，继续优化"
                        )
                    )
                    self.consecutive_success_count = 0
                    if self.terminate_on_max_stage:
                        return False
        else:
            self.consecutive_success_count = 0

        if checkpoint_eligible and score > self.best_score:
            self.best_score = score
            self._save_best(self.current_stage)
            print(f"阶段 {self.current_stage} 新最佳已保存")
        return True

# ============================================================
# 10. MAIN
# ============================================================
def main():
    global FORCE_BLUE_POLICY_MODE, OUTPUT_TAG
    global LOAD_MODEL_NAME, LOAD_VECNORM_NAME
    global BLUE_POLICY_FIXED_PROB, BLUE_POLICY_ESCAPE_PROB
    global BLUE_POLICY_RULE_PROB
    global ALIGNED_ESCAPE_STAGE
    global ALIGNED_ESCAPE_FIXED_PROB, ALIGNED_ESCAPE_RULE_PROB
    global CLOSE_CONTACT_TRAIN_PROB, CORNER_TRAIN_PROB
    global CHECKPOINT_MIN_OVERALL_RATE, CHECKPOINT_POLICY_MIN_RATES
    global SURROUND_REWARD_COEF, SURROUND_HOLD_REWARD
    global FINAL_COORDINATION_REWARD, FINAL_COORDINATION_MIN_HITS

    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--start-stage", type=int, default=START_STAGE)
    parser.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument(
        "--eval-freq", type=int, default=EVAL_FREQ_TIMESTEPS
    )
    parser.add_argument(
        "--blue-policy",
        choices=("mixed",) + BLUE_POLICY_MODES,
        default="mixed",
    )
    parser.add_argument(
        "--fixed-prob",
        type=float,
        default=BLUE_POLICY_FIXED_PROB,
        help="Probability of training against the fixed escaper.",
    )
    parser.add_argument(
        "--escape-prob",
        type=float,
        default=BLUE_POLICY_ESCAPE_PROB,
        help="Probability of training against the learned escaper.",
    )
    parser.add_argument(
        "--rule-prob",
        type=float,
        default=BLUE_POLICY_RULE_PROB,
        help="Probability of training against the rule escaper.",
    )
    parser.add_argument(
        "--stratified-policies",
        action=argparse.BooleanOptionalAction,
        default=USE_STRATIFIED_POLICIES,
        help="Use quota-balanced opponent scheduling in training and eval.",
    )
    parser.add_argument(
        "--aligned-escape-env",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Train inside code3 EscapeMasterEnv Stage 9 with uniform red "
            "spawns, eight obstacles, and only fixed/rule escapers."
        ),
    )
    parser.add_argument(
        "--aligned-stage",
        type=int,
        default=ALIGNED_ESCAPE_STAGE,
        help="Fixed escape-environment stage used by aligned training.",
    )
    parser.add_argument(
        "--close-contact-prob",
        type=float,
        default=CLOSE_CONTACT_TRAIN_PROB,
        help=(
            "Probability of a close-contact start when train scenario is "
            "mixed and the escaper policy is fixed."
        ),
    )
    parser.add_argument(
        "--corner-prob",
        type=float,
        default=CORNER_TRAIN_PROB,
        help=(
            "Probability of a corner-block start when train scenario is mixed "
            "and the escaper policy is fixed."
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
        "--checkpoint-min-overall",
        type=float,
        default=CHECKPOINT_MIN_OVERALL_RATE,
    )
    parser.add_argument(
        "--checkpoint-min-fixed",
        type=float,
        default=CHECKPOINT_POLICY_MIN_RATES["fixed"],
    )
    parser.add_argument("--output-tag", default=OUTPUT_TAG)
    parser.add_argument("--load-model", default=LOAD_MODEL_NAME)
    parser.add_argument("--load-vecnorm", default=LOAD_VECNORM_NAME)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=LEARNING_RATE,
    )
    parser.add_argument(
        "--target-kl",
        type=float,
        default=TARGET_KL,
    )
    parser.add_argument(
        "--n-epochs",
        type=int,
        default=PPO_EPOCHS,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )
    parser.add_argument(
        "--initial-log-std",
        type=float,
        default=None,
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
    parser.add_argument(
        "--surround-progress-coef",
        type=float,
        default=SURROUND_REWARD_COEF,
        help="Reward change in radar-weighted open-corridor coverage.",
    )
    parser.add_argument(
        "--surround-hold-reward",
        type=float,
        default=SURROUND_HOLD_REWARD,
        help="Per-step reward for maintaining high open-corridor coverage.",
    )
    parser.add_argument(
        "--final-coordination-reward",
        type=float,
        default=FINAL_COORDINATION_REWARD,
        help="Team reward for closing the ring after the second hit.",
    )
    parser.add_argument(
        "--final-coordination-min-hits",
        type=int,
        default=FINAL_COORDINATION_MIN_HITS,
    )
    parser.add_argument(
        "--norm-reward",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether VecNormalize normalizes rewards during training.",
    )
    parser.add_argument("--escape-model", default=ESCAPE_MODEL_NAME)
    parser.add_argument("--escape-vecnorm", default=ESCAPE_VECNORM_NAME)
    parser.add_argument(
        "--teacher-bc",
        action=argparse.BooleanOptionalAction,
        default=TEACHER_BC_ENABLED,
        help="Enable DAgger behavior cloning from the rule pursuer.",
    )
    parser.add_argument(
        "--teacher-epochs",
        type=int,
        default=TEACHER_BC_EPOCHS,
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
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()

    if not 0.0 <= args.close_contact_prob <= 1.0:
        raise ValueError("--close-contact-prob must be in [0, 1]")
    if not 0.0 <= args.corner_prob <= 1.0:
        raise ValueError("--corner-prob must be in [0, 1]")
    if args.close_contact_prob + args.corner_prob > 1.0:
        raise ValueError(
            "--close-contact-prob + --corner-prob must be <= 1"
        )
    if not 0.0 <= args.checkpoint_min_overall <= 1.0:
        raise ValueError("--checkpoint-min-overall must be in [0, 1]")
    if not 0.0 <= args.checkpoint_min_fixed <= 1.0:
        raise ValueError("--checkpoint-min-fixed must be in [0, 1]")
    if args.learning_rate <= 0.0:
        raise ValueError("--learning-rate must be positive")
    if args.target_kl <= 0.0:
        raise ValueError("--target-kl must be positive")
    if args.n_epochs <= 0:
        raise ValueError("--n-epochs must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.log_std_min >= args.log_std_max:
        raise ValueError("--log-std-min must be smaller than --log-std-max")
    if (
        args.initial_log_std is not None
        and not np.isfinite(args.initial_log_std)
    ):
        raise ValueError("--initial-log-std must be finite")
    if (
        args.surround_progress_coef < 0.0
        or args.surround_hold_reward < 0.0
        or args.final_coordination_reward < 0.0
    ):
        raise ValueError("Surround rewards must be non-negative")
    if args.final_coordination_min_hits < 1:
        raise ValueError("--final-coordination-min-hits must be positive")
    if args.aligned_stage < 1:
        raise ValueError("--aligned-stage must be positive")
    policy_probabilities = np.array(
        [args.fixed_prob, args.escape_prob, args.rule_prob],
        dtype=np.float64,
    )
    if np.any(policy_probabilities < 0.0) or policy_probabilities.sum() <= 0.0:
        raise ValueError(
            "Escaper policy probabilities must be non-negative and sum > 0"
        )
    probability_sum = float(policy_probabilities.sum())
    OUTPUT_TAG = args.output_tag
    LOAD_MODEL_NAME = args.load_model
    LOAD_VECNORM_NAME = args.load_vecnorm
    BLUE_POLICY_FIXED_PROB = float(args.fixed_prob / probability_sum)
    BLUE_POLICY_ESCAPE_PROB = float(args.escape_prob / probability_sum)
    BLUE_POLICY_RULE_PROB = float(args.rule_prob / probability_sum)
    CLOSE_CONTACT_TRAIN_PROB = args.close_contact_prob
    CORNER_TRAIN_PROB = args.corner_prob
    ALIGNED_ESCAPE_STAGE = args.aligned_stage
    if args.aligned_escape_env:
        if args.escape_prob > 0.0:
            raise ValueError(
                "Aligned pursuer training supports only fixed and rule "
                "escapers; pass --escape-prob 0"
            )
        aligned_total = args.fixed_prob + args.rule_prob
        if aligned_total <= 0.0:
            raise ValueError(
                "Aligned training requires fixed or rule probability > 0"
            )
        ALIGNED_ESCAPE_FIXED_PROB = args.fixed_prob / aligned_total
        ALIGNED_ESCAPE_RULE_PROB = args.rule_prob / aligned_total
    CHECKPOINT_MIN_OVERALL_RATE = args.checkpoint_min_overall
    CHECKPOINT_POLICY_MIN_RATES = {
        **CHECKPOINT_POLICY_MIN_RATES,
        "fixed": args.checkpoint_min_fixed,
    }
    SURROUND_REWARD_COEF = args.surround_progress_coef
    SURROUND_HOLD_REWARD = args.surround_hold_reward
    FINAL_COORDINATION_REWARD = args.final_coordination_reward
    FINAL_COORDINATION_MIN_HITS = args.final_coordination_min_hits
    if args.blue_policy == "fixed":
        FORCE_BLUE_POLICY_MODE = "fixed"
    elif args.blue_policy == "escape":
        FORCE_BLUE_POLICY_MODE = "escape"
    elif args.blue_policy == "rule":
        FORCE_BLUE_POLICY_MODE = "rule"
    else:
        FORCE_BLUE_POLICY_MODE = None

    model_path = (
        os.path.join(MODEL_DIR, LOAD_MODEL_NAME)
        if LOAD_MODEL_NAME
        else os.path.join(MODEL_DIR, f"mappo_{OUTPUT_TAG}_resume")
    )
    vecnorm_path = (
        os.path.join(MODEL_DIR, LOAD_VECNORM_NAME)
        if LOAD_VECNORM_NAME
        else os.path.join(MODEL_DIR, f"vec_normalize_{OUTPUT_TAG}_resume.pkl")
    )
    escape_model_path = None
    escape_vecnorm_path = None
    for model_dir in ESCAPE_MODEL_DIRS:
        if not args.escape_model or not args.escape_vecnorm:
            continue
        candidate_model = os.path.join(model_dir, args.escape_model)
        candidate_vecnorm = os.path.join(model_dir, args.escape_vecnorm)
        if os.path.exists(candidate_model + ".zip") and os.path.exists(
            candidate_vecnorm
        ):
            escape_model_path = candidate_model
            escape_vecnorm_path = candidate_vecnorm
            break
    if escape_model_path is None:
        escape_model_path = os.path.join(MODEL_DIR, args.escape_model)
        escape_vecnorm_path = os.path.join(MODEL_DIR, args.escape_vecnorm)

    print(f"Ultra 7 Master Training Initiated (Sims: {NUM_SIMS})")
    print(
        f"   蓝球速度上限: {BLUE_SPEED_LIMIT} "
        f"(= 红方速度 × 1.00，再乘阶段比例)"
    )
    print(f"   蓝球策略: {args.blue_policy}")
    print(
        f"   蓝球策略池: fixed={BLUE_POLICY_FIXED_PROB:.1f}, "
        f"escape={BLUE_POLICY_ESCAPE_PROB:.1f}, "
        f"rule={BLUE_POLICY_RULE_PROB:.1f}, "
        f"分层={args.stratified_policies}"
    )
    print(
        f"   场景模式: train={args.train_scenario_mode}, "
        f"eval={args.eval_scenario_mode}, "
        f"close_contact_prob={CLOSE_CONTACT_TRAIN_PROB:.2f}, "
        f"corner_prob={CORNER_TRAIN_PROB:.2f}"
    )
    if args.aligned_escape_env:
        print(
            "   对齐逃逸环境: stage="
            f"{ALIGNED_ESCAPE_STAGE}, mixed/uniform, obstacles=8, "
            f"fixed={ALIGNED_ESCAPE_FIXED_PROB:.2f}, "
            f"rule={ALIGNED_ESCAPE_RULE_PROB:.2f}"
        )
    print(f"   START_STAGE: {args.start_stage}")
    print(f"   SEPARATION_TARGET_DIST: {SEPARATION_TARGET_DIST}")
    print(f"   ACTION_DIFF_PENALTY: {ACTION_DIFF_PENALTY}")
    print(f"   DEATH_PENALTY: {DEATH_PENALTY}")
    print(f"   ENTROPY_DECAY_STEPS: {ENTROPY_DECAY_STEPS}")
    print(f"   PPO lr={LEARNING_RATE}, gamma={GAMMA}, n_steps={N_STEPS}")
    print(
        f"   Refine: lr={args.learning_rate}, target_kl={args.target_kl}, "
        f"epochs={args.n_epochs}, batch={args.batch_size}, "
        f"log_std=[{args.log_std_min:.2f},{args.log_std_max:.2f}]"
    )
    print(
        f"   Surround rewards: open_progress={SURROUND_REWARD_COEF:.3f}, "
        f"hold={SURROUND_HOLD_REWARD:.3f}, "
        f"final_coordination={FINAL_COORDINATION_REWARD:.3f} "
        f"(after {FINAL_COORDINATION_MIN_HITS} hits)"
    )
    print(
        f"   Teacher BC: enabled={args.teacher_bc}, "
        f"epochs={args.teacher_epochs}, lr={args.teacher_lr}, "
        f"weight={args.teacher_weight}"
    )
    print(f"   逃逸模型: {escape_model_path}")

    escape_model = None
    escape_vec_norm = None
    if (
        not args.aligned_escape_env
        and os.path.exists(escape_model_path + ".zip")
        and os.path.exists(escape_vecnorm_path)
    ):
        try:
            escape_model = PPO.load(escape_model_path, device="cpu")
            escape_vec_norm = VecNormalize.load(
                escape_vecnorm_path, _EscapeDummyVecEnv(ESCAPE_TOTAL_OBS_DIM)
            )
            escape_vec_norm.training = False
            escape_vec_norm.norm_reward = False
            print("[OK] 逃逸模型加载成功")
        except Exception as e:
            print(f"[WARN] 逃逸模型加载失败: {e}")
            escape_model = None
            escape_vec_norm = None
    elif not args.aligned_escape_env:
        print("[WARN] 逃逸模型文件不存在，蓝球将只用固定策略")

    if args.aligned_escape_env:
        training_base_env = AlignedEscapePursuitVecEnv(
            num_sims=NUM_SIMS,
            seed_base=args.seed,
            fixed_prob=ALIGNED_ESCAPE_FIXED_PROB,
            rule_prob=ALIGNED_ESCAPE_RULE_PROB,
            stratified_policies=args.stratified_policies,
            policy_cycle_steps=100,
            collect_teacher_data=args.teacher_bc,
        )
        eval_base_env = AlignedEscapePursuitVecEnv(
            num_sims=NUM_SIMS,
            seed_base=EVAL_SEED_BASE,
            fixed_prob=ALIGNED_ESCAPE_FIXED_PROB,
            rule_prob=ALIGNED_ESCAPE_RULE_PROB,
            stratified_policies=args.stratified_policies,
            policy_cycle_steps=max(1, args.eval_episodes),
        )
    else:
        training_base_env = ThreadedMAPPOVecEnv(
            num_sims=NUM_SIMS,
            seed_base=args.seed,
            escape_model=escape_model,
            escape_vec_norm=escape_vec_norm,
            stratified_policies=args.stratified_policies,
            policy_cycle_steps=100,
            collect_teacher_data=args.teacher_bc,
            scenario_mode=args.train_scenario_mode,
        )
        eval_base_env = ThreadedMAPPOVecEnv(
            num_sims=NUM_SIMS,
            seed_base=EVAL_SEED_BASE,
            escape_model=escape_model,
            escape_vec_norm=escape_vec_norm,
            stratified_policies=args.stratified_policies,
            policy_cycle_steps=max(1, args.eval_episodes),
            scenario_mode=args.eval_scenario_mode,
        )

    resume_checkpoint = bool(
        args.load_model
        and os.path.exists(model_path + ".zip")
        and args.load_vecnorm
        and os.path.exists(vecnorm_path)
    )
    if resume_checkpoint:
        training_env = VecNormalize.load(
            vecnorm_path,
            training_base_env,
        )
        training_env.training = True
        training_env.norm_obs = True
        training_env.norm_reward = bool(args.norm_reward)
        eval_env = VecNormalize.load(
            vecnorm_path,
            eval_base_env,
        )
        eval_env.training = False
        eval_env.norm_obs = True
        eval_env.norm_reward = False
        model = TeacherGuidedPPO.load(
            model_path,
            env=training_env,
            teacher_bc_enabled=args.teacher_bc,
            teacher_bc_epochs=args.teacher_epochs,
            teacher_bc_batch_size=args.teacher_batch_size,
            teacher_bc_lr=args.teacher_lr,
            teacher_bc_weight=args.teacher_weight,
            log_std_min=args.log_std_min,
            log_std_max=args.log_std_max,
        )
        print(f"[RESUME] {model_path}")
    else:
        training_env = VecNormalize(
            training_base_env,
            training=True,
            norm_obs=True,
            norm_reward=bool(args.norm_reward),
        )
        eval_env = VecNormalize(
            eval_base_env,
            training=False,
            norm_obs=True,
            norm_reward=False,
        )
        eval_env.obs_rms = training_env.obs_rms
        eval_env.ret_rms = training_env.ret_rms
        model = TeacherGuidedPPO(
            "MlpPolicy",
            training_env,
            learning_rate=args.learning_rate,
            n_steps=N_STEPS,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=GAMMA,
            gae_lambda=GAE_LAMBDA,
            clip_range=get_schedule_fn(CLIP_RANGE),
            target_kl=args.target_kl,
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
            log_std_min=args.log_std_min,
            log_std_max=args.log_std_max,
        )
        print("[FRESH] code3 lidar pursuer initialized from scratch")
    model.reset_action_log_std(args.initial_log_std)
    model.clamp_action_log_std()
    model.learning_rate = args.learning_rate
    model.clip_range = get_schedule_fn(CLIP_RANGE)
    model.target_kl = args.target_kl
    model.n_epochs = args.n_epochs
    model.n_steps = N_STEPS
    model.batch_size = args.batch_size
    model.gamma = GAMMA
    model.gae_lambda = GAE_LAMBDA
    model.ent_coef = ENTROPY_COEF_INIT
    for pg in model.policy.optimizer.param_groups:
        pg["lr"] = args.learning_rate

    callback = DeterministicRefineCallback(
        eval_env=eval_env,
        eval_episodes=args.eval_episodes,
        eval_freq_timesteps=args.eval_freq,
        max_stage=(
            ALIGNED_ESCAPE_STAGE
            if args.aligned_escape_env
            else 35
        ),
        terminate_on_max_stage=not args.aligned_escape_env,
    )
    callback.current_stage = args.start_stage
    set_vec_env_curriculum(training_env, args.start_stage)
    set_vec_env_curriculum(eval_env, args.start_stage)

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callback,
            reset_num_timesteps=True,
        )
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        model.save(os.path.join(MODEL_DIR, f"mappo_{OUTPUT_TAG}_last"))
        training_env.save(os.path.join(MODEL_DIR, f"vec_normalize_{OUTPUT_TAG}_last.pkl"))
        eval_env.close()
        training_env.close()

if __name__ == "__main__":
    main()
