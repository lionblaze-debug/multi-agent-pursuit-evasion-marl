import itertools
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple
from concurrent.futures import ThreadPoolExecutor

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

# ============================================================
# 1. PATHS AND FIXED INTERFACE
# ============================================================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT_DIR, "model")
GRAPH_DIR = os.path.join(ROOT_DIR, "graph")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)

NUM_SIMS = 8
DECIMATION_STEPS = 5

MAX_OBSTACLES = 12
NUM_AGENTS = 3
MAX_STEPS = 800
RED_SPEED_LIMIT = 2.0
BLUE_SPEED_LIMIT = RED_SPEED_LIMIT * 0.7
AGENT_RADIUS = 0.35
LIDAR_MAX_RANGE = 10.0

LIDAR_RAYS = 16
LOCAL_DIM = 3 + 3 + 3 + 2 + LIDAR_RAYS + 6 + 2
GLOBAL_DIM = (NUM_AGENTS * 6) + 6 + (MAX_OBSTACLES * 3)
TOTAL_OBS_DIM = LOCAL_DIM + GLOBAL_DIM

WALL_INNER_CENTER_LIMIT = 10.0 - 0.5 - AGENT_RADIUS
CEILING_CENTER_LIMIT = 5.5 - 0.1 - AGENT_RADIUS
FLOOR_CENTER_LIMIT = AGENT_RADIUS

START_STAGE = 34
LOAD_MODEL_NAME = "mappo_stage_21_ultra7_master_v2_last"
LOAD_VECNORM_NAME = "vec_normalize_stage_21_ultra7_master_v2_last.pkl"
OUTPUT_TAG = "stage_21_ultra7_master_v2"
TOTAL_TIMESTEPS = int(1e12)

# ============================================================
# 2. TRAINING SETTINGS & EVALUATION
# ============================================================
LEARNING_RATE = 3.0e-5
ENTROPY_COEF_INIT = 0.02
ENTROPY_COEF_MIN = 0.005
ENTROPY_DECAY_STEPS = 10_000_000
CLIP_RANGE = 0.10
TARGET_KL = 0.015
PPO_EPOCHS = 5

EVAL_FREQ_TIMESTEPS = 200_000
EVAL_EPISODES = 200
EVAL_SEED_BASE = 26_210
TARGET_SUCCESS_RATE = 0.88
TARGET_CONSECUTIVE_EVALS = 2
DEGRADE_MARGIN = 0.10
DEGRADE_EVALS_BEFORE_ROLLBACK = 3
MAX_ROLLBACKS = 2

# ============================================================
# 3. SAFETY, HP & PROGRESSIVE FRENZY
# ============================================================
SAFETY_WARN_CLEARANCE = 1.00
SAFETY_CONTACT_CLEARANCE = 0.12
SAFETY_INFLUENCE_RANGE = 0.4

AGENT_MAX_HP = 100.0
HP_LOSS_BASE = 2.0
HP_LOSS_IMPACT_SCALE = 18.0
DEATH_PENALTY = 150.0

FRENZY_START_DIST = 2.5
FRENZY_FULL_DIST = 0.8
FRENZY_MAX_REDUCTION = 0.85
FRENZY_MAX_ARMOR = 0.80

CAPTURE_BASE_REWARD = 500.0
CAPTURE_URGENCY_BONUS_MAX = 1500.0

DIST_FAR_COEF = 2.0
DIST_NEAR_COEF = 10.0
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

# ============================================================
# 包围奖励与避障改进超参数
# ============================================================
SURROUND_RAY_COUNT = 32
SURROUND_RAY_MAX_DIST = 1.8
SURROUND_COVERAGE_ANGLE = np.deg2rad(25.0)
SURROUND_EFFECTIVE_DIST = 3.0
SURROUND_DISTANCE_DECAY = 2.0
SURROUND_REWARD_COEF = 5.0
SURROUND_CHASE_ROLE_COEF = 0.8
SURROUND_SUPPORT_ROLE_CHASE_COEF = 1.5
SURROUND_SURROUND_COEF = 1.0
SURROUND_VISIBLE_MAX_DIST = 6.0

OBSTACLE_PENALTY_COEF = 7.0
OBSTACLE_DETOUR_REWARD_COEF = 2.0
CHASE_BLOCKED_MULTIPLIER = 0.3

# ============================================================
# 新增：绝对接近奖励与停滞惩罚
# ============================================================
PROXIMITY_RANGE = 2.0                    # 接近奖励生效范围
PROXIMITY_COEF_CLOSEST = 2.5             # 最近红球的接近奖励系数
PROXIMITY_COEF_OTHER = 1.5               # 其他红球的接近奖励系数
STALL_PENALTY = 0.2                      # 停滞惩罚
STALL_SPEED_THRESHOLD = 0.4              # 速度阈值：低于此速度视为停滞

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
        configs = {
            21: (True, 8, 6.0, 1.0, 0.45),
            22: (True, 8, 6.0, 1.0, 0.50),
            23: (True, 8, 6.0, 1.0, 0.55),
            24: (True, 8, 6.0, 1.0, 0.60),
            25: (True, 8, 6.0, 1.0, 0.64),
            26: (True, 8, 6.0, 1.0, 0.68),
            27: (True, 8, 6.0, 1.0, 0.72),
            28: (True, 8, 6.0, 1.0, 0.76),
            29: (True, 8, 6.0, 1.0, 0.80),
            30: (True, 8, 6.0, 1.0, 0.83),
            31: (True, 8, 6.0, 1.0, 0.85),
            32: (True, 8, 6.0, 1.0, 0.90),
            33: (True, 8, 6.0, 1.0, 0.95),
            34: (True, 8, 6.0, 1.0, 1.00),
            35: (True, 8, 6.0, 1.0, 1.00),
        }
        return configs.get(self.stage, configs[self.max_stage])

# ============================================================
# 7. MASTER ENVIRONMENT
# ============================================================
class MultiChaseMasterEnv:
    def __init__(self, seed: Optional[int] = None):
        self.xml = generate_base_xml()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.curriculum = CurriculumManager()
        self.rng = np.random.default_rng(seed)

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
        obstacle_data, cells = [], [(-8+i*4, -4+i*4, -6+j*4, -2+j*4) for i in range(4) for j in range(3)]
        self.rng.shuffle(cells)
        for idx in range(num_obs):
            body_id, geom_id = self.obs_ids[idx], self.obs_geom_ids[idx]
            size = self.rng.uniform([0.8, 0.8, 0.6], [1.8, 1.8, 1.2])
            self.model.geom_size[geom_id] = size
            placed = False
            for x_min, x_max, y_min, y_max in cells:
                for _ in range(30):
                    low_x, high_x, low_y, high_y = x_min + size[0], x_max - size[0], y_min + size[1], y_max - size[1]
                    if low_x >= high_x or low_y >= high_y: continue
                    pos = np.array([self.rng.uniform(low_x, high_x), self.rng.uniform(low_y, high_y), size[2] + 0.05])
                    if np.linalg.norm(pos[:2] - blue_start[:2]) >= 3.5 and all(np.linalg.norm(pos[:2] - rp[:2]) >= 3.5 for rp in red_starts):
                        if not any(abs(pos[0]-o["pos"][0])<size[0]+o["size"][0]+1 and abs(pos[1]-o["pos"][1])<size[1]+o["size"][1]+1 for o in obstacle_data):
                            self.model.body_pos[body_id] = pos
                            self.model.geom_contype[geom_id] = 1; self.model.geom_conaffinity[geom_id] = 1
                            obstacle_data.append({"index": idx, "body_id": body_id, "pos": pos.copy(), "size": size.copy()})
                            placed = True; break
                if placed: break
            if not placed: self.model.body_pos[body_id] = np.array([0, 0, -50.0]); self.model.geom_contype[geom_id] = 0; self.model.geom_conaffinity[geom_id] = 0
        for idx in range(num_obs, MAX_OBSTACLES):
            self.model.body_pos[self.obs_ids[idx]] = np.array([0, 0, -50.0]); self.model.geom_contype[self.obs_geom_ids[idx]] = 0; self.model.geom_conaffinity[self.obs_geom_ids[idx]] = 0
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

    def _all_safety_surfaces(self, point, threshold=np.inf, agent_idx=None, red_positions=None):
        surfaces = [
            {"clearance": WALL_INNER_CENTER_LIMIT - point[0], "normal": np.array([-1.0, 0.0, 0.0]), "type": "wall"},
            {"clearance": WALL_INNER_CENTER_LIMIT + point[0], "normal": np.array([1.0, 0.0, 0.0]), "type": "wall"},
            {"clearance": WALL_INNER_CENTER_LIMIT - point[1], "normal": np.array([0.0, -1.0, 0.0]), "type": "wall"},
            {"clearance": WALL_INNER_CENTER_LIMIT + point[1], "normal": np.array([0.0, 1.0, 0.0]), "type": "wall"},
            {"clearance": CEILING_CENTER_LIMIT - point[2], "normal": np.array([0.0, 0.0, -1.0]), "type": "ceiling"},
        ]
        for o in self.active_obstacles:
            expanded, lower, upper = o["size"] + AGENT_RADIUS, o["pos"] - (o["size"] + AGENT_RADIUS), o["pos"] + (o["size"] + AGENT_RADIUS)
            closest = np.minimum(np.maximum(point, lower), upper)
            delta = point - closest
            out_dist = float(np.linalg.norm(delta))
            if out_dist > 1e-9: surfaces.append({"clearance": out_dist, "normal": delta / out_dist, "type": "obstacle"})
            else:
                faces = np.concatenate([point - lower, upper - point])
                idx = int(np.argmin(faces))
                n = np.zeros(3); n[idx if idx<3 else idx-3] = -1.0 if idx<3 else 1.0
                surfaces.append({"clearance": -float(faces[idx]), "normal": n, "type": "obstacle"})
        if agent_idx is not None and red_positions is not None:
            for j, other_pos in enumerate(red_positions):
                if j != agent_idx and not self.agent_dead[j]:
                    delta = point - other_pos
                    dist = float(np.linalg.norm(delta))
                    surfaces.append({"clearance": dist - 2.0 * AGENT_RADIUS, "normal": delta / (dist + 1e-8), "type": "teammate"})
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

    def _is_line_blocked(self, start: np.ndarray, end: np.ndarray) -> bool:
        direction = end - start
        dist = np.linalg.norm(direction)
        if dist < 1e-6:
            return False
        direction = direction / dist
        geomid = np.array([-1], dtype=np.int32)
        ray_dist = mujoco.mj_ray(self.model, self.data, start, direction, None, 1, -1, geomid)
        return 0.0 < ray_dist < dist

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

    def reset(self) -> np.ndarray:
        self.step_count = 0
        self.prev_dist[:] = 0.0
        self.prev_actions[:] = 0.0
        self.agent_hp[:] = AGENT_MAX_HP
        self.agent_dead[:] = False
        self.contact_steps[:] = 0
        self.episode_fatal_occurred = False

        mujoco.mj_resetData(self.model, self.data)
        _, num_obs, min_dist, _, _ = self.curriculum.get_stage_config()
        b_start = self.rng.uniform([-7, -7, 0.5], [7, 7, 3])
        self.data.qpos[self.model.jnt_qposadr[self.model.body_jntadr[self.blue_id]] : self.model.jnt_qposadr[self.model.body_jntadr[self.blue_id]] + 3] = b_start
        r_starts = []
        for rid in self.red_ids:
            while True:
                pos = self.rng.uniform([-8, -8, 0.5], [8, 8, 3])
                if np.linalg.norm(pos - b_start) > min_dist:
                    r_starts.append(pos)
                    self.data.qpos[self.model.jnt_qposadr[self.model.body_jntadr[rid]] : self.model.jnt_qposadr[self.model.body_jntadr[rid]] + 3] = pos
                    break
        self._generate_obstacles(num_obs, b_start, r_starts)
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs()

    def _blue_fixed_policy(self) -> None:
        blue_moving, _, _, _, b_ratio = self.curriculum.get_stage_config()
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

    def step(self, actions):
        self.step_count += 1
        b_before = self.data.xpos[self.blue_id].copy()
        r_before = [self.data.xpos[rid].copy() for rid in self.red_ids]

        # 动作应用 + 安全层
        for i, rid in enumerate(self.red_ids):
            if self.agent_dead[i]:
                self._set_linear_velocity(rid, np.zeros(3)); continue
            req = np.clip(actions[i], -1.0, 1.0) * RED_SPEED_LIMIT
            if b_before[2] > self.data.xpos[rid][2] + 0.5: req[2] = max(req[2], 1.0)
            safe_vel = self._project_velocity_against_surfaces(self.data.xpos[rid], req, int(self.contact_steps[i]), agent_idx=i, red_positions=r_before)
            self._set_linear_velocity(rid, safe_vel)

        self._blue_fixed_policy()
        mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        _, _, _, cap_rad, _ = self.curriculum.get_stage_config()
        b_pos = self.data.xpos[self.blue_id].copy()
        b_vel = self.data.cvel[self.blue_id][:3].copy()
        r_pos = [self.data.xpos[rid].copy() for rid in self.red_ids]

        # 计算包围信息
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
                    blocked = self._is_line_blocked(r_pos[i], b_pos)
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
        captured, captured_agent = False, -1

        for i, rid in enumerate(self.red_ids):
            if self.agent_dead[i]: continue

            dist = float(red_dist_to_blue[i])
            progress = self.prev_dist[i] - dist if self.step_count > 1 else 0.0
            speed = np.linalg.norm(self._linear_velocity(rid))
            reward = 0.0

            # 狂暴
            frenzy = 0.0
            if dist <= FRENZY_FULL_DIST: frenzy = 1.0
            elif dist < FRENZY_START_DIST: frenzy = (FRENZY_START_DIST - dist) / (FRENZY_START_DIST - FRENZY_FULL_DIST)
            frenzy_pen_mult = max(1.0 - FRENZY_MAX_REDUCTION, 1.0 - frenzy)
            frenzy_dmg_mult = max(1.0 - FRENZY_MAX_ARMOR, 1.0 - frenzy)

            # 追击奖励（距离缩短进度）
            chase_multiplier = 1.0
            if self._is_line_blocked(r_pos[i], b_pos):
                chase_multiplier *= CHASE_BLOCKED_MULTIPLIER
            if i == closest_red_idx:
                chase_multiplier *= SURROUND_CHASE_ROLE_COEF
            else:
                chase_multiplier *= SURROUND_SUPPORT_ROLE_CHASE_COEF

            if dist < 1.5:
                progress_scale = 2.0
            elif dist < 3.0:
                progress_scale = 1.5
            else:
                progress_scale = 1.0

            reward += (DIST_NEAR_COEF if dist < 2.0 else DIST_FAR_COEF) * progress_scale * progress * max(frenzy, 0.4) * chase_multiplier

            # ========== 新增：绝对接近奖励 ==========
            if dist < PROXIMITY_RANGE:
                prox_coef = PROXIMITY_COEF_CLOSEST if i == closest_red_idx else PROXIMITY_COEF_OTHER
                reward += prox_coef * (1.0 - dist / PROXIMITY_RANGE)

            # 包围奖励
            if i == closest_red_idx:
                surround_coef = 0.5
            else:
                surround_coef = 1.0
            reward += SURROUND_REWARD_COEF * surround_coef * surround_degree * np.exp(-(dist / SURROUND_DISTANCE_DECAY) ** 2)

            # 连续斥力惩罚
            surfaces = self._all_safety_surfaces(r_pos[i], threshold=1.5, agent_idx=i, red_positions=r_pos)
            for surf in surfaces:
                c = surf["clearance"]
                if surf["type"] in ("wall", "ceiling", "obstacle"):
                    if c < 0.6:
                        penalty_factor = ((0.6 - c) / 0.6) ** 2
                        reward -= OBSTACLE_PENALTY_COEF * penalty_factor * (1.0 + 0.5 * speed)
                elif surf["type"] == "teammate" and c < 0.5:
                    reward -= 2.0 * ((0.5 - c) / 0.5) ** 2

            # 速度朝向惩罚
            if speed > 0.3:
                nearest_surf = min(self._all_safety_surfaces(r_pos[i], threshold=1.2, agent_idx=i, red_positions=r_pos),
                                   key=lambda s: s["clearance"], default=None)
                if nearest_surf and nearest_surf["clearance"] < 0.5:
                    n = np.asarray(nearest_surf["normal"])
                    dot = np.dot(self._linear_velocity(rid), -n) / speed
                    if dot > 0.3:
                        reward -= 3.0 * dot * (0.5 - nearest_surf["clearance"]) / 0.5

            # 绕行奖励
            if self._is_line_blocked(r_pos[i], b_pos):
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

            # ========== 新增：停滞惩罚 ==========
            # 如果红球距离蓝球较近但速度过低（围而不攻），给予惩罚
            if dist > cap_rad and dist < PROXIMITY_RANGE and speed < STALL_SPEED_THRESHOLD:
                reward -= STALL_PENALTY

            # 动作防抖
            action_diff = float(np.linalg.norm(actions[i] - self.prev_actions[i]))
            reward -= 1.5 * action_diff
            self.prev_actions[i] = actions[i].copy()

            # HP 碰撞
            contacts = self._classify_agent_contacts(i)
            if contacts["env"] or contacts["red"]:
                impact = contacts["max_normal_speed"]
                hp_loss = (HP_LOSS_BASE + HP_LOSS_IMPACT_SCALE * (impact / RED_SPEED_LIMIT)) * frenzy_dmg_mult
                self.agent_hp[i] -= hp_loss
                reward -= 20.0 + 10.0 * (impact / RED_SPEED_LIMIT)
                if self.agent_hp[i] <= 0:
                    self.agent_dead[i] = True
                    reward -= DEATH_PENALTY
                    self.data.qpos[self.model.jnt_qposadr[self.model.body_jntadr[rid]] : self.model.jnt_qposadr[self.model.body_jntadr[rid]] + 3] = [0.0, 0.0, -50.0]
                    self._set_linear_velocity(rid, np.zeros(3))
                    self.episode_fatal_occurred = True
                    rewards[i] = reward; continue

            reward -= TIME_PENALTY
            if dist <= cap_rad: captured = True; captured_agent = i if captured_agent < 0 else captured_agent

            rewards[i] = reward
            self.prev_dist[i] = dist

        # 团队奖励
        alive_indices = [idx for idx in range(NUM_AGENTS) if not self.agent_dead[idx]]
        if alive_indices:
            avg_reward = np.mean([rewards[idx] for idx in alive_indices])
            for idx in alive_indices: rewards[idx] = 0.7 * rewards[idx] + 0.3 * avg_reward

        if captured:
            urgency_factor = max(0.0, 1.0 - (self.step_count / MAX_STEPS))
            total_success = CAPTURE_BASE_REWARD + CAPTURE_URGENCY_BONUS_MAX * urgency_factor
            if alive_indices:
                for idx in alive_indices:
                    rewards[idx] += total_success * (0.5 if idx == captured_agent else 0.5 / max(1, len(alive_indices)-1))
            dones[:] = True

        if self.step_count >= MAX_STEPS: dones[:] = True

        common_info = {"is_success": captured, "alive_agents": len(alive_indices), "episode_fatal_collision": self.episode_fatal_occurred}
        return obs, rewards.astype(np.float32), dones, [dict(common_info) for _ in range(NUM_AGENTS)]

# ============================================================
# 8. THREADED PARALLEL VECENV
# ============================================================
class ThreadedMAPPOVecEnv(VecEnv):
    def __init__(self, num_sims: int, seed_base: int):
        self.num_sims, self.n_agents = num_sims, NUM_AGENTS
        self.masters = [MultiChaseMasterEnv(seed=seed_base + i) for i in range(num_sims)]
        super().__init__(num_sims * NUM_AGENTS, spaces.Box(low=-np.inf, high=np.inf, shape=(TOTAL_OBS_DIM,), dtype=np.float32), spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32))
        self.executor = ThreadPoolExecutor(max_workers=num_sims)

    def reset(self):
        return np.vstack([f.result() for f in [self.executor.submit(e.reset) for e in self.masters]])

    def step_async(self, actions): self.actions = actions
    def step_wait(self):
        chunks = np.split(self.actions, self.num_sims)
        results = [f.result() for f in [self.executor.submit(e.step, chunks[i]) for i, e in enumerate(self.masters)]]
        obs, rewards, dones, infos = np.vstack([r[0] for r in results]), np.concatenate([r[1] for r in results]), np.concatenate([r[2] for r in results]), []
        for r in results: infos.extend(r[3])
        for i, res in enumerate(results):
            if np.all(res[2]):
                for j in range(self.n_agents): infos[i * self.n_agents + j]["terminal_observation"] = res[0][j].copy()
                obs[i * self.n_agents : (i + 1) * self.n_agents] = self.masters[i].reset()
        return obs, rewards, dones, infos

    def close(self): self.executor.shutdown(wait=True)
    def get_attr(self, attr_name, indices=None): return [getattr(self.masters[0], attr_name, None)] * self.num_envs
    def set_attr(self, attr_name, value, indices=None):
        for e in self.masters: setattr(e, attr_name, value)
    def env_method(self, method_name, *method_args, **method_kwargs): return [getattr(e, method_name)(*method_args, **method_kwargs) for e in self.masters for _ in range(self.n_agents)]
    def env_is_wrapped(self, wrapper_class, indices=None): return [False] * self.num_envs
    def set_curriculum_stage(self, stage: int):
        for e in self.masters: e.curriculum.stage = stage

# ============================================================
# 9. CALLBACK (带线性退火)
# ============================================================
class DeterministicRefineCallback(BaseCallback):
    def __init__(self, eval_env, eval_episodes=EVAL_EPISODES, eval_freq_timesteps=EVAL_FREQ_TIMESTEPS, verbose=0):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_episodes = eval_episodes
        self.eval_freq_timesteps = eval_freq_timesteps
        self.last_eval_timestep = -eval_freq_timesteps
        self.best_score = -np.inf
        self.best_model_base = os.path.join(MODEL_DIR, f"mappo_{OUTPUT_TAG}_best")
        self.best_vecnorm_path = os.path.join(MODEL_DIR, f"vec_normalize_{OUTPUT_TAG}_best.pkl")
        self.consecutive_success_count = 0
        self.current_stage = START_STAGE
        self.entropy_coef = ENTROPY_COEF_INIT

    def _on_step(self) -> bool:
        progress = min(1.0, self.num_timesteps / ENTROPY_DECAY_STEPS)
        self.entropy_coef = ENTROPY_COEF_INIT + (ENTROPY_COEF_MIN - ENTROPY_COEF_INIT) * progress
        self.model.ent_coef = self.entropy_coef

        if self.num_timesteps - self.last_eval_timestep >= self.eval_freq_timesteps:
            self.last_eval_timestep = self.num_timesteps
            self._run_evaluation(f"T={self.num_timesteps}")
        return True

    def _evaluate(self):
        start_time = time.time()
        sv, fv, av, rv = [], [], [], []
        obs = self.eval_env.reset()
        sim_rewards, episodes_completed = np.zeros(NUM_SIMS, dtype=np.float64), 0
        while episodes_completed < self.eval_episodes:
            actions, _ = self.model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = self.eval_env.step(actions)
            for i in range(NUM_SIMS):
                sim_rewards[i] += np.mean(rewards[i*NUM_AGENTS : (i+1)*NUM_AGENTS])
                if np.all(dones[i*NUM_AGENTS : (i+1)*NUM_AGENTS]):
                    info = infos[i*NUM_AGENTS]
                    sv.append(1.0 if info.get("is_success") else 0.0)
                    fv.append(1.0 if info.get("episode_fatal_collision") else 0.0)
                    av.append(float(info.get("alive_agents", NUM_AGENTS)) / NUM_AGENTS)
                    rv.append(sim_rewards[i])
                    sim_rewards[i] = 0.0
                    episodes_completed += 1
                    if episodes_completed >= self.eval_episodes: break
        sr, fatal, alive, avg_rew = float(np.mean(sv)), float(np.mean(fv)), float(np.mean(av)), float(np.mean(rv))
        return sr, fatal, alive, sr + 0.3 * alive - 0.2 * fatal, avg_rew, time.time() - start_time

    def _run_evaluation(self, label):
        sr, fatal, alive, score, avg_rew, t_cost = self._evaluate()
        print(f"\n🧪 {label} | SR={sr*100:.1f}% | Surv={alive*100:.1f}% | Fatal={fatal*100:.1f}% | Rew={avg_rew:.0f} | Time={t_cost:.1f}s | Ent={self.entropy_coef:.4f}")

        if sr >= TARGET_SUCCESS_RATE:
            self.consecutive_success_count += 1
            print(f"✅ 连续成功次数: {self.consecutive_success_count}/{TARGET_CONSECUTIVE_EVALS}")
            if self.consecutive_success_count >= TARGET_CONSECUTIVE_EVALS:
                self.model.save(self.best_model_base)
                if isinstance(self.training_env, VecNormalize):
                    self.training_env.save(self.best_vecnorm_path)
                print(f"💾 强制保存最佳模型（连续{TARGET_CONSECUTIVE_EVALS}次达标）")
                next_stage = min(self.current_stage + 1, 35)
                if next_stage > self.current_stage:
                    self.current_stage = next_stage
                    self.eval_env.set_curriculum_stage(self.current_stage)
                    if hasattr(self.training_env, 'set_curriculum_stage'):
                        self.training_env.set_curriculum_stage(self.current_stage)
                    print(f"🚀 阶段提升至 {self.current_stage}！")
                self.consecutive_success_count = 0
        else:
            self.consecutive_success_count = 0

        if score > self.best_score:
            self.best_score = score
            self.model.save(self.best_model_base)
            if isinstance(self.training_env, VecNormalize): self.training_env.save(self.best_vecnorm_path)
            print(f"💾 New best saved.")

    def _on_training_start(self):
        self.model.ent_coef = ENTROPY_COEF_INIT

# ============================================================
# 10. MAIN
# ============================================================
def main():
    model_path = os.path.join(MODEL_DIR, LOAD_MODEL_NAME)
    vecnorm_path = os.path.join(MODEL_DIR, LOAD_VECNORM_NAME)
    print(f"🚀 Ultra 7 Master Training Initiated (Sims: {NUM_SIMS})")

    training_env = VecNormalize.load(vecnorm_path, ThreadedMAPPOVecEnv(num_sims=NUM_SIMS, seed_base=1000))
    training_env.training, training_env.norm_obs, training_env.norm_reward = False, True, True

    eval_env = VecNormalize.load(vecnorm_path, ThreadedMAPPOVecEnv(num_sims=NUM_SIMS, seed_base=EVAL_SEED_BASE))
    eval_env.training, eval_env.norm_obs, eval_env.norm_reward = False, True, False

    model = PPO.load(model_path, env=training_env)
    model.learning_rate = LEARNING_RATE
    model.clip_range = get_schedule_fn(CLIP_RANGE)
    model.target_kl = TARGET_KL
    model.n_epochs = PPO_EPOCHS
    model.batch_size = 2048
    for pg in model.policy.optimizer.param_groups: pg["lr"] = LEARNING_RATE

    callback = DeterministicRefineCallback(eval_env=eval_env)
    callback.current_stage = START_STAGE

    try:
        model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callback, reset_num_timesteps=False)
    except KeyboardInterrupt:
        print("🛑 Stopped.")
    finally:
        model.save(os.path.join(MODEL_DIR, f"mappo_{OUTPUT_TAG}_last"))
        training_env.save(os.path.join(MODEL_DIR, f"vec_normalize_{OUTPUT_TAG}_last.pkl"))
        eval_env.close(); training_env.close()

if __name__ == "__main__":
    main()