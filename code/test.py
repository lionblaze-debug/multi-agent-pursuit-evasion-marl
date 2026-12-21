import os
import numpy as np
import time
import mujoco
from mujoco import viewer
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize
from gymnasium import spaces

# ==========================================
# 环境参数（与训练环境完全一致）
# ==========================================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT_DIR, "model")
MAX_OBSTACLES = 12
NUM_AGENTS = 3
MAX_STEPS = 800
RED_SPEED_LIMIT = 2.0
BLUE_SPEED_LIMIT = RED_SPEED_LIMIT * 0.7
AGENT_RADIUS = 0.35
LIDAR_MAX_RANGE = 10.0
PLAYBACK_DELAY = 0.03

# 与训练环境一致的墙壁和天花板限制
WALL_INNER_CENTER_LIMIT = 10.0 - 0.5 - AGENT_RADIUS
CEILING_CENTER_LIMIT = 5.5 - 0.1 - AGENT_RADIUS
FLOOR_CENTER_LIMIT = AGENT_RADIUS

# CBF 安全层参数（与训练一致）
SAFETY_WARN_CLEARANCE = 1.00
SAFETY_CONTACT_CLEARANCE = 0.12

# 狂暴模式参数
FRENZY_START_DIST = 2.5
FRENZY_FULL_DIST = 0.8

def generate_base_xml():
    obstacles_xml = ""
    for i in range(MAX_OBSTACLES):
        obstacles_xml += f'''
        <body name="obs_{i}" pos="0 0 -50">
            <geom name="obs_geom_{i}" type="box" size="1 1 1" rgba="0.35 0.35 0.4 1" friction="0.8 0.05 0.01" conaffinity="1" contype="1"/>
        </body>'''
    pursuer_xml = ""
    for i in range(NUM_AGENTS):
        pursuer_xml += f'''
        <body name="red_{i}" pos="{-5 + i*2} -5 0.5">
            <freejoint/>
            <geom name="red_geom_{i}" type="sphere" size="{AGENT_RADIUS}" rgba="1.0 0.0 0.0 1" conaffinity="1" contype="1" mass="0.5"/>
        </body>'''
    return f"""
    <mujoco model="stage21_vis">
        <option timestep="0.02" gravity="0 0 -9.81"/>
        <visual><headlight ambient="0.4 0.4 0.4" diffuse="0.6 0.6 0.6"/></visual>
        <worldbody>
            <geom name="floor" type="plane" size="15 15 0.1" rgba="0.85 0.85 0.85 0.3" conaffinity="1" contype="1"/>
            <geom name="wall_n" type="box" pos="0 10 2.5" size="10.5 0.5 2.5" rgba="0.25 0.25 0.3 0.4" conaffinity="1" contype="1"/>
            <geom name="wall_s" type="box" pos="0 -10 2.5" size="10.5 0.5 2.5" rgba="0.25 0.25 0.3 0.4" conaffinity="1" contype="1"/>
            <geom name="wall_e" type="box" pos="10 0 2.5" size="0.5 10.5 2.5" rgba="0.25 0.25 0.3 0.4" conaffinity="1" contype="1"/>
            <geom name="wall_w" type="box" pos="-10 0 2.5" size="0.5 10.5 2.5" rgba="0.25 0.25 0.3 0.4" conaffinity="1" contype="1"/>
            <geom name="ceiling" type="box" pos="0 0 5.5" size="15 15 0.1" rgba="0.7 0.7 0.7 0.2" conaffinity="1" contype="1"/>
            {obstacles_xml}
            {pursuer_xml}
            <body name="blue" pos="5 5 0.5">
                <freejoint/>
                <geom name="blue_geom" type="sphere" size="{AGENT_RADIUS}" rgba="0.0 0.0 1.0 1" conaffinity="1" contype="1" mass="0.5"/>
            </body>
        </worldbody>
    </mujoco>
    """

class CurriculumManager:
    def __init__(self):
        self.stage = 21
        self.max_stage = 35  # 提高最高阶段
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

class MultiChaseMasterEnv:
    def __init__(self):
        self.xml = generate_base_xml()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.curriculum = CurriculumManager()

        # 几何 ID
        self.red_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"red_{i}") for i in range(NUM_AGENTS)]
        self.blue_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "blue")
        self.obs_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obs_{i}") for i in range(MAX_OBSTACLES)]
        self.red_geom_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"red_geom_{i}") for i in range(NUM_AGENTS)]
        self.blue_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "blue_geom")
        self.obs_geom_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"obs_geom_{i}") for i in range(MAX_OBSTACLES)]
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.wall_geom_ids = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in ("wall_n", "wall_s", "wall_e", "wall_w")}
        self.ceiling_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ceiling")

        # 雷达方向
        self.lidar_directions = self._build_lidar_directions()

        # 状态
        self.step_count = 0
        self.prev_dist = [0.0] * NUM_AGENTS
        self.active_obstacles = []
        self.agent_dead = np.zeros(NUM_AGENTS, dtype=bool)
        self.contact_steps = np.zeros(NUM_AGENTS, dtype=np.int32)
        self.prev_actions = np.zeros((NUM_AGENTS, 3))

        # 维度
        self.LIDAR_RAYS = 16
        self.LOCAL_DIM = 3 + 3 + 3 + 2 + self.LIDAR_RAYS + 6 + 2
        self.GLOBAL_DIM = (NUM_AGENTS * 6) + 6 + (MAX_OBSTACLES * 3)
        self.TOTAL_OBS_DIM = self.LOCAL_DIM + self.GLOBAL_DIM

    def _linear_velocity(self, body_id: int) -> np.ndarray:
        dof_adr = self.model.jnt_dofadr[self.model.body_jntadr[body_id]]
        return self.data.qvel[dof_adr : dof_adr + 3].copy()

    def _set_linear_velocity(self, body_id: int, velocity: np.ndarray):
        dof_adr = self.model.jnt_dofadr[self.model.body_jntadr[body_id]]
        self.data.qvel[dof_adr : dof_adr + 3] = velocity

    @staticmethod
    def _build_lidar_directions() -> np.ndarray:
        z_diag = np.sin(np.pi / 4.0)
        xy_diag = np.cos(np.pi / 4.0)
        d = []
        for a in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False): d.append([np.cos(a), np.sin(a), 0.0])
        for a in np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False): d.append([xy_diag * np.cos(a), xy_diag * np.sin(a), z_diag])
        for a in np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False): d.append([xy_diag * np.cos(a), xy_diag * np.sin(a), -z_diag])
        return np.asarray(d, dtype=np.float64)

    # ---------- 障碍物生成（与训练一致）----------
    def _aabb_overlap(self, pos1, size1, pos2, size2, margin=1.0):
        return (abs(pos1[0]-pos2[0]) < size1[0]+size2[0]+margin and
                abs(pos1[1]-pos2[1]) < size1[1]+size2[1]+margin and
                abs(pos1[2]-pos2[2]) < size1[2]+size2[2]+margin)

    def _generate_obstacles(self, num_obs, blue_start, red_starts):
        obstacle_data = []
        cells = [(-8+i*4, -4+i*4, -6+j*4, -2+j*4) for i in range(4) for j in range(3)]
        np.random.shuffle(cells)
        for idx in range(num_obs):
            obs_body_id, geom_id = self.obs_ids[idx], self.obs_geom_ids[idx]
            size = np.random.uniform([0.8,0.8,0.6], [1.8,1.8,1.2])
            self.model.geom_size[geom_id] = size
            placed = False
            for x_min,x_max,y_min,y_max in cells:
                for _ in range(30):
                    pos_x = np.random.uniform(x_min+size[0], x_max-size[0])
                    pos_y = np.random.uniform(y_min+size[1], y_max-size[1])
                    pos = np.array([pos_x, pos_y, size[2]+0.05])
                    if np.linalg.norm(pos[:2] - blue_start[:2]) < 3.5: continue
                    far_from_reds = all(np.linalg.norm(pos[:2] - rp[:2]) > 3.5 for rp in red_starts)
                    if not far_from_reds: continue
                    overlap = any(self._aabb_overlap(pos, size, o['pos'], o['size']) for o in obstacle_data)
                    if not overlap:
                        obstacle_data.append({'pos':pos, 'size':size})
                        self.model.body_pos[obs_body_id] = pos
                        self.model.geom_contype[geom_id] = 1; self.model.geom_conaffinity[geom_id] = 1
                        placed = True
                        break
                if placed: break
            if not placed:
                self.model.body_pos[obs_body_id] = np.array([-6, -6, size[2]+0.05])
                self.model.geom_contype[geom_id] = 1; self.model.geom_conaffinity[geom_id] = 1
        for idx in range(num_obs, MAX_OBSTACLES):
            self.model.body_pos[self.obs_ids[idx]] = np.array([0,0,-50.0])
            self.model.geom_contype[self.obs_geom_ids[idx]] = 0; self.model.geom_conaffinity[self.obs_geom_ids[idx]] = 0
        self.active_obstacles = obstacle_data

    # ---------- 雷达与观测（与训练完全一致）----------
    def _get_lidar_data(self, ego_pos):
        values = np.empty(16, dtype=np.float64)
        geomid = np.array([-1], dtype=np.int32)
        for idx, d in enumerate(self.lidar_directions):
            dist = mujoco.mj_ray(self.model, self.data, ego_pos, d, None, 1, -1, geomid)
            values[idx] = dist if 0.0 < dist < LIDAR_MAX_RANGE else LIDAR_MAX_RANGE
        return values / LIDAR_MAX_RANGE

    def _get_obs(self):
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

    # ---------- CBF 安全层（从训练环境移植）----------
    def _all_safety_surfaces(self, point, agent_idx=None, red_positions=None):
        surfaces = [
            {"clearance": WALL_INNER_CENTER_LIMIT - point[0], "normal": np.array([-1.0, 0.0, 0.0]), "type": "wall"},
            {"clearance": WALL_INNER_CENTER_LIMIT + point[0], "normal": np.array([1.0, 0.0, 0.0]), "type": "wall"},
            {"clearance": WALL_INNER_CENTER_LIMIT - point[1], "normal": np.array([0.0, -1.0, 0.0]), "type": "wall"},
            {"clearance": WALL_INNER_CENTER_LIMIT + point[1], "normal": np.array([0.0, 1.0, 0.0]), "type": "wall"},
            {"clearance": CEILING_CENTER_LIMIT - point[2], "normal": np.array([0.0, 0.0, -1.0]), "type": "ceiling"},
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
                n = np.zeros(3); n[idx if idx<3 else idx-3] = -1.0 if idx<3 else 1.0
                surfaces.append({"clearance": -float(faces[idx]), "normal": n, "type": "obstacle"})
        if agent_idx is not None and red_positions is not None:
            for j, other_pos in enumerate(red_positions):
                if j != agent_idx and not self.agent_dead[j]:
                    delta = point - other_pos
                    dist = float(np.linalg.norm(delta))
                    surfaces.append({"clearance": dist - 2.0*AGENT_RADIUS, "normal": delta/(dist+1e-8), "type": "teammate"})
        return surfaces

    def _project_velocity_against_surfaces(self, point, velocity, agent_idx=None, red_positions=None):
        vel = np.asarray(velocity, dtype=np.float64).copy()
        surfaces = self._all_safety_surfaces(point, agent_idx, red_positions)
        for surf in surfaces:
            clearance, normal = float(surf["clearance"]), np.asarray(surf["normal"], dtype=np.float64)
            normal /= (np.linalg.norm(normal) + 1e-8)
            v_n = np.dot(vel, normal)
            if v_n < 0:
                if clearance <= SAFETY_CONTACT_CLEARANCE:
                    vel -= v_n * normal
                elif clearance <= 0.5:
                    ratio = (clearance - SAFETY_CONTACT_CLEARANCE) / (0.5 - SAFETY_CONTACT_CLEARANCE)
                    vel -= v_n * (1.0 - ratio) * normal
        speed = np.linalg.norm(vel)
        if speed > RED_SPEED_LIMIT:
            vel *= RED_SPEED_LIMIT / speed
        return vel

    # ---------- 重置 ----------
    def reset(self):
        self.step_count = 0
        self.agent_dead[:] = False
        self.contact_steps[:] = 0
        self.prev_actions[:] = 0.0
        mujoco.mj_resetData(self.model, self.data)
        _, num_obs, min_dist, _, _ = self.curriculum.get_stage_config()

        def set_agent_pos(body_id, pos):
            qpos_adr = self.model.jnt_qposadr[self.model.body_jntadr[body_id]]
            self.data.qpos[qpos_adr : qpos_adr+3] = pos

        blue_start = np.random.uniform([-7, -7, 0.5], [7, 7, 3])
        set_agent_pos(self.blue_id, blue_start)
        red_starts = []
        for rid in self.red_ids:
            while True:
                pos = np.random.uniform([-8, -8, 0.5], [8, 8, 3])
                if np.linalg.norm(pos - blue_start) > min_dist:
                    red_starts.append(pos)
                    set_agent_pos(rid, pos)
                    break
        self._generate_obstacles(num_obs, blue_start, red_starts)
        mujoco.mj_forward(self.model, self.data)
        for i, rid in enumerate(self.red_ids):
            self.prev_dist[i] = np.linalg.norm(self.data.xpos[self.blue_id] - self.data.xpos[rid])
        return self._get_obs()

    # ---------- 蓝车策略 ----------
    def _blue_fixed_policy(self):
        blue_moving, _, _, _, blue_ratio = self.curriculum.get_stage_config()
        if not blue_moving: return
        blue_pos = self.data.xpos[self.blue_id]
        escape_dir = np.zeros(3)
        for i, rid in enumerate(self.red_ids):
            if not self.agent_dead[i]:
                vec = blue_pos - self.data.xpos[rid]
                escape_dir += vec / (np.linalg.norm(vec) + 1e-6)
        for i, lim in enumerate([8.0, 8.0, 4.5, 0.8]):
            if i < 2: escape_dir[i] += 1.5 if blue_pos[i] < -lim else (-1.5 if blue_pos[i] > lim else 0)
            else: escape_dir[2] += 1.5 if blue_pos[2] < 0.8 else (-1.5 if blue_pos[2] > 4.5 else 0)
        escape_dir /= np.linalg.norm(escape_dir) + 1e-6
        self._set_linear_velocity(self.blue_id, escape_dir * (BLUE_SPEED_LIMIT * blue_ratio))

    # ---------- 步进（包含 CBF 安全层）----------
    def step(self, actions):
        self.step_count += 1
        b_before = self.data.xpos[self.blue_id].copy()
        r_before = [self.data.xpos[rid].copy() for rid in self.red_ids]

        # 应用 CBF 安全层
        for i, rid in enumerate(self.red_ids):
            if self.agent_dead[i]:
                self._set_linear_velocity(rid, np.zeros(3)); continue
            req = np.clip(actions[i], -1.0, 1.0) * RED_SPEED_LIMIT
            if b_before[2] > self.data.xpos[rid][2] + 0.5:
                req[2] = max(req[2], 1.0)
            safe_vel = self._project_velocity_against_surfaces(self.data.xpos[rid], req, agent_idx=i, red_positions=r_before)
            self._set_linear_velocity(rid, safe_vel)

        self._blue_fixed_policy()
        mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        _, _, _, cap_rad, _ = self.curriculum.get_stage_config()
        captured = False
        for rid in self.red_ids:
            if np.linalg.norm(self.data.xpos[rid] - self.data.xpos[self.blue_id]) <= cap_rad:
                captured = True
                break
        dones = np.array([captured or self.step_count >= MAX_STEPS] * NUM_AGENTS, dtype=bool)
        return obs, dones, captured

# ==========================================
# 可视化主程序
# ==========================================
def main():
    TEST_STAGE = 35  # 修改为阶段35
    MODEL_NAME = "mappo_stage_21_ultra7_master_v2_best"  # 加载 last 模型
    VEC_NORM_NAME = "vec_normalize_stage_21_ultra7_master_v2_best"  # 对应的归一化文件

    print(f"🚀 可视化阶段 {TEST_STAGE}，模型：{MODEL_NAME}")
    env = MultiChaseMasterEnv()
    env.curriculum.stage = TEST_STAGE

    model_path = os.path.join(MODEL_DIR, MODEL_NAME)
    vec_norm_path = os.path.join(MODEL_DIR, VEC_NORM_NAME)

    if not os.path.exists(model_path + ".zip"):
        print(f"❌ 未找到模型文件: {model_path}.zip")
        return
    if not os.path.exists(vec_norm_path + ".pkl"):
        print(f"❌ 未找到归一化文件: {vec_norm_path}.pkl")
        return

    class DummyVecEnv:
        def __init__(self, env):
            self.env = env
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(env.TOTAL_OBS_DIM,), dtype=np.float32)
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
            self.num_envs = NUM_AGENTS
            self.render_mode = None

    dummy_env = DummyVecEnv(env)
    vec_norm = VecNormalize.load(vec_norm_path + ".pkl", dummy_env)
    vec_norm.training = False

    model = PPO.load(model_path)

    with viewer.launch_passive(env.model, env.data) as v:
        v.cam.azimuth = 90
        v.cam.elevation = -60
        v.cam.distance = 25
        v.cam.lookat = [0, 0, 0]

        obs = env.reset()
        episode = 0
        total_success = 0

        while v.is_running():
            norm_obs = vec_norm.normalize_obs(obs)
            actions = [model.predict(o, deterministic=True)[0] for o in norm_obs]
            actions = np.array(actions)

            obs, dones, captured = env.step(actions)

            blue_pos = env.data.xpos[env.blue_id]
            min_dist = min(np.linalg.norm(env.data.xpos[rid] - blue_pos) for rid in env.red_ids)
            cap_rad = env.curriculum.get_stage_config()[3]

            status = "成功" if captured else "追击中"
            print(f"\r阶段{TEST_STAGE} | 步数:{env.step_count}/{MAX_STEPS} | {status} | 最近距离:{min_dist:.3f}m (阈值:{cap_rad}m)", end="")

            if dones[0]:
                episode += 1
                if captured:
                    total_success += 1
                    print(f"\n✅ 捕获成功! 步数:{env.step_count}")
                else:
                    print(f"\n❌ 超时失败! 最近距离:{min_dist:.3f}m")
                obs = env.reset()

            v.sync()
            time.sleep(PLAYBACK_DELAY)

    print(f"\n🎉 共运行 {episode} 回合，成功率: {total_success/max(1,episode)*100:.1f}%")

if __name__ == "__main__":
    main()