import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.vec_env.base_vec_env import VecEnv
from stable_baselines3.common.callbacks import BaseCallback

# ==========================================
# 1. CONSTANTS
# ==========================================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT_DIR, "model")
GRAPH_DIR = os.path.join(ROOT_DIR, "graph")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)

MAX_OBSTACLES = 12
NUM_AGENTS = 3
MAX_STEPS = 800
RED_SPEED_LIMIT = 2.0
BLUE_SPEED_LIMIT = RED_SPEED_LIMIT * 0.7

# ==========================================
# 2. MUJOCO XML
# ==========================================
def generate_base_xml():
    obstacles_xml = ""
    for i in range(MAX_OBSTACLES):
        obstacles_xml += f'''
        <body name="obs_{i}" pos="0 0 -50">
            <geom type="box" size="1 1 1" rgba="0.35 0.35 0.4 1" friction="0.8 0.05 0.01" conaffinity="1" contype="1"/>
        </body>'''

    pursuer_xml = ""
    for i in range(NUM_AGENTS):
        pursuer_xml += f'''
        <body name="red_{i}" pos="{-5 + i*2} -5 0.5">
            <freejoint/>
            <geom type="sphere" size="0.35" rgba="1.0 0.0 0.0 1" conaffinity="1" contype="1" mass="0.5"/>
        </body>'''

    return f"""
    <mujoco model="mappo_pursuit_v3_21_fixes">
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
                <geom type="sphere" size="0.35" rgba="0.0 0.0 1.0 1" conaffinity="1" contype="1" mass="0.5"/>
            </body>
        </worldbody>
    </mujoco>
    """

# ==========================================
# 3. CURRICULUM MANAGER (23 STAGES)
# ==========================================
class CurriculumManager:
    def __init__(self):
        self.stage = 1
        self.max_stage = 23

    def get_stage_config(self):
        configs = {
            1:  (False, 0,  5.0, 4.0, 0.0),
            2:  (False, 0,  6.0, 4.0, 0.0),
            3:  (False, 0,  6.0, 3.5, 0.0),
            4:  (False, 0,  6.0, 3.0, 0.0),
            5:  (False, 0,  6.0, 2.0, 0.0),
            6:  (False, 1,  6.0, 2.0, 0.0),
            7:  (False, 2,  6.0, 1.8, 0.0),
            8:  (False, 4,  6.0, 1.5, 0.0),
            9:  (True,  4,  6.0, 1.5, 0.1),
            10: (True,  4,  6.0, 1.5, 0.2),
            11: (True,  4,  6.0, 1.5, 0.3),
            12: (True,  6,  6.0, 1.5, 0.3),
            13: (True,  4,  6.0, 1.4, 0.3),
            14: (True,  5,  6.0, 1.4, 0.3),
            15: (True,  5,  6.0, 1.3, 0.3),
            16: (True,  6,  6.0, 1.3, 0.3),   # 15.5
            17: (True,  6,  6.0, 1.2, 0.3),   # 当前阶段
            18: (True,  8,  6.0, 1.2, 0.3),
            19: (True,  8,  6.0, 1.0, 0.3),
            20: (True,  8,  6.0, 1.0, 0.4),
            21: (True,  12, 6.0, 1.0, 0.5),
            22: (True,  12, 6.0, 0.6, 0.6),
            23: (True,  12, 6.0, 0.5, 0.7),
        }
        return configs.get(self.stage, configs[self.max_stage])

# ==========================================
# 4. MASTER ENVIRONMENT (FIXES: AABB, WALL/Z-AXIS REWARDS)
# ==========================================
class MultiChaseMasterEnv:
    def __init__(self):
        self.xml = generate_base_xml()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)

        self.curriculum = CurriculumManager()
        self.red_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"red_{i}") for i in range(NUM_AGENTS)]
        self.blue_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "blue")
        self.obs_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obs_{i}") for i in range(MAX_OBSTACLES)]

        self.step_count = 0
        self.prev_dist = [0.0] * NUM_AGENTS
        self.stall_steps = [0] * NUM_AGENTS
        self.ever_in_capture_zone = [False] * NUM_AGENTS

        self.LIDAR_RAYS = 16
        self.LOCAL_DIM = 3 + 3 + 3 + 2 + self.LIDAR_RAYS + 6 + 2
        self.GLOBAL_DIM = (NUM_AGENTS * 6) + 6 + (MAX_OBSTACLES * 3)
        self.TOTAL_OBS_DIM = self.LOCAL_DIM + self.GLOBAL_DIM

    # ---- Helper: AABB overlap check ----
    def _aabb_overlap(self, pos1, size1, pos2, size2, margin=0.5):
        for d in range(3):
            if abs(pos1[d] - pos2[d]) < (size1[d] + size2[d] + margin):
                return True
        return False

    # ---- LiDAR and Obs (unchanged) ----
    def _get_lidar_data(self, ego_pos):
        lidar = []
        geomid = np.array([-1], dtype=np.int32)
        max_range = 10.0
        for angle in np.linspace(0, 2*np.pi, 8, endpoint=False):
            vec = np.array([np.cos(angle), np.sin(angle), 0.0])
            dist = mujoco.mj_ray(self.model, self.data, ego_pos, vec, None, 1, -1, geomid)
            lidar.append(dist if 0 < dist < max_range else max_range)
        z_up, xy_up = np.sin(np.pi/4), np.cos(np.pi/4)
        for angle in np.linspace(0, 2*np.pi, 4, endpoint=False):
            vec = np.array([xy_up * np.cos(angle), xy_up * np.sin(angle), z_up])
            dist = mujoco.mj_ray(self.model, self.data, ego_pos, vec, None, 1, -1, geomid)
            lidar.append(dist if 0 < dist < max_range else max_range)
        for angle in np.linspace(0, 2*np.pi, 4, endpoint=False):
            vec = np.array([xy_up * np.cos(angle), xy_up * np.sin(angle), -z_up])
            dist = mujoco.mj_ray(self.model, self.data, ego_pos, vec, None, 1, -1, geomid)
            lidar.append(dist if 0 < dist < max_range else max_range)
        return np.array(lidar) / max_range

    def _get_obs(self):
        red_states = []
        for rid in self.red_ids:
            red_states.extend(self.data.xpos[rid])
            red_states.extend(self.data.cvel[rid][:3])
        blue_state = list(self.data.xpos[self.blue_id]) + list(self.data.cvel[self.blue_id][:3])
        obs_state = []
        for oid in self.obs_ids:
            obs_state.extend(self.data.xpos[oid])
        global_state = np.array(red_states + blue_state + obs_state, dtype=np.float32)

        multi_obs = []
        blue_pos = self.data.xpos[self.blue_id]
        blue_vel = self.data.cvel[self.blue_id][:3]

        for i, rid in enumerate(self.red_ids):
            ego_pos = self.data.xpos[rid]
            ego_vel = self.data.cvel[rid][:3]
            ego_quat = self.data.xquat[rid]

            rel_pos = (blue_pos - ego_pos) / 10.0
            rel_vel = (blue_vel - ego_vel) / 5.0
            dist_to_blue = np.linalg.norm(blue_pos - ego_pos)

            team_rel = []
            for j, orid in enumerate(self.red_ids):
                if i != j:
                    team_rel.extend((self.data.xpos[orid] - ego_pos) / 10.0)

            lidar = self._get_lidar_data(ego_pos)

            qw, qx, qy, qz = ego_quat
            sin_yaw = 2.0 * (qw * qz + qx * qy)
            cos_yaw = 1.0 - 2.0 * (qy * qy + qz * qz)
            norm = np.sqrt(sin_yaw**2 + cos_yaw**2) + 1e-8
            sin_yaw /= norm
            cos_yaw /= norm

            local_obs = np.concatenate([
                rel_pos, rel_vel, ego_vel,
                [dist_to_blue / 10.0, self.step_count / MAX_STEPS],
                lidar,
                team_rel,
                [sin_yaw, cos_yaw]
            ]).astype(np.float32)

            agent_full_obs = np.concatenate([local_obs, global_state])
            multi_obs.append(agent_full_obs)

        return np.array(multi_obs)

    def _check_agent_collision(self, agent_body_id):
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            body1 = self.model.geom_bodyid[contact.geom1]
            body2 = self.model.geom_bodyid[contact.geom2]
            if agent_body_id in (body1, body2):
                other = body1 if body2 == agent_body_id else body2
                if other in self.obs_ids or other == 0:   # 0 is world (walls, floor, ceiling)
                    return True
        return False

    def reset(self):
        self.step_count = 0
        self.stall_steps = [0] * NUM_AGENTS
        self.ever_in_capture_zone = [False] * NUM_AGENTS
        mujoco.mj_resetData(self.model, self.data)
        _, num_obs, min_dist, _, _ = self.curriculum.get_stage_config()

        def set_agent_pos(body_id, pos):
            jnt_id = self.model.body_jntadr[body_id]
            qpos_adr = self.model.jnt_qposadr[jnt_id]
            self.data.qpos[qpos_adr : qpos_adr+3] = pos

        blue_start = np.random.uniform([-7, -7, 0.5], [7, 7, 3])
        set_agent_pos(self.blue_id, blue_start)

        for rid in self.red_ids:
            while True:
                pos = np.random.uniform([-8, -8, 0.5], [8, 8, 3])
                if np.linalg.norm(pos - blue_start) > min_dist:
                    set_agent_pos(rid, pos)
                    break

        # ---- 障碍物生成（AABB严格检测） ----
        obstacle_data = []  # 存储已放置的障碍物信息
        for i in range(MAX_OBSTACLES):
            obs_body_id = self.obs_ids[i]
            geom_id = self.model.body_geomadr[obs_body_id]
            if i < num_obs:
                size = np.random.uniform([0.8, 0.8, 0.6], [2.2, 2.2, 1.8])
                self.model.geom_size[geom_id] = size
                safe_pos = False
                for _ in range(100):  # 增加尝试次数
                    pos = np.random.uniform([-6, -6, size[2]], [6, 6, 4])
                    # 检查与蓝车/红车的距离
                    if np.linalg.norm(pos[:2] - blue_start[:2]) < 2.5:
                        continue
                    red_dist_ok = True
                    for rid in self.red_ids:
                        if np.linalg.norm(pos[:2] - self.data.xpos[rid][:2]) < 2.5:
                            red_dist_ok = False
                            break
                    if not red_dist_ok:
                        continue
                    # 检查与已放置障碍物的AABB重叠
                    overlap = False
                    for obs in obstacle_data:
                        if self._aabb_overlap(pos, size, obs['pos'], obs['size']):
                            overlap = True
                            break
                    if not overlap:
                        obstacle_data.append({'pos': pos, 'size': size})
                        self.model.body_pos[obs_body_id] = pos
                        self.model.geom_contype[geom_id] = 1
                        self.model.geom_conaffinity[geom_id] = 1
                        safe_pos = True
                        break
                if not safe_pos:
                    # 找不到安全位置则隐藏
                    self.model.body_pos[obs_body_id] = np.array([0, 0, -50.0])
                    self.model.geom_contype[geom_id] = 0
                    self.model.geom_conaffinity[geom_id] = 0
            else:
                self.model.body_pos[obs_body_id] = np.array([0, 0, -50.0])
                self.model.geom_contype[geom_id] = 0
                self.model.geom_conaffinity[geom_id] = 0

        mujoco.mj_forward(self.model, self.data)
        for i, rid in enumerate(self.red_ids):
            self.prev_dist[i] = np.linalg.norm(self.data.xpos[self.blue_id] - self.data.xpos[rid])
        return self._get_obs()

    def _blue_fixed_policy(self):
        blue_moving, _, _, _, blue_ratio = self.curriculum.get_stage_config()
        if not blue_moving:
            return
        blue_pos = self.data.xpos[self.blue_id]
        escape_dir = np.zeros(3)
        for rid in self.red_ids:
            vec = blue_pos - self.data.xpos[rid]
            escape_dir += vec / (np.linalg.norm(vec) + 1e-6)
        if blue_pos[0] > 8: escape_dir[0] -= 1
        if blue_pos[0] < -8: escape_dir[0] += 1
        if blue_pos[1] > 8: escape_dir[1] -= 1
        if blue_pos[1] < -8: escape_dir[1] += 1
        if blue_pos[2] > 4.5: escape_dir[2] -= 1
        if blue_pos[2] < 0.8: escape_dir[2] += 1
        escape_dir = escape_dir / (np.linalg.norm(escape_dir) + 1e-6)
        blue_jnt = self.model.body_jntadr[self.blue_id]
        blue_dof = self.model.jnt_dofadr[blue_jnt]
        self.data.qvel[blue_dof : blue_dof+3] = escape_dir * (BLUE_SPEED_LIMIT * blue_ratio)

    # ---- Surround field (unchanged) ----
    def _calc_red_surround_vector(self, rid, blue_pos, blue_vel):
        ego_pos = self.data.xpos[rid]
        diff = ego_pos - blue_pos
        dist = np.linalg.norm(diff)
        if dist < 1e-6:
            return np.zeros(3)
        direction = diff / dist
        vel = self.data.cvel[rid][:3]
        speed = np.linalg.norm(vel)
        f_dist = np.exp(-dist / 3.0)
        w_role = 1.0
        if speed > 0.2:
            vel_unit = vel / speed
            pos_dot = np.dot(vel_unit, direction)
            if pos_dot > 0.7:
                w_role = 1.5
            elif pos_dot < -0.3:
                w_role = 0.2
        else:
            if dist < 2.0:
                w_role = 1.8
        return direction * (1.0 * w_role * f_dist)

    def _calc_obs_surround_vector(self, obs_body_id, blue_pos, blue_vel):
        geom_id = self.model.body_geomadr[obs_body_id]
        if geom_id < 0:
            return np.zeros(3)
        obs_pos = self.data.xpos[obs_body_id]
        diff = obs_pos - blue_pos
        dist = np.linalg.norm(diff)
        if dist < 1e-6:
            return np.zeros(3)
        direction = diff / dist
        size = self.model.geom_size[geom_id]
        volume = size[0] * size[1] * size[2]
        w_size = volume / 5.0
        f_dist = np.exp(-dist / 3.0)
        w_blocking = 1.0
        if np.linalg.norm(blue_vel) > 0.15:
            blue_dir = blue_vel / np.linalg.norm(blue_vel)
            if np.dot(blue_dir, direction) > -0.5:
                w_blocking = 1.5
        return direction * (w_size * f_dist * w_blocking)

    def _calc_wall_surround_vector(self, wall_name, blue_pos):
        wall_params = {
            'wall_n':  (0, 10.0, [0.0, -1.0, 0.0]),
            'wall_s':  (0, -10.0, [0.0, 1.0, 0.0]),
            'wall_e':  (10.0, 0, [-1.0, 0.0, 0.0]),
            'wall_w':  (-10.0, 0, [1.0, 0.0, 0.0]),
        }
        if wall_name not in wall_params:
            return np.zeros(3)
        coord, wall_pos_val, direction = wall_params[wall_name]
        if direction[0] != 0:
            d_wall = abs(blue_pos[0] - wall_pos_val)
        elif direction[1] != 0:
            d_wall = abs(blue_pos[1] - wall_pos_val)
        else:
            d_wall = 1e6
        if d_wall < 1.0:
            g_dist = (1.0 - d_wall / 1.0) ** 2
        else:
            g_dist = 0.0
        return np.array(direction) * (2.0 * g_dist)

    def _calc_surround_score(self, blue_pos, blue_vel):
        future_blue_pos = blue_pos + blue_vel * 0.3
        S = np.zeros(3)
        for rid in self.red_ids:
            S += self._calc_red_surround_vector(rid, future_blue_pos, blue_vel)
        num_obs = self.curriculum.get_stage_config()[1]
        for i in range(num_obs):
            obs_body_id = self.obs_ids[i]
            pos = self.data.xpos[obs_body_id]
            if pos[2] < -10:
                continue
            S += self._calc_obs_surround_vector(obs_body_id, future_blue_pos, blue_vel)
        for wall_name in ['wall_n', 'wall_s', 'wall_e', 'wall_w']:
            S += self._calc_wall_surround_vector(wall_name, future_blue_pos)
        return 1.0 / (1.0 + np.linalg.norm(S))

    # ---- MAIN STEP (REWARDS WITH Z-AXIS & WALL FIXES) ----
    def step(self, actions):
        self.step_count += 1

        # 获取蓝车位置，用于Z轴增强
        blue_pos = self.data.xpos[self.blue_id]

        for i, rid in enumerate(self.red_ids):
            target_vel = np.clip(actions[i], -1.0, 1.0) * RED_SPEED_LIMIT
            # Z轴增强：如果蓝车高于红车，鼓励向上
            if blue_pos[2] > self.data.xpos[rid][2] + 0.3:
                target_vel[2] = max(target_vel[2], 1.0)  # 至少给一个向上的速度分量
            jnt_id = self.model.body_jntadr[rid]
            dof_adr = self.model.jnt_dofadr[jnt_id]
            self.data.qvel[dof_adr : dof_adr+3] = target_vel

        self._blue_fixed_policy()
        mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        _, _, _, cap_rad, _ = self.curriculum.get_stage_config()

        blue_pos = self.data.xpos[self.blue_id]
        blue_vel = self.data.cvel[self.blue_id][:3]

        rewards = np.zeros(NUM_AGENTS)
        dones = np.zeros(NUM_AGENTS, dtype=bool)
        captured = False
        timed_out = False

        red_distances = [np.linalg.norm(self.data.xpos[rid] - blue_pos) for rid in self.red_ids]
        min_red_dist = min(red_distances)

        surround_score = self._calc_surround_score(blue_pos, blue_vel)
        if min_red_dist < 3.0:
            surround_coeff = 2.0 + (3.0 - min_red_dist) * 0.3
        else:
            surround_coeff = 1.0
        surround_enable_ratio = max(0.0, 1.0 - min_red_dist / 6.0)
        team_surround_reward = surround_coeff * surround_score * surround_enable_ratio

        for i, rid in enumerate(self.red_ids):
            ego_pos = self.data.xpos[rid]
            dist = np.linalg.norm(blue_pos - ego_pos)

            lookahead_time = np.clip(0.8 * (dist / 5.0), 0.1, 0.8)
            future_blue_pos = blue_pos + blue_vel * lookahead_time
            future_dist = np.linalg.norm(future_blue_pos - ego_pos)
            dir_to_future = (future_blue_pos - ego_pos) / (future_dist + 1e-6)

            lidar_data = obs[i][11:27]
            min_lidar = np.min(lidar_data)

            df = self.prev_dist[i] - dist
            if df > 0:
                reward = df * 50.0
            else:
                reward = df * 15.0

            vel = self.data.cvel[rid][:3]
            speed = np.linalg.norm(vel)
            rel_vel = vel - blue_vel
            closing_speed = np.dot(rel_vel, dir_to_future)
            if closing_speed > 0:
                reward += closing_speed * 8.0
            else:
                reward += closing_speed * 2.0

            # 预判拦截奖励
            if speed > 0.2:
                vel_dir = vel / speed
                future_align = np.dot(vel_dir, dir_to_future)
                if future_align > 0.95:
                    reward += 2.0

            if speed > 0.15:
                vel_unit = vel / speed
                alignment = np.dot(vel_unit, dir_to_future)
            else:
                alignment = 0.0
            if alignment > 0.5:
                reward += alignment * 5.0

            # 近距离减速奖励
            if dist < 2.0:
                optimal_speed = np.clip(dist * 0.8, 0.3, 1.5)
                speed_penalty = abs(speed - optimal_speed) * 3.0
                reward -= speed_penalty

            # 高度匹配奖励 (new)
            height_diff = abs(blue_pos[2] - ego_pos[2])
            if dist < 4.0:
                reward -= height_diff * 2.0

            # 墙壁距离预警 (new)
            dist_to_wall_x = min(ego_pos[0] + 10, 10 - ego_pos[0])
            dist_to_wall_y = min(ego_pos[1] + 10, 10 - ego_pos[1])
            min_wall_dist = min(dist_to_wall_x, dist_to_wall_y)
            if min_wall_dist < 3.0:
                reward -= 2.0 * (3.0 - min_wall_dist) * 0.1  # 贴近墙壁惩罚

            # 避障惩罚：捕获距离内完全取消软惩罚
            if dist < cap_rad:
                obstacle_penalty_scale = 0.0
            else:
                obstacle_penalty_scale = 0.3 if dist < 2.0 else 1.0
            if min_lidar < 0.25:
                reward -= 0.5 * obstacle_penalty_scale
            if min_lidar < 0.12:
                reward -= 5.0 * (0.12 - min_lidar) * obstacle_penalty_scale

            front_cone = min(lidar_data[0], lidar_data[1], lidar_data[15])
            left_cone  = min(lidar_data[11], lidar_data[12], lidar_data[13])
            right_cone = min(lidar_data[3], lidar_data[4], lidar_data[5])
            if left_cone < 0.4 and right_cone < 0.4 and front_cone > 0.6:
                reward += 0.8

            dir_penalty = 0.0
            for j, orid in enumerate(self.red_ids):
                if i != j:
                    other_pos = self.data.xpos[orid]
                    team_dist = np.linalg.norm(ego_pos - other_pos)
                    if team_dist < 1.0:
                        reward -= 1.5 * (1.0 - team_dist)
                    if team_dist < 3.0:
                        vel_j = self.data.cvel[orid][:3]
                        speed_j = np.linalg.norm(vel_j)
                        if speed > 0.3 and speed_j > 0.3:
                            cos_sim = np.dot(vel, vel_j) / (speed * speed_j)
                            if cos_sim > 0.85:
                                dir_penalty += (cos_sim - 0.85) * 4.0
            reward -= dir_penalty

            if abs(df) < 0.02 and dist > cap_rad:
                self.stall_steps[i] += 1
            else:
                self.stall_steps[i] = 0
            if self.stall_steps[i] > 80:
                reward -= 0.5

            reward -= 0.2

            close_range = 1.5
            if cap_rad < dist <= cap_rad + close_range:
                proximity = (cap_rad + close_range - dist) / close_range
                reward += 4.0 * proximity * proximity

            # 碰撞惩罚大幅提高
            collided = self._check_agent_collision(rid)
            if collided:
                reward -= 100.0   # 原为-20

            rewards[i] = reward
            self.prev_dist[i] = dist

            if dist <= cap_rad and not self.ever_in_capture_zone[i]:
                rewards[i] += 300.0
                self.ever_in_capture_zone[i] = True

            if dist <= cap_rad:
                captured = True

        avg_reward = np.sum(rewards) / NUM_AGENTS
        for i in range(NUM_AGENTS):
            rewards[i] = 0.6 * rewards[i] + 0.4 * avg_reward
            rewards[i] += team_surround_reward

        if captured:
            rewards += 1500.0
            dones = np.ones(NUM_AGENTS, dtype=bool)

        if self.step_count >= MAX_STEPS:
            timed_out = True
            dones = np.ones(NUM_AGENTS, dtype=bool)

        if timed_out and not captured:
            rewards -= 2000.0

        infos = [{"is_success": captured} for _ in range(NUM_AGENTS)]
        return obs, rewards, dones, infos


# ==========================================
# 5. SB3 VEC ENV WRAPPER
# ==========================================
class MAPPOVecEnv(VecEnv):
    def __init__(self, master_env):
        self.master = master_env
        obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(master_env.TOTAL_OBS_DIM,), dtype=np.float32)
        act_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        super().__init__(NUM_AGENTS, obs_space, act_space)

    def reset(self):
        return self.master.reset()
    def step_async(self, actions):
        self.actions = actions
    def step_wait(self):
        obs, rewards, dones, infos = self.master.step(self.actions)
        if all(dones):
            for i in range(NUM_AGENTS):
                infos[i]["terminal_observation"] = obs[i].copy()
            obs = self.master.reset()
        return obs, rewards, dones, infos
    def close(self): pass
    def get_attr(self, attr_name, indices=None):
        return [getattr(self.master, attr_name, None) for _ in range(NUM_AGENTS)]
    def set_attr(self, attr_name, value, indices=None):
        setattr(self.master, attr_name, value)
    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        method = getattr(self.master, method_name, None)
        if method:
            return [method(*method_args, **method_kwargs) for _ in range(NUM_AGENTS)]
        return [None] * NUM_AGENTS
    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * NUM_AGENTS


# ==========================================
# 6. CALLBACK (保持原样)
# ==========================================
class CurriculumCallback(BaseCallback):
    def __init__(self, master_env, check_freq=1000, plateau_checks=15, min_improvement=0.05, verbose=0):
        super().__init__(verbose)
        self.master_env = master_env
        self.check_freq = check_freq
        self.plateau_checks = plateau_checks
        self.min_improvement = min_improvement

        self.episode_count = 0
        self.history_sr = []
        self.history_rew = []
        self.current_ep_rewards = [0.0] * NUM_AGENTS
        self.consecutive_pass = 0
        self.stage_start_timesteps = 0
        self.stage_sr_history = []
        self.global_best_sr = -1.0

    def _save_best_model(self, stage):
        path = os.path.join(MODEL_DIR, f"mappo_stage_{stage}_best")
        self.model.save(path)
        if isinstance(self.training_env, VecNormalize):
            vec_path = os.path.join(MODEL_DIR, f"vec_normalize_stage_{stage}_best")
            self.training_env.save(vec_path)

    def _get_required(self, stage):
        if stage <= 7:
            return 0.9, 3
        if stage in [13, 14, 15, 16, 17]:
            return 0.8, 1
        return 0.8, 3

    def _on_step(self) -> bool:
        if self.stage_start_timesteps == 0:
            self.stage_start_timesteps = self.num_timesteps

        if self.num_timesteps > 0 and self.num_timesteps % 10000 == 0:
            print(f"⏳ [Heartbeat] Timesteps: {self.num_timesteps} | Episodes: {self.episode_count} | Stage Best SR: {self.global_best_sr*100:.1f}%")

        for i in range(NUM_AGENTS):
            self.current_ep_rewards[i] += self.locals['rewards'][i]

        for i, info in enumerate(self.locals.get("infos", [])):
            if self.locals['dones'][i]:
                if i == 0:
                    self.episode_count += 1
                    is_success = 1.0 if info.get("is_success") else 0.0
                    avg_team_reward = np.mean(self.current_ep_rewards)
                    self.history_sr.append(is_success)
                    self.history_rew.append(avg_team_reward)

                    if self.episode_count % self.check_freq == 0:
                        avg_sr = np.mean(self.history_sr)
                        avg_rew = np.mean(self.history_rew)
                        current_stage = self.master_env.curriculum.stage
                        current_stage_steps = self.num_timesteps - self.stage_start_timesteps

                        self.stage_sr_history.append(avg_sr)

                        if avg_sr > self.global_best_sr:
                            self.global_best_sr = avg_sr
                            self._save_best_model(current_stage)
                            print(f"💾 New best model saved! SR: {avg_sr*100:.2f}%")

                        threshold, required = self._get_required(current_stage)

                        if avg_sr >= threshold:
                            self.consecutive_pass += 1
                        else:
                            self.consecutive_pass = 0

                        print(f"\n{'='*50}")
                        print(f"📊 Stage {current_stage} | Episodes {self.episode_count}")
                        print(f"📈 Current SR: {avg_sr*100:.2f}% | Avg Reward: {avg_rew:.2f}")
                        print(f"🏆 Stage Best SR: {self.global_best_sr*100:.2f}%")
                        print(f"🎯 Threshold: {threshold*100:.0f}% | Consecutive: {self.consecutive_pass}/{required}")
                        print(f"🕒 Stage Steps: {current_stage_steps}")
                        print(f"{'='*50}\n")

                        if len(self.stage_sr_history) >= self.plateau_checks:
                            recent = self.stage_sr_history[-self.plateau_checks:]
                            sr_max = max(recent)
                            sr_min = min(recent)
                            if (sr_max - sr_min) < self.min_improvement:
                                print(f"🛑 Stage {current_stage} plateau detected. Stopping.")
                                return False

                        if self.consecutive_pass >= required and current_stage < self.master_env.curriculum.max_stage:
                            print(f"✅ Stage {current_stage} completed! Advancing.")
                            self.model.save(os.path.join(MODEL_DIR, f"mappo_stage_{current_stage}_final"))
                            if isinstance(self.training_env, VecNormalize):
                                self.training_env.save(os.path.join(MODEL_DIR, f"vec_normalize_stage_{current_stage}_final"))
                            self.master_env.curriculum.stage += 1
                            self.consecutive_pass = 0
                            self.stage_start_timesteps = self.num_timesteps
                            self.stage_sr_history = []
                            self.global_best_sr = -1.0

                        elif current_stage >= self.master_env.curriculum.max_stage:
                            print(f"🎉 All stages completed!")
                            return False

                        self.history_sr = []
                        self.history_rew = []

                self.current_ep_rewards[i] = 0.0
        return True


# ==========================================
# 7. MAIN (加载 stage 17 best 模型，从阶段17继续训练)
# ==========================================
if __name__ == "__main__":
    START_STAGE = 17
    LOAD_STAGE = 17   # 加载 best 模型

    print(f"🚀 Resuming MAPPO training on Stage {START_STAGE} with obstacle/wall/Z-axis fixes")
    print(f"📥 Loading mappo_stage_{LOAD_STAGE}_best model")

    master_env = MultiChaseMasterEnv()
    master_env.curriculum.stage = START_STAGE

    vec_env = MAPPOVecEnv(master_env)

    vec_norm_path = os.path.join(MODEL_DIR, f"vec_normalize_stage_{LOAD_STAGE}_best.pkl")
    model_path = os.path.join(MODEL_DIR, f"mappo_stage_{LOAD_STAGE}_best.zip")

    if os.path.exists(vec_norm_path):
        print(f"📥 Loading VecNormalize from {vec_norm_path}")
        vec_env = VecNormalize.load(vec_norm_path, vec_env)
        vec_env.training = True
        vec_env.norm_reward = False
    else:
        print(f"⚠️ Warning: {vec_norm_path} not found! Initializing new one.")
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False, clip_obs=10.)

    custom_objects = {
        "learning_rate": 7e-5,
        "n_steps": 2048,
        "batch_size": 512,
        "ent_coef": 0.01,
        "clip_range": 0.2,
    }

    if os.path.exists(model_path):
        print(f"📥 Loading Model from {model_path}")
        model = PPO.load(model_path, env=vec_env, custom_objects=custom_objects)
    else:
        print(f"⚠️ Warning: {model_path} not found! Check file path.")
        exit(1)

    model.num_timesteps = 0
    master_env.step_count = 0

    callback = CurriculumCallback(master_env, check_freq=1000, plateau_checks=15, min_improvement=0.05)

    try:
        model.learn(total_timesteps=int(1e12), callback=callback, reset_num_timesteps=False)
    except KeyboardInterrupt:
        print("\n🛑 Training manually interrupted, saving model...")
        model.save(os.path.join(MODEL_DIR, "mappo_manual_stop.zip"))
        if isinstance(vec_env, VecNormalize):
            vec_env.save(os.path.join(MODEL_DIR, "vec_normalize_manual_stop.pkl"))

    print("🎉 Training completed.")