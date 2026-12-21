import os
import time
import mujoco
from mujoco import viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from train import (
    EscapeMasterEnv,
    MODEL_DIR,
    OUTPUT_TAG,
    RED_MODEL_NAME,
    RED_VECNORM_NAME,
    BLUE_TOTAL_OBS_DIM,
    RED_TOTAL_OBS_DIM,
    START_STAGE,
    MAX_STEPS,
    MAX_OBSTACLES,
    EMERGENCY_THRESHOLD,
    DANGER_THRESHOLD,
    ESCAPE_SURVIVAL_COEF,
    ESCAPE_SURVIVAL_MAX,
    RED_CONTACT_SLOWDOWN_RATIO,
    RED_CONTACT_SLOWDOWN_STEPS,
    SEPARATION_TARGET_DIST,
    EscapeCurriculum,
    BLUE_SPEED_LIMIT,
    WALL_INNER_CENTER_LIMIT,
    SAFETY_RATIO_THRESHOLD,
    WALL_DANGER_DIST,
    WALL_DANGER_THREAT_MIN,
)

PLAYBACK_DELAY = 0.02
TEST_STAGE = 9
TEST_MODEL = "best"

# 诊断参数
DIAG_WALL_MIN_THRESHOLD = 1.0
DIAG_MIN_DIST_THRESHOLD = 1.5
DIAG_ACTION_MAG_THRESHOLD = 0.15
DIAG_REQUESTED_HIGH = 0.5
DIAG_ACTUAL_LOW = 0.1
DIAG_VERBOSE = False

# 区域划分阈值
ZONE_CORNER_WALL_MAX = 1.2      # 墙距 < 1.2 视为"墙角/墙边"
ZONE_CENTER_WALL_MIN = 4.0      # 墙距 > 4.0 视为"中心区"

from gymnasium import spaces


class DummyVecEnv:
    def __init__(self, obs_dim):
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(obs_dim,), dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32,
        )
        self.num_envs = 1
        self.render_mode = None


def _stage_tuple(cur):
    return cur.get_stage_config()


def _print_stage_info(stage):
    cur = EscapeCurriculum(stage=stage)
    blue_ratio, num_reds, alpha, num_obs, threshold = _stage_tuple(cur)
    print(f"阶段配置 Stage={stage}:")
    print(f"  蓝球速度比例 = {blue_ratio:.2f}")
    print(f"  红球数量     = {num_reds}")
    print(f"  红球规则权重 = {alpha:.2f}")
    print(f"  障碍物请求数 = {num_obs}")
    print(f"  评估阈值     = {threshold:.3f}")


def _compute_wall_min(blue_pos):
    return float(min(
        WALL_INNER_CENTER_LIMIT - float(blue_pos[0]),
        WALL_INNER_CENTER_LIMIT + float(blue_pos[0]),
        WALL_INNER_CENTER_LIMIT - float(blue_pos[1]),
        WALL_INNER_CENTER_LIMIT + float(blue_pos[1]),
    ))


def _compute_wall_second(blue_pos):
    dists = sorted([
        WALL_INNER_CENTER_LIMIT - float(blue_pos[0]),
        WALL_INNER_CENTER_LIMIT + float(blue_pos[0]),
        WALL_INNER_CENTER_LIMIT - float(blue_pos[1]),
        WALL_INNER_CENTER_LIMIT + float(blue_pos[1]),
    ])
    return float(dists[1])


def _compute_safety_ratio(blue_pos, min_dist):
    wd = max(_compute_wall_min(blue_pos), 1e-3)
    if not np.isfinite(min_dist):
        return 0.0
    return float(min_dist / wd)


def _zone_name(blue_pos):
    wm = _compute_wall_min(blue_pos)
    ws = _compute_wall_second(blue_pos)
    if wm < ZONE_CORNER_WALL_MAX and ws < ZONE_CORNER_WALL_MAX:
        return "角落"
    if wm < ZONE_CORNER_WALL_MAX:
        return "墙边"
    if wm > ZONE_CENTER_WALL_MIN:
        return "中心"
    return "中间"


def _diagnose_projection(env, action):
    blue_ratio, _, _, _, _ = env.curriculum.get_stage_config()
    blue_speed_limit = BLUE_SPEED_LIMIT * blue_ratio
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    policy_action_mag = float(np.linalg.norm(a))
    requested_vel = a * blue_speed_limit
    requested_blue_speed = float(np.linalg.norm(requested_vel))
    try:
        safe_vel = env._project_velocity_against_surfaces(
            env.data.xpos[env.blue_id],
            requested_vel,
            agent_idx=None,
            red_positions=None,
            speed_limit=blue_speed_limit,
        )
        actual_blue_speed = float(np.linalg.norm(safe_vel))
    except Exception:
        actual_blue_speed = float("nan")
    return policy_action_mag, requested_blue_speed, actual_blue_speed


def main():
    model_path = os.path.join(MODEL_DIR, f"escape_{OUTPUT_TAG}_{TEST_MODEL}")
    vecnorm_path = os.path.join(MODEL_DIR, f"escape_vec_normalize_{OUTPUT_TAG}_{TEST_MODEL}.pkl")
    if not os.path.exists(model_path + ".zip"):
        raise FileNotFoundError(f"模型不存在: {model_path}.zip")
    if not os.path.exists(vecnorm_path):
        raise FileNotFoundError(f"归一化文件不存在: {vecnorm_path}")

    red_model_path = os.path.join(MODEL_DIR, RED_MODEL_NAME)
    red_vecnorm_path = os.path.join(MODEL_DIR, RED_VECNORM_NAME)
    red_model = None
    red_vec_norm = None
    if os.path.exists(red_model_path + ".zip"):
        red_model = PPO.load(red_model_path, device="cpu")
        if os.path.exists(red_vecnorm_path):
            red_vec_norm = VecNormalize.load(red_vecnorm_path, DummyVecEnv(RED_TOTAL_OBS_DIM))
            red_vec_norm.training = False
            red_vec_norm.norm_reward = False

    env = EscapeMasterEnv(seed=26_210, red_model=red_model, red_vec_norm=red_vec_norm)
    env.set_curriculum_stage(TEST_STAGE)

    escape_model = PPO.load(model_path, device="cpu")
    escape_vec_norm = VecNormalize.load(vecnorm_path, DummyVecEnv(BLUE_TOTAL_OBS_DIM))
    escape_vec_norm.training = False
    escape_vec_norm.norm_reward = False

    print(f"可视化模型: {model_path}.zip")
    print(f"测试阶段: {TEST_STAGE}")
    print(f"观测维度: {BLUE_TOTAL_OBS_DIM}")
    print()
    _print_stage_info(TEST_STAGE)
    print()
    print("🔍 诊断已开启")
    print(f"   区域划分: 角落/墙边 = wall_min < {ZONE_CORNER_WALL_MAX}, "
          f"中心 = wall_min > {ZONE_CENTER_WALL_MIN}")
    print(f"   安全比阈值: {SAFETY_RATIO_THRESHOLD}")
    print(f"   墙危险阈值: {WALL_DANGER_DIST} (威胁距离 > {WALL_DANGER_THREAT_MIN} 时触发)")
    print()

    # ============================================================
    # 统计量
    # ============================================================
    episode = 0
    successes = 0
    hit_counts = []
    min_distances = []

    # 全局区域停留统计
    zone_frames = {"角落": 0, "墙边": 0, "中间": 0, "中心": 0}
    zone_hits = {"角落": 0, "墙边": 0, "中间": 0, "中心": 0}  # 区域内被撞次数
    zone_min_dists = {"角落": [], "墙边": [], "中间": [], "中心": []}

    # 全局奖励分解累计（按区域分）
    zone_reward_accum = {
        z: {} for z in zone_frames
    }

    # 全局诊断累计
    g_corner_frames = 0
    g_policy_still_frames = 0
    g_proj_truncated_frames = 0
    g_other_corner_frames = 0
    g_req_sum = 0.0
    g_act_sum = 0.0
    g_policy_mag_sum = 0.0
    g_diag_frames = 0

    with viewer.launch_passive(env.model, env.data) as v:
        v.cam.azimuth = 90
        v.cam.elevation = -60
        v.cam.distance = 25
        v.cam.lookat = [0, 0, 0]

        obs = env.reset()
        ep_min_dist = 100.0
        ep_max_zone = "安全"

        # 单局：记录每个区域停留的帧数、该区域内累计 reward 分解、被撞次数
        ep_zone_frames = {"角落": 0, "墙边": 0, "中间": 0, "中心": 0}
        ep_zone_reward = {z: {} for z in ep_zone_frames}
        ep_zone_hits = {"角落": 0, "墙边": 0, "中间": 0, "中心": 0}

        ep_corner_frames = 0
        ep_policy_still_frames = 0
        ep_proj_truncated_frames = 0
        ep_other_corner_frames = 0
        ep_req_sum = 0.0
        ep_act_sum = 0.0
        ep_policy_mag_sum = 0.0
        ep_diag_frames = 0

        # step 前一次奖励分解快照，用于计算"这一步的 reward 增量"
        prev_reward_accum = None
        prev_hit_count = 0

        while v.is_running():
            norm_obs = escape_vec_norm.normalize_obs(
                np.asarray(obs, dtype=np.float32)[None, :]
            )
            action, _ = escape_model.predict(norm_obs, deterministic=True)
            action = np.asarray(action).reshape(-1, 3)[0]

            # ===== 诊断投影 =====
            policy_mag, req_speed, act_speed = _diagnose_projection(env, action)

            # step 前状态
            blue_pos_diag = env.data.xpos[env.blue_id]
            wall_min_diag = _compute_wall_min(blue_pos_diag)
            wall_second_diag = _compute_wall_second(blue_pos_diag)

            alive_reds_diag = [
                rid for i, rid in enumerate(env.red_ids)
                if not env.agent_dead[i]
            ]
            if alive_reds_diag:
                min_dist_diag = float(min(
                    np.linalg.norm(env.data.xpos[rid] - blue_pos_diag)
                    for rid in alive_reds_diag
                ))
            else:
                min_dist_diag = 100.0

            sr_diag = _compute_safety_ratio(blue_pos_diag, min_dist_diag)
            zone = _zone_name(blue_pos_diag)

            # 记录本帧区域
            ep_zone_frames[zone] += 1
            zone_frames[zone] += 1
            if min_dist_diag < 5.0:
                zone_min_dists[zone].append(min_dist_diag)

            # ===== 环境步进 =====
            obs, reward, done, info = env.step(action)

            # 本步的奖励增量（快照 diff）
            cur_accum = dict(env.reward_accum)
            step_accum = {}
            if prev_reward_accum is not None:
                for k in cur_accum:
                    step_accum[k] = cur_accum[k] - prev_reward_accum.get(k, 0.0)
            else:
                # 第一步：直接用当前值
                step_accum = {k: cur_accum[k] for k in cur_accum}
            prev_reward_accum = cur_accum

            # 把这个 step 的 reward 归到"上一帧所在区域"
            for k, val in step_accum.items():
                ep_zone_reward[zone][k] = ep_zone_reward[zone].get(k, 0.0) + val
                zone_reward_accum[zone][k] = zone_reward_accum[zone].get(k, 0.0) + val

            # 本次 step 是否发生撞击（用 blue_hits 差值）
            cur_hits = info.get("blue_hits", 0)
            hit_delta = cur_hits - prev_hit_count
            prev_hit_count = cur_hits
            if hit_delta > 0:
                ep_zone_hits[zone] += hit_delta
                zone_hits[zone] += hit_delta

            # 更新统计
            alive_reds = [
                rid for i, rid in enumerate(env.red_ids)
                if not env.agent_dead[i]
            ]
            blue_pos = env.data.xpos[env.blue_id]
            current_min_dist = min(
                (np.linalg.norm(env.data.xpos[rid] - blue_pos) for rid in alive_reds),
                default=100.0,
            )
            if current_min_dist < ep_min_dist:
                ep_min_dist = current_min_dist

            if current_min_dist < EMERGENCY_THRESHOLD:
                ep_max_zone = "紧急"
            elif current_min_dist < DANGER_THRESHOLD and ep_max_zone != "紧急":
                ep_max_zone = "危险"

            # 投影诊断
            is_corner_frame = (
                wall_min_diag < DIAG_WALL_MIN_THRESHOLD
                and min_dist_diag < DIAG_MIN_DIST_THRESHOLD
            )
            if is_corner_frame:
                ep_corner_frames += 1
                g_corner_frames += 1
                ep_req_sum += req_speed
                ep_act_sum += act_speed
                ep_policy_mag_sum += policy_mag
                ep_diag_frames += 1
                g_req_sum += req_speed
                g_act_sum += act_speed
                g_policy_mag_sum += policy_mag
                g_diag_frames += 1
                if policy_mag < DIAG_ACTION_MAG_THRESHOLD:
                    ep_policy_still_frames += 1
                    g_policy_still_frames += 1
                elif req_speed > DIAG_REQUESTED_HIGH and act_speed < DIAG_ACTUAL_LOW:
                    ep_proj_truncated_frames += 1
                    g_proj_truncated_frames += 1
                else:
                    ep_other_corner_frames += 1
                    g_other_corner_frames += 1

            # 实时状态栏
            sr_warn = "⚠" if sr_diag > SAFETY_RATIO_THRESHOLD else " "
            wall_warn = "⚠" if wall_min_diag < WALL_DANGER_DIST else " "
            print(
                f"\r步骤={env.step_count:3d} "
                f"区域={zone:2s} "
                f"wall={wall_min_diag:.2f}{wall_warn} "
                f"sr={sr_diag:.2f}{sr_warn} "
                f"minD={current_min_dist:.2f} "
                f"HP={info.get('blue_hp', 0):.0f} "
                f"hit={cur_hits}",
                end="", flush=True,
            )

            v.sync()
            time.sleep(PLAYBACK_DELAY)

            if done:
                episode += 1
                successes += int(info["is_success"])
                hit_counts.append(info.get("blue_hits", 0))
                min_distances.append(ep_min_dist)

                status = (
                    "✅ 成功逃脱" if info["is_success"]
                    else "❌ 被捕获/HP耗尽" if info["is_captured"]
                    else "⏱️ 超时"
                )

                print(f"\n{'='*70}")
                print(f"EP{episode:03d} | {status} | "
                      f"步数={env.step_count}/{MAX_STEPS} | "
                      f"HP剩余={info.get('blue_hp', 0):.0f} | "
                      f"受击={info.get('blue_hits', 0)} | "
                      f"最近距离={ep_min_dist:.2f}m | "
                      f"最高风险={ep_max_zone}")

                # ============ 区域停留时长 ============
                total_frames = sum(ep_zone_frames.values())
                if total_frames > 0:
                    print(f"  📍 区域停留分布:")
                    for z in ["角落", "墙边", "中间", "中心"]:
                        f = ep_zone_frames[z]
                        pct = f / total_frames * 100
                        h = ep_zone_hits[z]
                        print(f"     {z:4s}: {f:4d}帧 ({pct:5.1f}%)  被撞={h}")

                # ============ 每区域奖励分解 ============
                print(f"  💰 各区域奖励分解（该区域内累计）:")
                for z in ["角落", "墙边", "中间", "中心"]:
                    if ep_zone_frames[z] == 0:
                        continue
                    r = ep_zone_reward[z]
                    s = f"     {z:4s}: "
                    s += f"surv={r.get('survival', 0):+.1f} "
                    s += f"radial={r.get('radial', 0):+.1f} "
                    s += f"emerg={r.get('emergency', 0):+.1f} "
                    s += f"sr={r.get('safety_ratio', 0):+.1f} "
                    s += f"wall={r.get('wall_danger', 0):+.1f} "
                    s += f"safe={r.get('safety_balance', 0):+.1f} "
                    print(s)
                    s2 = f"           "
                    s2 += f"block={r.get('blocked', 0):+.1f} "
                    s2 += f"encirc={r.get('encircle_ray', 0):+.1f} "
                    s2 += f"collision={r.get('collision', 0):+.1f} "
                    s2 += f"stall={r.get('stall', 0):+.1f} "
                    s2 += f"hit={r.get('hit', 0):+.1f} "
                    s2 += f"open={r.get('open', 0):+.1f}"
                    print(s2)

                # ============ 本局总奖励分解 ============
                print(f"  📊 本局总奖励: {info.get('reward_breakdown', {})}")

                # 恢复
                obs = env.reset()
                ep_min_dist = 100.0
                ep_max_zone = "安全"
                ep_zone_frames = {"角落": 0, "墙边": 0, "中间": 0, "中心": 0}
                ep_zone_reward = {z: {} for z in ep_zone_frames}
                ep_zone_hits = {"角落": 0, "墙边": 0, "中间": 0, "中心": 0}
                ep_corner_frames = 0
                ep_policy_still_frames = 0
                ep_proj_truncated_frames = 0
                ep_other_corner_frames = 0
                ep_req_sum = 0.0
                ep_act_sum = 0.0
                ep_policy_mag_sum = 0.0
                ep_diag_frames = 0
                prev_reward_accum = None
                prev_hit_count = 0

    # ============================================================
    # 全局汇总
    # ============================================================
    if episode:
        print(f"\n{'='*70}")
        print(f"📊 总对局数: {episode}")
        print(f"🏆 成功率: {successes / episode:.1%}")
        print(f"💥 平均受击: {np.mean(hit_counts):.2f}")
        print(f"📏 平均最近距离: {np.mean(min_distances):.2f}m")

        total_frames = sum(zone_frames.values())
        if total_frames > 0:
            print(f"\n📍 全局区域停留分布:")
            for z in ["角落", "墙边", "中间", "中心"]:
                f = zone_frames[z]
                pct = f / total_frames * 100
                h = zone_hits[z]
                hit_rate = (h / f * 100) if f > 0 else 0
                print(f"   {z:4s}: {f:6d}帧 ({pct:5.1f}%)  "
                      f"被撞={h:3d}  撞击率={hit_rate:.2f}%/帧")

            print(f"\n💰 全局各区域奖励贡献（累计）:")
            for z in ["角落", "墙边", "中间", "中心"]:
                if zone_frames[z] == 0:
                    continue
                r = zone_reward_accum[z]
                s = f"   {z:4s}: "
                s += f"surv={r.get('survival', 0):+8.1f} "
                s += f"radial={r.get('radial', 0):+7.1f} "
                s += f"emerg={r.get('emergency', 0):+6.1f} "
                s += f"sr={r.get('safety_ratio', 0):+7.1f} "
                s += f"wall={r.get('wall_danger', 0):+7.1f} "
                s += f"block={r.get('blocked', 0):+6.1f} "
                s += f"encirc={r.get('encircle_ray', 0):+6.1f} "
                s += f"hit={r.get('hit', 0):+7.1f}"
                print(s)

        print(f"\n🔍 投影诊断:")
        print(f"   墙角滞留总帧数: {g_corner_frames}")
        if g_corner_frames > 0:
            p_still = g_policy_still_frames / g_corner_frames
            p_trunc = g_proj_truncated_frames / g_corner_frames
            p_other = g_other_corner_frames / g_corner_frames
            avg_req = g_req_sum / max(1, g_diag_frames)
            avg_act = g_act_sum / max(1, g_diag_frames)
            avg_mag = g_policy_mag_sum / max(1, g_diag_frames)
            print(f"   策略主动不动: {p_still:.1%}")
            print(f"   投影器截断:   {p_trunc:.1%}")
            print(f"   其它原因:     {p_other:.1%}")
            print(f"   平均 |a|={avg_mag:.3f}  requested={avg_req:.3f}  actual={avg_act:.3f}")

        print(f"{'='*70}")

    env.close()


if __name__ == "__main__":
    main()