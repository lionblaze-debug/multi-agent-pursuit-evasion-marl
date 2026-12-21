import os
import sys
import numpy as np
import mujoco

# 如果 test_separation.py 和 train.py 不在同一目录，修改这里。
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from train import (
    EscapeMasterEnv,
    BLUE_TOTAL_OBS_DIM,
    SEPARATION_TARGET_DIST,
    NUM_AGENTS,
)


def set_body_position(env, body_id, position):
    adr = env.model.jnt_qposadr[
        env.model.body_jntadr[body_id]
    ]
    env.data.qpos[adr:adr + 3] = np.asarray(
        position,
        dtype=np.float64,
    )


def get_distance(env, body_a, body_b):
    return float(
        np.linalg.norm(
            env.data.xpos[body_a]
            - env.data.xpos[body_b]
        )
    )


def main():
    env = EscapeMasterEnv(seed=123)
    env.set_curriculum_stage(4.9)

    # 固定场景：
    # 蓝球位于中心，红球 0 靠近并接触，
    # 另外两个红球放远，避免干扰。
    mujoco.mj_resetData(env.model, env.data)

    blue_pos = np.array([0.0, 0.0, 1.0])
    red_positions = [
        np.array([0.55, 0.0, 1.0]),
        np.array([-5.0, -5.0, 1.0]),
        np.array([5.0, 5.0, 1.0]),
    ]

    set_body_position(
        env,
        env.blue_id,
        blue_pos,
    )

    for i, rid in enumerate(env.red_ids):
        set_body_position(
            env,
            rid,
            red_positions[i],
        )

    # 禁用障碍物，避免固定场景干扰测试。
    for i, body_id in enumerate(env.obs_ids):
        env.model.body_pos[body_id] = np.array(
            [0.0, 0.0, -50.0]
        )
        env.model.geom_contype[
            env.obs_geom_ids[i]
        ] = 0
        env.model.geom_conaffinity[
            env.obs_geom_ids[i]
        ] = 0

    env.active_obstacles = []

    # 设置蓝球原始速度，用于检查分离时是否被清零。
    blue_velocity_before = np.array(
        [0.7, 0.3, 0.0],
        dtype=np.float64,
    )
    env._set_linear_velocity(
        env.blue_id,
        blue_velocity_before,
    )

    for rid in env.red_ids:
        env._set_linear_velocity(
            rid,
            np.zeros(3),
        )

    mujoco.mj_forward(env.model, env.data)

    blue_pos_before = env.data.xpos[
        env.blue_id
    ].copy()
    red_pos_before = env.data.xpos[
        env.red_ids[0]
    ].copy()
    distance_before = get_distance(
        env,
        env.blue_id,
        env.red_ids[0],
    )

    # 直接调用新的分离函数。
    env._apply_position_separation(
        blue_pos_before,
        [0],
    )

    blue_pos_after = env.data.xpos[
        env.blue_id
    ].copy()
    red_pos_after = env.data.xpos[
        env.red_ids[0]
    ].copy()
    distance_after = get_distance(
        env,
        env.blue_id,
        env.red_ids[0],
    )
    blue_velocity_after = env._linear_velocity(
        env.blue_id
    )

    # 分离本身不应该作为蓝球主动逃逸。
    reward, min_dist, _ = env._compute_blue_reward(
        blue_only_escape_delta=None,
        contact_occurred=True,
    )

    print("\n===== 固定场景分离测试 =====")
    print(f"目标分离距离: {SEPARATION_TARGET_DIST:.3f} m")
    print(f"分离前距离:   {distance_before:.6f} m")
    print(f"分离后距离:   {distance_after:.6f} m")
    print(
        "蓝球位置变化: ",
        np.linalg.norm(
            blue_pos_after - blue_pos_before
        ),
        "m",
    )
    print(
        "蓝球速度分离前: ",
        blue_velocity_before,
    )
    print(
        "蓝球速度分离后: ",
        blue_velocity_after,
    )
    print(
        "红球位置变化: ",
        np.linalg.norm(
            red_pos_after - red_pos_before
        ),
        "m",
    )
    print(
        "记录的红球分离距离: ",
        env.last_separation_distances,
    )
    print(
        "记录的最大推出位移: ",
        env.last_separation_shift,
        "m",
    )
    print(
        "本次 reward: ",
        reward,
    )
    print(
        "本次 emergency 累计: ",
        env.reward_accum["emergency"],
    )

    assert np.linalg.norm(
        blue_pos_after - blue_pos_before
    ) < 1e-6, "错误：蓝球不应被位置分离移动"

    assert distance_after >= (
        SEPARATION_TARGET_DIST - 0.08
    ), (
        f"错误：红球分离距离不足，"
        f"实际为 {distance_after:.3f}m"
    )

    assert np.linalg.norm(
        blue_velocity_after
    ) > 1e-6, "错误：蓝球速度被分离函数清零"

    assert abs(
        env.reward_accum["emergency"]
    ) < 1e-8, (
        "错误：碰撞分离不应产生紧急逃逸奖励"
    )

    print("\n✅ 固定场景测试通过")


if __name__ == "__main__":
    main()
