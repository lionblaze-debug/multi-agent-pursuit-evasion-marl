"""Inspect encirclement pressure and open-direction choices."""

import argparse
import os

import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

import train


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--vecnorm", required=True)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=26210)
    parser.add_argument("--scenario-mode", default="pressure")
    return parser.parse_args()


def resolve_path(name):
    if os.path.isabs(name):
        return name
    if os.path.exists(name):
        return os.path.abspath(name)
    return os.path.abspath(os.path.join("model", name))


def dense_open_scan(env, position, ray_count=32):
    angles = np.linspace(0.0, 2.0 * np.pi, ray_count, endpoint=False)
    directions = np.stack(
        [np.cos(angles), np.sin(angles), np.zeros(ray_count)],
        axis=1,
    )
    values = np.empty(ray_count, dtype=np.float64)
    geomid = np.array([-1], dtype=np.int32)
    for index, direction in enumerate(directions):
        distance = mujoco.mj_ray(
            env.model,
            env.data,
            position,
            direction,
            None,
            1,
            env.blue_id,
            geomid,
        )
        values[index] = (
            distance
            if 0.0 < distance < train.LIDAR_MAX_RANGE
            else train.LIDAR_MAX_RANGE
        )
    values /= train.LIDAR_MAX_RANGE
    best = int(np.argmax(values))
    return directions[best], float(values[best])


def main():
    args = parse_args()
    base_env = train.ThreadedEscapeVecEnv(
        num_sims=1,
        seed_base=args.seed,
        force_red_policy_mode="fixed",
        scenario_mode=args.scenario_mode,
    )
    env = base_env.masters[0]
    vec_env = VecNormalize.load(resolve_path(args.vecnorm), base_env)
    vec_env.training = False
    vec_env.norm_reward = False
    model = PPO.load(resolve_path(args.model), env=vec_env, device="cpu")

    pressures = []
    alignments = []
    clearances = []
    dense_alignments = []
    dense_clearances = []
    episodes_done = 0
    wins = 0
    obs = vec_env.reset()
    while episodes_done < args.episodes:
        pos = env.data.xpos[env.blue_id].copy()
        pressure = env._compute_encirclement_ray_pressure(pos)
        lidar = env._get_lidar_data(
            pos,
            exclude_body=env.blue_id,
        )
        direction, clearance = train.blue_open_lidar_direction(
            lidar,
            env.lidar_directions,
            horizontal_ray_count=8,
        )
        dense_direction, dense_clearance = dense_open_scan(env, pos)
        action, _ = model.predict(obs, deterministic=True)
        velocity = env._linear_velocity(env.blue_id)
        speed = float(np.linalg.norm(velocity))
        if speed > 1e-6:
            alignment = float(np.dot(
                velocity / speed,
                direction / max(float(np.linalg.norm(direction)), 1e-8),
            ))
            dense_alignment = float(np.dot(
                velocity / speed,
                dense_direction / max(
                    float(np.linalg.norm(dense_direction)),
                    1e-8,
                ),
            ))
        else:
            alignment = 0.0
            dense_alignment = 0.0
        pressures.append(pressure)
        clearances.append(clearance)
        alignments.append(alignment)
        dense_clearances.append(dense_clearance)
        dense_alignments.append(dense_alignment)

        obs, _, dones, infos = vec_env.step(action)
        if dones[0]:
            episodes_done += 1
            wins += int(infos[0].get("is_success", False))
            if episodes_done % 2 == 0:
                print(
                    f"episodes={episodes_done} wins={wins} "
                    f"steps={infos[0].get('step_count', 0)} "
                    f"hits={infos[0].get('blue_hits', 0)}"
                )

    pressures = np.asarray(pressures)
    alignments = np.asarray(alignments)
    clearances = np.asarray(clearances)
    dense_alignments = np.asarray(dense_alignments)
    dense_clearances = np.asarray(dense_clearances)
    print(
        f"samples={pressures.size} wins={wins}/{episodes_done} "
        f"pressure mean={pressures.mean():.3f} "
        f"p50={np.percentile(pressures, 50):.3f} "
        f"p90={np.percentile(pressures, 90):.3f} "
        f"max={pressures.max():.3f}"
    )
    for threshold in (0.20, 0.25, 0.35, 0.50):
        gate = pressures > threshold
        if not np.any(gate):
            print(f"threshold={threshold:.2f} trigger=0.000")
            continue
        print(
            f"threshold={threshold:.2f} "
            f"trigger={gate.mean():.3f} "
            f"clearance={clearances[gate].mean():.3f} "
            f"alignment={alignments[gate].mean():.3f} "
            f"backward={(alignments[gate] < 0.0).mean():.3f}"
        )
        print(
            f"  dense32 clearance={dense_clearances[gate].mean():.3f} "
            f"alignment={dense_alignments[gate].mean():.3f} "
            f"backward={(dense_alignments[gate] < 0.0).mean():.3f}"
        )


if __name__ == "__main__":
    main()
