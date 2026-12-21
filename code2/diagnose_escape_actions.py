"""Inspect the learned escaper's close-range action geometry.

This diagnostic is intentionally read-only: it loads a checkpoint and reports
the statistics needed to tune the vertical and breakout rewards without
changing training state.
"""

import argparse
import os

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

import train


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--vecnorm", required=True)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--sims", type=int, default=8)
    parser.add_argument("--seed", type=int, default=26210)
    parser.add_argument(
        "--red-policy",
        choices=("fixed", "rule"),
        default="fixed",
    )
    parser.add_argument(
        "--scenario-mode",
        choices=train.SCENARIO_MODES,
        default="mixed",
    )
    return parser.parse_args()


def resolve_path(name):
    if os.path.isabs(name):
        return name
    if os.path.exists(name):
        return os.path.abspath(name)
    return os.path.abspath(os.path.join(train.MODEL_DIR, name))


def current_min_dist(env):
    blue_pos = env.data.xpos[env.blue_id]
    distances = [
        float(np.linalg.norm(env.data.xpos[rid] - blue_pos))
        for i, rid in enumerate(env.red_ids)
        if not env.agent_dead[i]
    ]
    return min(distances) if distances else 100.0


def summarize(values, label):
    values = np.asarray(values)
    if values.size == 0:
        print(f"{label}: no samples")
        return
    print(
        f"{label}: mean={values.mean():.3f} "
        f"p50={np.percentile(values, 50):.3f} "
        f"p90={np.percentile(values, 90):.3f} "
        f"p99={np.percentile(values, 99):.3f} "
        f"max={values.max():.3f}"
    )


def main():
    args = parse_args()
    venv = train.ThreadedEscapeVecEnv(
        num_sims=args.sims,
        seed_base=args.seed,
        force_red_policy_mode=args.red_policy,
        scenario_mode=args.scenario_mode,
    )
    venv.set_curriculum_stage(9.0)
    normalized = VecNormalize.load(resolve_path(args.vecnorm), venv)
    normalized.training = False
    normalized.norm_reward = False
    model = PPO.load(
        resolve_path(args.model),
        env=normalized,
        device="cpu",
    )

    steps = np.zeros(args.sims, dtype=np.int32)
    episode_min_dist = np.full(args.sims, np.inf)
    episodes = []
    records = []
    closed_records = []
    obs = normalized.reset()
    episodes_done = 0
    while episodes_done < args.episodes:
        actions, _ = model.predict(obs, deterministic=True)
        actions = np.asarray(actions, dtype=np.float64).reshape(args.sims, 3)

        pre = []
        for env in venv.masters:
            blue_pos = env.data.xpos[env.blue_id].copy()
            min_dist = current_min_dist(env)
            pressure = env._compute_encirclement_ray_pressure(blue_pos)
            lidar = env._get_lidar_data(
                blue_pos,
                exclude_body=env.blue_id,
            )
            vertical_clearance = train.blue_vertical_lidar_clearance(
                lidar,
                env.lidar_directions,
                env._linear_velocity(env.blue_id)[2],
            )
            horizontal = env._get_open_direction_scan(blue_pos)
            _, open_clearance = train.blue_open_lidar_direction(
                horizontal,
                env.open_direction_scan_directions,
                horizontal_ray_count=train.BLUE_OPEN_DIRECTION_SCAN_RAYS,
            )
            pre.append(
                {
                    "min_dist": min_dist,
                    "pressure": pressure,
                    "vertical_clearance": vertical_clearance,
                    "open_clearance": open_clearance,
                }
            )

        obs, _, dones, infos = normalized.step(actions)
        steps += 1
        for i, env in enumerate(venv.masters):
            item = pre[i]
            episode_min_dist[i] = min(
                episode_min_dist[i],
                item["min_dist"],
            )
            velocity = env._linear_velocity(env.blue_id)
            speed = float(np.linalg.norm(velocity))
            vertical_ratio = (
                abs(float(velocity[2])) / speed if speed > 1e-6 else 0.0
            )
            action_speed = float(np.linalg.norm(actions[i]))
            vertical_action = abs(float(actions[i, 2]))
            records.append(
                (
                    item["pressure"],
                    item["min_dist"],
                    item["vertical_clearance"],
                    item["open_clearance"],
                    speed,
                    vertical_ratio,
                    action_speed,
                    vertical_action,
                )
            )
            if item["min_dist"] <= 2.2:
                closed_records.append(records[-1])

            if dones[i]:
                episodes_done += 1
                episodes.append(
                    {
                        "success": bool(infos[i].get("is_success", False)),
                        "captured": bool(infos[i].get("is_captured", False)),
                        "steps": int(steps[i]),
                        "hits": int(infos[i].get("blue_hits", 0)),
                        "min_dist": float(episode_min_dist[i]),
                        "scenario": (
                            "corner"
                            if infos[i].get("is_corner_episode", False)
                            else (
                                "pressure"
                                if infos[i].get("is_pressure_episode", False)
                                else (
                                    "post_hit"
                                    if infos[i].get(
                                        "is_post_hit_episode",
                                        False,
                                    )
                                    else "normal"
                                )
                            )
                        ),
                    }
                )
                steps[i] = 0
                episode_min_dist[i] = np.inf

    normalized.close()
    data = np.asarray(records)
    closed = np.asarray(closed_records)
    label = f"{args.red_policy}/{args.scenario_mode}"
    summarize(data[:, 0], f"{label} pressure")
    summarize(data[:, 1], f"{label} min_dist")
    summarize(data[:, 2], f"{label} vertical_clearance")
    summarize(data[:, 3], f"{label} open_clearance")
    summarize(data[:, 4], f"{label} speed")
    summarize(data[:, 5], f"{label} abs_vz_ratio")
    summarize(data[:, 6], f"{label} action_norm")
    summarize(data[:, 7], f"{label} abs_action_z")

    wins = sum(item["success"] for item in episodes)
    captures = sum(item["captured"] for item in episodes)
    print(
        f"{label}: episodes={len(episodes)} wins={wins} "
        f"({wins / max(1, len(episodes)) * 100:.1f}%) "
        f"captures={captures} "
        f"mean_steps={np.mean([e['steps'] for e in episodes]):.1f} "
        f"mean_hits={np.mean([e['hits'] for e in episodes]):.2f} "
        f"mean_min_dist="
        f"{np.mean([e['min_dist'] for e in episodes]):.3f}"
    )
    for scenario in ("normal", "pressure", "post_hit", "corner"):
        subset = [e for e in episodes if e["scenario"] == scenario]
        if subset:
            print(
                f"  {scenario}: wins={sum(e['success'] for e in subset)}"
                f"/{len(subset)} "
                f"captures={sum(e['captured'] for e in subset)} "
                f"steps={np.mean([e['steps'] for e in subset]):.0f}"
            )

    if closed.size:
        for threshold in (0.30, 0.40, 0.50):
            gate = closed[:, 0] > threshold
            if not np.any(gate):
                print(f"close pressure>{threshold:.2f}: trigger=0.000")
                continue
            vertical_gate = gate & (closed[:, 1] <= 2.2)
            breakout_gate = gate & (closed[:, 1] <= 1.25)
            print(
                f"close pressure>{threshold:.2f}: "
                f"trigger={gate.mean():.3f} "
                f"vert_clear={closed[vertical_gate, 2].mean():.3f} "
                f"abs_vz_ratio={closed[vertical_gate, 5].mean():.3f} "
                f"abs_action_z={closed[vertical_gate, 7].mean():.3f}"
            )
            if np.any(breakout_gate):
                print(
                    f"  breakout distance<=1.25: "
                    f"trigger={breakout_gate.mean():.3f} "
                    f"open_clear={closed[breakout_gate, 3].mean():.3f} "
                    f"min_dist={closed[breakout_gate, 1].mean():.3f}"
                )


if __name__ == "__main__":
    main()
