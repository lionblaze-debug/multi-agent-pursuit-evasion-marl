"""Evaluate the predictive escape teacher against the fixed L1 pursuer."""

import argparse
from collections import defaultdict

import numpy as np

import train


def summarize(name, episodes):
    if not episodes:
        return f"{name}: n=0"
    wins = sum(episode["success"] for episode in episodes)
    return (
        f"{name}: wins={wins}/{len(episodes)} "
        f"({100.0 * wins / len(episodes):.1f}%) | "
        f"steps={np.mean([episode['steps'] for episode in episodes]):.1f} | "
        f"hits={np.mean([episode['hits'] for episode in episodes]):.2f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--stage", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=26_210)
    parser.add_argument("--debug-first", action="store_true")
    parser.add_argument("--debug-teacher", action="store_true")
    parser.add_argument(
        "--controller",
        choices=("teacher", "up", "away", "nearest"),
        default="teacher",
    )
    parser.add_argument(
        "--scenario-mode",
        choices=train.SCENARIO_MODES,
        default="mixed",
        help="Start-state distribution to evaluate.",
    )
    args = parser.parse_args()
    train.TEACHER_DEBUG = args.debug_teacher

    env = train.EscapeMasterEnv(
        seed=args.seed,
        force_red_policy_mode="fixed",
        scenario_mode=args.scenario_mode,
    )
    env.set_curriculum_stage(args.stage)

    episodes = []
    for episode_idx in range(args.episodes):
        env.set_seed(args.seed + episode_idx)
        env.reset()
        done = False
        steps = 0
        min_dist = np.inf
        ep = {
            "seed": args.seed + episode_idx,
            "pressure": env.is_pressure_episode,
            "corner": env.is_corner_episode,
        }
        while not done:
            if args.controller == "teacher":
                action = env._compute_escape_teacher_action(args.stage)
            elif args.controller == "up":
                action = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            elif args.controller == "nearest":
                blue = env.data.xpos[env.blue_id]
                alive_reds = [
                    env.data.xpos[rid]
                    for i, rid in enumerate(env.red_ids)
                    if not env.agent_dead[i]
                ]
                nearest = min(
                    alive_reds,
                    key=lambda red: float(np.linalg.norm(red - blue)),
                )
                direction = nearest - blue
                norm = float(np.linalg.norm(direction))
                action = (
                    direction / norm
                    if norm > 1e-6
                    else np.array([0.0, 0.0, 1.0])
                ).astype(np.float32)
            else:
                blue = env.data.xpos[env.blue_id]
                red_dirs = [
                    (env.data.xpos[rid] - blue) / max(
                        float(np.linalg.norm(env.data.xpos[rid] - blue)),
                        1e-6,
                    )
                    for i, rid in enumerate(env.red_ids)
                    if not env.agent_dead[i]
                ]
                away = -np.sum(red_dirs, axis=0)
                norm = float(np.linalg.norm(away))
                action = (
                    away / norm
                    if norm > 1e-6
                    else np.array([0.0, 0.0, 1.0])
                ).astype(np.float32)
            if args.debug_first and episode_idx == 0 and steps % 5 == 0:
                blue = env.data.xpos[env.blue_id]
                reds = [
                    env.data.xpos[rid]
                    for i, rid in enumerate(env.red_ids)
                    if not env.agent_dead[i]
                ]
                distances = [
                    float(np.linalg.norm(red - blue))
                    for red in reds
                ]
                print(
                    f"    seed={ep['seed']} t={steps:03d} "
                    f"hp={env.blue_hp:.0f} inv={env.blue_invuln_counter} "
                    f"blue={np.round(blue, 2).tolist()} "
                    f"action={np.round(action, 2).tolist()} "
                    f"dists={np.round(distances, 2).tolist()} "
                    f"reds={[np.round(red, 2).tolist() for red in reds]}"
                )
            _, _, done, info = env.step(action)
            steps += 1
            min_dist = min(min_dist, info["min_dist"])
        ep.update(
            {
                "success": bool(info["is_success"]),
                "steps": steps,
                "hits": int(info["blue_hits"]),
                "min_dist": float(min_dist),
            }
        )
        episodes.append(ep)
        print(
            f"[{episode_idx + 1:02d}/{args.episodes}] "
            f"seed={ep['seed']} "
            f"{'pressure' if ep['pressure'] else ('corner' if ep['corner'] else 'normal'):8s} "
            f"{'WIN' if ep['success'] else 'CAPTURE':7s} "
            f"steps={ep['steps']:3d} hits={ep['hits']} "
            f"min_dist={ep['min_dist']:.2f}",
            flush=True,
        )

    categories = defaultdict(list)
    for episode in episodes:
        categories["all"].append(episode)
        categories["pressure" if episode["pressure"] else "non_pressure"].append(
            episode
        )
        if episode["corner"]:
            categories["corner"].append(episode)

    print()
    for name in ("all", "pressure", "non_pressure", "corner"):
        print(summarize(name, categories[name]))


if __name__ == "__main__":
    main()
