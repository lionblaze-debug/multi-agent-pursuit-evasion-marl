"""Diagnose an escaper policy against the fixed pursuer.

This script intentionally leaves the environment and checkpoints untouched.
It compares the learned policy with the predictive teacher on the same
deterministic episode starts and reports action and survival diagnostics.
"""

import argparse
import json
import os
import time

import numpy as np

import test_matchup as matchup


def unit_direction(action):
    action = np.asarray(action, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(action))
    if norm <= 1e-8:
        return np.zeros(3, dtype=np.float64)
    return action / norm


def percentile(values, q):
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values), q))


def diagnose(args):
    model = None
    vec_normalize = None
    if args.policy in ("model", "hybrid"):
        model, vec_normalize = matchup.load_policy(
            args.model,
            args.vecnorm,
            matchup.escape_train.BLUE_TOTAL_OBS_DIM,
            args.device,
        )

    env = matchup.escape_train.EscapeMasterEnv(
        seed=args.seed,
        force_red_policy_mode="fixed",
        scenario_mode="normal",
        red_spawn_distribution="uniform",
        special_obstacle_reduction=0,
    )
    env.set_teacher_action_cache_enabled(not args.disable_teacher_cache)
    env.set_curriculum_stage(args.stage)

    episodes = []
    action_norms = []
    vertical_abs = []
    wall_clearances = []
    teacher_cosines = []
    bucket_counts = {"le_1.0": 0, "le_1.5": 0, "le_2.0": 0, "gt_2.0": 0}
    bucket_diagnostics = {
        key: {
            "steps": 0,
            "cosine_sum": 0.0,
            "action_error_sum": 0.0,
            "teacher_norm_sum": 0.0,
        }
        for key in bucket_counts
    }

    started = time.time()
    for episode_index in range(args.episodes):
        env.set_seed(args.seed + episode_index)
        obs = env.reset()
        initial_min_dist = min(
            np.linalg.norm(
                env.data.xpos[rid] - env.data.xpos[env.blue_id]
            )
            for i, rid in enumerate(env.red_ids)
            if not env.agent_dead[i]
        )
        episode_cosines = []
        episode_norms = []
        episode_vertical = []
        episode_wall = []
        min_dist = float("inf")
        done = False
        steps = 0

        while not done:
            policy_obs = env._get_blue_obs()
            current_min_dist = min(
                np.linalg.norm(
                    env.data.xpos[rid] - env.data.xpos[env.blue_id]
                )
                for i, rid in enumerate(env.red_ids)
                if not env.agent_dead[i]
            )
            min_dist = min(min_dist, current_min_dist)
            bucket = (
                "le_1.0"
                if current_min_dist <= 1.0
                else "le_1.5"
                if current_min_dist <= 1.5
                else "le_2.0"
                if current_min_dist <= 2.0
                else "gt_2.0"
            )
            bucket_counts[bucket] += 1

            use_teacher = args.policy == "teacher" or (
                args.policy == "hybrid"
                and current_min_dist <= args.teacher_fallback_dist
            )
            if use_teacher:
                action = env._compute_escape_teacher_action(args.stage)
            else:
                action = matchup.predict_escape_actions(
                    model,
                    vec_normalize,
                    policy_obs[None, :],
                )[0]

            teacher_action = env._compute_escape_teacher_action(args.stage)
            cosine = float(
                np.dot(unit_direction(action), unit_direction(teacher_action))
            )
            action_error = float(
                np.linalg.norm(
                    np.asarray(action, dtype=np.float64)
                    - np.asarray(teacher_action, dtype=np.float64)
                )
            )
            teacher_norm = float(np.linalg.norm(teacher_action))
            bucket_diagnostics[bucket]["steps"] += 1
            bucket_diagnostics[bucket]["cosine_sum"] += cosine
            bucket_diagnostics[bucket]["action_error_sum"] += action_error
            bucket_diagnostics[bucket]["teacher_norm_sum"] += teacher_norm
            action_norm = float(np.linalg.norm(action))
            blue_pos = env.data.xpos[env.blue_id]
            wall_clearance = min(
                matchup.escape_train.WALL_INNER_CENTER_LIMIT
                - abs(float(blue_pos[0])),
                matchup.escape_train.WALL_INNER_CENTER_LIMIT
                - abs(float(blue_pos[1])),
            )
            episode_cosines.append(cosine)
            episode_norms.append(action_norm)
            episode_vertical.append(abs(float(action[2])))
            episode_wall.append(float(wall_clearance))

            _, _, done, info = env.step(action)
            steps += 1

        action_norms.extend(episode_norms)
        vertical_abs.extend(episode_vertical)
        wall_clearances.extend(episode_wall)
        teacher_cosines.extend(episode_cosines)
        episodes.append(
            {
                "episode": episode_index,
                "success": bool(info["is_success"]),
                "steps": steps,
                "min_dist": min_dist,
                "initial_min_dist": float(initial_min_dist),
                "mean_action_norm": float(np.mean(episode_norms)),
                "mean_abs_vertical_action": float(
                    np.mean(episode_vertical)
                ),
                "mean_teacher_cosine": float(
                    np.mean(episode_cosines)
                ),
                "min_wall_clearance": float(np.min(episode_wall)),
            }
        )
        print(
            f"episode={episode_index + 1}/{args.episodes} "
            f"success={episodes[-1]['success']} steps={steps} "
            f"min_dist={min_dist:.2f} "
            f"cos={episodes[-1]['mean_teacher_cosine']:.3f} "
            f"norm={episodes[-1]['mean_action_norm']:.3f} "
            f"|az|={episodes[-1]['mean_abs_vertical_action']:.3f}",
            flush=True,
        )

    successes = sum(int(episode["success"]) for episode in episodes)
    summary = {
        "policy": args.policy,
        "model": args.model,
        "vecnorm": args.vecnorm,
        "teacher_fallback_dist": args.teacher_fallback_dist,
        "episodes": args.episodes,
        "successes": successes,
        "success_rate": successes / args.episodes,
        "mean_steps": float(np.mean([e["steps"] for e in episodes])),
        "mean_min_dist": float(
            np.mean([e["min_dist"] for e in episodes])
        ),
        "action_norm_mean": float(np.mean(action_norms)),
        "action_norm_p95": percentile(action_norms, 95),
        "action_saturation_fraction": float(
            np.mean(np.asarray(action_norms) >= 0.99)
        ),
        "abs_vertical_action_mean": float(np.mean(vertical_abs)),
        "abs_vertical_action_p95": percentile(vertical_abs, 95),
        "teacher_cosine_mean": float(np.mean(teacher_cosines)),
        "teacher_cosine_negative_fraction": float(
            np.mean(np.asarray(teacher_cosines) < 0.0)
        ),
        "min_wall_clearance_mean": float(np.mean(wall_clearances)),
        "min_wall_clearance_p05": percentile(wall_clearances, 5),
        "distance_bucket_step_counts": bucket_counts,
        "distance_bucket_diagnostics": {
            key: {
                "steps": values["steps"],
                "teacher_cosine_mean": (
                    values["cosine_sum"] / values["steps"]
                    if values["steps"]
                    else float("nan")
                ),
                "action_error_mean": (
                    values["action_error_sum"] / values["steps"]
                    if values["steps"]
                    else float("nan")
                ),
                "teacher_norm_mean": (
                    values["teacher_norm_sum"] / values["steps"]
                    if values["steps"]
                    else float("nan")
                ),
            }
            for key, values in bucket_diagnostics.items()
        },
        "elapsed_seconds": time.time() - started,
        "episode_details": episodes,
    }

    print("\nDiagnostic summary")
    print(
        f"policy={args.policy} wins={successes}/{args.episodes} "
        f"({summary['success_rate'] * 100:.1f}%) "
        f"steps={summary['mean_steps']:.0f} "
        f"min_dist={summary['mean_min_dist']:.2f}"
    )
    print(
        f"action_norm={summary['action_norm_mean']:.3f} "
        f"p95={summary['action_norm_p95']:.3f} "
        f"saturation={summary['action_saturation_fraction'] * 100:.1f}% "
        f"|az|={summary['abs_vertical_action_mean']:.3f} "
        f"|az|_p95={summary['abs_vertical_action_p95']:.3f}"
    )
    print(
        f"teacher_cos={summary['teacher_cosine_mean']:.3f} "
        f"opposite={summary['teacher_cosine_negative_fraction'] * 100:.1f}% "
        f"wall={summary['min_wall_clearance_mean']:.2f} "
        f"wall_p05={summary['min_wall_clearance_p05']:.2f}"
    )
    print(f"distance_buckets={bucket_counts}")

    os.makedirs(args.output_dir, exist_ok=True)
    stem = f"diagnose_{args.policy}_stage{args.stage:g}_seed{args.seed}"
    json_path = os.path.join(args.output_dir, stem + ".json")
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    print(f"json={json_path}")
    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description="Diagnose escaper actions against the fixed pursuer."
    )
    parser.add_argument(
        "--policy",
        choices=("model", "teacher", "hybrid"),
        default="model",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--vecnorm", default=None)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=matchup.DEFAULT_SEED)
    parser.add_argument("--stage", type=float, default=matchup.FINAL_STAGE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--disable-teacher-cache",
        action="store_true",
        help="Recompute the predictive teacher at every step.",
    )
    parser.add_argument(
        "--teacher-fallback-dist",
        type=float,
        default=2.0,
        help=(
            "Nearest-red distance where hybrid policy hands control to the "
            "predictive teacher."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(matchup.SCRIPT_DIR, "graph"),
    )
    return parser


def main():
    args = build_parser().parse_args()
    if args.policy in ("model", "hybrid") and (
        args.model is None or args.vecnorm is None
    ):
        raise ValueError(
            "--model and --vecnorm are required for model and hybrid modes"
        )
    if args.teacher_fallback_dist <= 0.0:
        raise ValueError("--teacher-fallback-dist must be positive")
    diagnose(args)


if __name__ == "__main__":
    main()
