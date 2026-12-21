"""Record v25 against the fixed pursuer in the native code2 environment."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time

import cv2
import mujoco
import numpy as np


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_MATCHUP_PATH = os.path.join(SCRIPT_DIR, "test_matchup.py")


def load_matchup_module():
    spec = importlib.util.spec_from_file_location(
        "code2_video_matchup",
        TEST_MATCHUP_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


paired = load_matchup_module()
train = paired.escape_train


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=26210)
    parser.add_argument("--stage", type=float, default=9.0)
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--crisis-rule-takeover",
        action="store_true",
        help="Use the rule escape controller inside the crisis envelope.",
    )
    parser.add_argument(
        "--guard-distance",
        type=float,
        default=1.60,
    )
    parser.add_argument(
        "--guard-wall-clearance",
        type=float,
        default=0.60,
    )
    parser.add_argument("--escape-model", required=True)
    parser.add_argument("--escape-vecnorm", required=True)
    parser.add_argument("--video-out", required=True)
    return parser


def main():
    args = build_parser().parse_args()
    if args.episodes <= 0 or args.max_steps <= 0:
        raise ValueError("episodes and max-steps must be positive")

    train.BLUE_MAX_HP = 3.0
    train.MAX_STEPS = int(args.max_steps)
    model, vecnorm = paired.load_policy(
        args.escape_model,
        args.escape_vecnorm,
        train.BLUE_TOTAL_OBS_DIM,
        args.device,
    )
    env = train.EscapeMasterEnv(
        seed=args.seed,
        force_red_policy_mode="fixed",
        scenario_mode="normal",
        red_spawn_distribution="uniform",
        special_obstacle_reduction=0,
    )
    env.set_curriculum_stage(args.stage)

    env.model.vis.global_.offwidth = args.width
    env.model.vis.global_.offheight = args.height
    output_dir = os.path.dirname(os.path.abspath(args.video_out))
    os.makedirs(output_dir, exist_ok=True)
    writer = cv2.VideoWriter(
        args.video_out,
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (args.width, args.height),
    )
    if not writer.isOpened():
        raise RuntimeError(
            f"Could not open video writer: {args.video_out}"
        )

    context = None
    renderer = None
    episodes = []
    started = time.time()
    total_rule_steps = 0
    layout = paired.ESCAPE_OBS_LAYOUT
    try:
        context = mujoco.GLContext(args.width, args.height)
        context.make_current()
        renderer = mujoco.Renderer(
            env.model,
            height=args.height,
            width=args.width,
        )
        camera = mujoco.MjvCamera()
        camera.azimuth = 135
        camera.elevation = -35
        camera.distance = 28
        camera.lookat[:] = [0, 0, 1.2]

        while len(episodes) < args.episodes:
            obs = env.reset()
            done = False
            steps = 0
            min_dist = np.inf
            info = {}
            episode_rule_steps = 0
            while not done:
                action = paired.predict_blue_actions(
                    model,
                    vecnorm,
                    obs[None, :],
                    "trained",
                )[0]
                controller = "MODEL"
                if args.crisis_rule_takeover:
                    red_rel = obs[
                        layout.red_rel_start:layout.red_rel_end
                    ].reshape(layout.num_agents, 3)
                    alive = np.abs(red_rel[:, 2] + 5.0) >= 1e-3
                    distances = np.linalg.norm(
                        red_rel * layout.lidar_max_range,
                        axis=1,
                    )
                    nearest = np.min(
                        np.where(alive, distances, np.inf)
                    )
                    boundary = (
                        obs[
                            layout.boundary_start:layout.boundary_end
                        ]
                        * layout.lidar_max_range
                    )
                    wall_clearance = float(np.min(boundary))
                    danger = (
                        nearest <= args.guard_distance
                        or wall_clearance
                        <= args.guard_wall_clearance
                    )
                    if danger:
                        action = paired.rule_escape_actions(
                            obs[None, :]
                        )[0]
                        controller = "RULE"
                        episode_rule_steps += 1
                obs, _, done, info = env.step(action)
                steps += 1
                min_dist = paired.finite_min(
                    min_dist,
                    info.get("min_dist"),
                )

                renderer.update_scene(env.data, camera=camera)
                frame = cv2.cvtColor(
                    renderer.render(),
                    cv2.COLOR_RGB2BGR,
                )
                cv2.putText(
                    frame,
                    (
                        f"Fixed Pursuit vs v25 | "
                        f"Episode {len(episodes) + 1}/{args.episodes}"
                    ),
                    (24, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    (
                        f"Step {steps}/{args.max_steps} | "
                        f"HP {float(info.get('blue_hp', 0.0)):.2f} | "
                        f"MinDist {min_dist:.2f} m | {controller}"
                    ),
                    (24, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                writer.write(frame)

            total_rule_steps += episode_rule_steps
            record = paired.episode_record(info, steps, min_dist)
            episodes.append(record)
            outcome = (
                "pursuer captures"
                if record["pursuer_win"]
                else "escaper survives"
            )
            print(
                f"[{len(episodes):2d}/{args.episodes}] {outcome} | "
                f"steps={record['steps']} hits={record['hits']} "
                f"blue_hp={record['blue_hp']:.2f} "
                f"min_dist={record['min_dist']:.2f} "
                f"rule_steps={episode_rule_steps}",
                flush=True,
            )
    finally:
        renderer = None
        writer.release()
        if context is not None:
            context.free()

    escape_wins = sum(
        int(record["escaper_win"]) for record in episodes
    )
    print(
        f"episodes={len(episodes)} escape_wins={escape_wins} "
        f"rule_steps={total_rule_steps} "
        f"elapsed={time.time() - started:.1f}s "
        f"video={args.video_out}"
    )


if __name__ == "__main__":
    main()
