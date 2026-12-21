"""Evaluate the deterministic rule-pursuit teacher with fixed seeds."""

import argparse
import json
import os
import time

import numpy as np

import train


def build_parser():
    parser = argparse.ArgumentParser(
        description="Benchmark the escape teacher against the fixed pursuer."
    )
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=26210)
    parser.add_argument("--sims", type=int, default=4)
    parser.add_argument("--stage", type=float, default=9)
    parser.add_argument(
        "--scenario-mode",
        choices=train.SCENARIO_MODES,
        default="normal",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join("graph", "teacher_normal_16"),
    )
    return parser


def evaluate(args):
    venv = train.ThreadedEscapeVecEnv(
        num_sims=args.sims,
        seed_base=args.seed,
        force_red_policy_mode="fixed",
        scenario_mode=args.scenario_mode,
    )
    venv.set_curriculum_stage(args.stage)
    obs = venv.reset()
    steps = np.zeros(args.sims, dtype=np.int32)
    min_dists = np.full(args.sims, np.inf, dtype=np.float64)
    episodes = []
    started = time.time()

    try:
        while len(episodes) < args.episodes:
            actions = venv.env_method(
                "_compute_escape_teacher_action",
                args.stage,
            )
            obs, _, dones, infos = venv.step(actions)
            steps += 1

            for sim_idx in range(args.sims):
                min_dists[sim_idx] = min(
                    min_dists[sim_idx],
                    float(infos[sim_idx].get("min_dist", np.inf)),
                )
                if not dones[sim_idx]:
                    continue

                info = infos[sim_idx]
                episodes.append(
                    {
                        "escaper_win": bool(info.get("is_success", False)),
                        "captured": bool(info.get("is_captured", False)),
                        "steps": int(info.get("step_count", steps[sim_idx])),
                        "hits": int(info.get("blue_hits", 0)),
                        "blue_hp": float(info.get("blue_hp", 0.0)),
                        "min_dist": float(min_dists[sim_idx]),
                    }
                )
                steps[sim_idx] = 0
                min_dists[sim_idx] = np.inf

                if len(episodes) == 1 or len(episodes) % 4 == 0:
                    print(
                        f"episodes={len(episodes)}/{args.episodes} "
                        f"wins={sum(e['escaper_win'] for e in episodes)}",
                        flush=True,
                    )
                if len(episodes) >= args.episodes:
                    break
    finally:
        venv.close()

    summary = {
        "episodes": len(episodes),
        "wins": sum(e["escaper_win"] for e in episodes),
        "win_rate": (
            float(np.mean([e["escaper_win"] for e in episodes]))
            if episodes
            else float("nan")
        ),
        "avg_steps": float(np.mean([e["steps"] for e in episodes])),
        "avg_hits": float(np.mean([e["hits"] for e in episodes])),
        "avg_min_dist": float(
            np.mean([e["min_dist"] for e in episodes])
        ),
        "elapsed": time.time() - started,
    }
    return episodes, summary


def main():
    args = build_parser().parse_args()
    if args.episodes <= 0 or args.sims <= 0:
        raise ValueError("--episodes and --sims must be positive")

    episodes, summary = evaluate(args)
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "teacher_eval.json")
    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(
            {
                "config": vars(args),
                "summary": summary,
                "episodes": episodes,
            },
            output_file,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"wins={summary['wins']}/{summary['episodes']} "
        f"win_rate={summary['win_rate']:.3f} "
        f"avg_steps={summary['avg_steps']:.1f} "
        f"avg_hits={summary['avg_hits']:.2f} "
        f"avg_min_dist={summary['avg_min_dist']:.2f}m "
        f"elapsed={summary['elapsed']:.1f}s",
        flush=True,
    )
    print(f"saved={output_path}", flush=True)


if __name__ == "__main__":
    main()
