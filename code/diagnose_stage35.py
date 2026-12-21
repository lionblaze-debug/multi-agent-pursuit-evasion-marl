"""Headless stage-35 evaluation for the current chase checkpoint.

Run with the DQNFlappyBird interpreter and ``-s`` so the environment-local
packages are used instead of the incompatible user site-packages:

    DQNFlappyBird\\python.exe -s code\\diagnose_stage35.py --episodes 64
"""

import argparse
import os
import time
from collections import defaultdict

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

import train


def load_escape_policy():
    model_path = os.path.join(train.MODEL_DIR, train.ESCAPE_MODEL_NAME)
    vecnorm_path = os.path.join(train.MODEL_DIR, train.ESCAPE_VECNORM_NAME)
    if not os.path.exists(model_path + ".zip") or not os.path.exists(vecnorm_path):
        return None, None

    model = PPO.load(model_path, device="cpu")
    vec_norm = VecNormalize.load(
        vecnorm_path, train._EscapeDummyVecEnv(train.ESCAPE_TOTAL_OBS_DIM)
    )
    vec_norm.training = False
    vec_norm.norm_reward = False
    return model, vec_norm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--stage", type=int, default=35)
    parser.add_argument(
        "--mode",
        choices=("mixed", "fixed", "escape"),
        default="mixed",
        help="Blue policy to evaluate.",
    )
    parser.add_argument(
        "--model",
        default="mappo_stage_21_ultra7_master_v2_best",
    )
    parser.add_argument(
        "--vecnorm",
        default="vec_normalize_stage_21_ultra7_master_v2_best.pkl",
    )
    parser.add_argument("--seed", type=int, default=train.EVAL_SEED_BASE)
    parser.add_argument("--sims", type=int, default=train.NUM_SIMS)
    args = parser.parse_args()

    if args.mode == "fixed":
        train.FORCE_BLUE_POLICY_MODE = "fixed"
    elif args.mode == "escape":
        train.FORCE_BLUE_POLICY_MODE = "escape"
    else:
        train.FORCE_BLUE_POLICY_MODE = None

    escape_model, escape_vec_norm = load_escape_policy()
    venv = train.ThreadedMAPPOVecEnv(
        num_sims=args.sims,
        seed_base=args.seed,
        escape_model=escape_model,
        escape_vec_norm=escape_vec_norm,
    )
    venv.set_curriculum_stage(args.stage)
    eval_env = VecNormalize.load(
        os.path.join(train.MODEL_DIR, args.vecnorm),
        venv,
    )
    eval_env.training = False
    eval_env.norm_reward = False
    eval_env.norm_obs = True

    model = PPO.load(
        os.path.join(train.MODEL_DIR, args.model),
        env=eval_env,
        device="cpu",
    )

    results = defaultdict(list)
    episode_stats = []
    sim_stats = [
        {
            "min_dist": np.inf,
            "near_steps": 0,
            "action_norm_sum": 0.0,
            "action_steps": 0,
            "zero_actions": 0,
        }
        for _ in range(args.sims)
    ]
    obs = eval_env.reset()
    episodes = 0
    started = time.time()
    while episodes < args.episodes:
        actions, _ = model.predict(obs, deterministic=True)
        action_norms = np.linalg.norm(actions, axis=1)
        for sim_idx in range(args.sims):
            lo = sim_idx * train.NUM_AGENTS
            hi = lo + train.NUM_AGENTS
            sim_stats[sim_idx]["action_norm_sum"] += float(
                np.mean(action_norms[lo:hi])
            )
            sim_stats[sim_idx]["action_steps"] += 1
            sim_stats[sim_idx]["zero_actions"] += int(
                np.sum(action_norms[lo:hi] < 0.1)
            )

        obs, _, dones, infos = eval_env.step(actions)
        for sim_idx in range(args.sims):
            master = eval_env.venv.masters[sim_idx]
            blue_pos = master.data.xpos[master.blue_id]
            alive_distances = [
                float(np.linalg.norm(master.data.xpos[rid] - blue_pos))
                for i, rid in enumerate(master.red_ids)
                if not master.agent_dead[i]
            ]
            if alive_distances:
                min_dist = min(alive_distances)
                sim_stats[sim_idx]["min_dist"] = min(
                    sim_stats[sim_idx]["min_dist"], min_dist
                )
                if min_dist < 1.0:
                    sim_stats[sim_idx]["near_steps"] += 1

            lo = sim_idx * train.NUM_AGENTS
            hi = lo + train.NUM_AGENTS
            if not np.all(dones[lo:hi]):
                continue
            info = infos[lo]
            mode = info.get("blue_policy_mode", "unknown")
            success = bool(info.get("is_success", False))
            results["all"].append(success)
            results[mode].append(success)
            results["fatal"].append(bool(info.get("episode_fatal_collision", False)))
            results["alive"].append(float(info.get("alive_agents", train.NUM_AGENTS)))
            stats = sim_stats[sim_idx]
            hits = max(0, int(round((train.BLUE_MAX_HP - info["blue_hp"]) /
                                    train.BLUE_DAMAGE_PER_HIT)))
            episode_stats.append(
                {
                    "mode": mode,
                    "success": success,
                    "hits": hits,
                    "min_dist": stats["min_dist"],
                    "near_steps": stats["near_steps"],
                    "alive": float(info.get("alive_agents", train.NUM_AGENTS)),
                    "fatal": bool(info.get("episode_fatal_collision", False)),
                    "action_norm": stats["action_norm_sum"] /
                    max(1, stats["action_steps"]),
                    "zero_action_frac": stats["zero_actions"] /
                    max(1, stats["action_steps"] * train.NUM_AGENTS),
                }
            )
            sim_stats[sim_idx] = {
                "min_dist": np.inf,
                "near_steps": 0,
                "action_norm_sum": 0.0,
                "action_steps": 0,
                "zero_actions": 0,
            }
            episodes += 1
            if episodes >= args.episodes:
                break

    def rate(key):
        values = results[key]
        return float(np.mean(values)) if values else float("nan")

    elapsed = time.time() - started
    completed = episode_stats
    mean = lambda key: (
        float(np.mean([episode[key] for episode in completed]))
        if completed else float("nan")
    )
    print(
        f"stage={args.stage} mode={args.mode} episodes={episodes} "
        f"SR={rate('all') * 100:.1f}% "
        f"fixed={rate('fixed') * 100:.1f}% "
        f"escape={rate('escape') * 100:.1f}% "
        f"fatal={rate('fatal') * 100:.1f}% "
        f"alive={rate('alive') * 100:.1f}% "
        f"hits={mean('hits'):.2f} min_dist={mean('min_dist'):.2f} "
        f"near={mean('near_steps'):.0f} "
        f"act={mean('action_norm'):.3f} zero={mean('zero_action_frac') * 100:.1f}% "
        f"time={elapsed:.1f}s"
    )
    eval_env.close()


if __name__ == "__main__":
    main()
