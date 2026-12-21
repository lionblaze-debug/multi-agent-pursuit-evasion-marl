"""Evaluate a pursuer checkpoint against the code2 escape policy.

The escape policy and pursuer policy are both deterministic. Reusing the same
seed base makes the old/new pursuer comparison paired at the scenario level.

Example:
    python -s code2/diagnose_matchup.py --episodes 64 --stage 9
"""

import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import train
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize


class DummyVecEnv:
    def __init__(self, obs_dim):
        from gymnasium import spaces

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )
        self.num_envs = 1
        self.render_mode = None


def _resolve_model_path(name):
    if os.path.isabs(name):
        return name
    return os.path.join(train.MODEL_DIR, name)


def load_normalized_policy(model_name, vecnorm_name, obs_dim):
    model_path = _resolve_model_path(model_name)
    vecnorm_path = _resolve_model_path(vecnorm_name)
    if not os.path.exists(model_path):
        model_path += ".zip"
    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)
    if not os.path.exists(vecnorm_path):
        raise FileNotFoundError(vecnorm_path)

    model = PPO.load(model_path, device="cpu")
    vec_norm = VecNormalize.load(vecnorm_path, DummyVecEnv(obs_dim))
    vec_norm.training = False
    vec_norm.norm_reward = False
    return model, vec_norm


def wilson_interval(successes, total, z=1.96):
    if total <= 0:
        return float("nan"), float("nan")
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    radius = (
        z
        * np.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return max(0.0, centre - radius), min(1.0, centre + radius)


def current_min_distance(master):
    blue_pos = master.data.xpos[master.blue_id]
    distances = [
        float(np.linalg.norm(master.data.xpos[rid] - blue_pos))
        for i, rid in enumerate(master.red_ids)
        if not master.agent_dead[i]
    ]
    return min(distances) if distances else 100.0


def run_evaluation(args):
    red_model, red_vec_norm = load_normalized_policy(
        args.red_model,
        args.red_vecnorm,
        train.RED_TOTAL_OBS_DIM,
    )
    escape_model, escape_vec_norm = load_normalized_policy(
        args.escape_model,
        args.escape_vecnorm,
        train.BLUE_TOTAL_OBS_DIM,
    )

    if args.separation is not None:
        train.SEPARATION_TARGET_DIST = args.separation
    if args.contact_slowdown_steps is not None:
        train.RED_CONTACT_SLOWDOWN_STEPS = args.contact_slowdown_steps
    if args.contact_slowdown_ratio is not None:
        train.RED_CONTACT_SLOWDOWN_RATIO = args.contact_slowdown_ratio
    if args.blue_damage is not None:
        train.BLUE_DAMAGE_PER_HIT = args.blue_damage
    if args.invuln_steps is not None:
        train.BLUE_INVULN_STEPS = args.invuln_steps
    if args.min_start_distance is not None:
        train.MIN_START_DISTANCE = args.min_start_distance
    if args.clamp_speeds:
        train.CLAMP_BODY_SPEEDS = True
    if args.blue_ratio is not None:
        original_get_stage_config = train.EscapeCurriculum.get_stage_config

        def get_stage_config_with_override(curriculum):
            config = original_get_stage_config(curriculum)
            return (args.blue_ratio,) + tuple(config[1:])

        train.EscapeCurriculum.get_stage_config = (
            get_stage_config_with_override
        )

    venv = train.ThreadedEscapeVecEnv(
        num_sims=args.sims,
        seed_base=args.seed,
        red_model=red_model,
        red_vec_norm=red_vec_norm,
    )
    venv.set_curriculum_stage(args.stage)

    max_episodes = args.episodes
    obs = venv.reset()
    episodes = []
    steps = np.zeros(args.sims, dtype=np.int32)
    min_dist = np.full(args.sims, np.inf, dtype=np.float64)
    near_steps = np.zeros(args.sims, dtype=np.int32)
    action_norm_sum = np.zeros(args.sims, dtype=np.float64)
    started = time.time()

    while len(episodes) < max_episodes:
        norm_obs = escape_vec_norm.normalize_obs(obs)
        blue_actions, _ = escape_model.predict(norm_obs, deterministic=True)
        blue_actions = np.clip(
            np.asarray(blue_actions, dtype=np.float64).reshape(args.sims, 3),
            -1.0,
            1.0,
        )
        action_norm_sum += np.linalg.norm(blue_actions, axis=1)

        obs, _, dones, infos = venv.step(blue_actions)
        steps += 1

        for sim_idx in range(args.sims):
            if dones[sim_idx]:
                info = infos[sim_idx]
                episode_min_dist = min(
                    float(min_dist[sim_idx]),
                    float(info.get("min_dist", 100.0)),
                )
                episodes.append(
                    {
                        "escape_success": bool(info.get("is_success", False)),
                        "captured": bool(info.get("is_captured", False)),
                        "steps": int(steps[sim_idx]),
                        "hits": int(info.get("blue_hits", 0)),
                        "blue_hp": float(info.get("blue_hp", 0.0)),
                        "min_dist": episode_min_dist,
                        "near_steps": int(near_steps[sim_idx]),
                        "alive_reds": int(
                            info.get("alive_reds", train.NUM_AGENTS)
                        ),
                        "corner": bool(info.get("is_corner_episode", False)),
                        "action_norm": float(
                            action_norm_sum[sim_idx] / max(1, steps[sim_idx])
                        ),
                    }
                )
                steps[sim_idx] = 0
                min_dist[sim_idx] = np.inf
                near_steps[sim_idx] = 0
                action_norm_sum[sim_idx] = 0.0
                if len(episodes) >= max_episodes:
                    break
            else:
                dist = current_min_distance(venv.masters[sim_idx])
                min_dist[sim_idx] = min(min_dist[sim_idx], dist)
                near_steps[sim_idx] += int(dist < 1.0)

    venv.close()
    return episodes, time.time() - started


def summarize(episodes, label, elapsed):
    if not episodes:
        print(f"{label}: no completed episodes")
        return

    arrays = defaultdict(list)
    for episode in episodes:
        arrays["escape"].append(episode["escape_success"])
        arrays["captured"].append(episode["captured"])
        arrays["steps"].append(episode["steps"])
        arrays["hits"].append(episode["hits"])
        arrays["blue_hp"].append(episode["blue_hp"])
        arrays["min_dist"].append(episode["min_dist"])
        arrays["near_steps"].append(episode["near_steps"])
        arrays["alive_reds"].append(episode["alive_reds"])
        arrays["action_norm"].append(episode["action_norm"])
        group = "corner" if episode["corner"] else "normal"
        arrays[f"escape_{group}"].append(episode["escape_success"])

    n = len(episodes)
    escape_wins = int(np.sum(arrays["escape"]))
    capture_wins = int(np.sum(arrays["captured"]))
    ci_low, ci_high = wilson_interval(escape_wins, n)

    print(f"\n[{label}]")
    print(
        f"episodes={n} escape_wins={escape_wins} ({escape_wins / n * 100:.1f}%, "
        f"95%CI {ci_low * 100:.1f}-{ci_high * 100:.1f}%) "
        f"capture_wins={capture_wins} ({capture_wins / n * 100:.1f}%) "
        f"draws={n - escape_wins - capture_wins}"
    )
    print(
        f"hits={np.mean(arrays['hits']):.2f} "
        f"blue_hp={np.mean(arrays['blue_hp']):.1f} "
        f"steps={np.mean(arrays['steps']):.0f} "
        f"min_dist={np.mean(arrays['min_dist']):.2f} "
        f"near_steps={np.mean(arrays['near_steps']):.0f} "
        f"alive_reds={np.mean(arrays['alive_reds']):.2f} "
        f"blue_action_norm={np.mean(arrays['action_norm']):.3f} "
        f"elapsed={elapsed:.1f}s"
    )
    hit_counts = np.asarray(arrays["hits"], dtype=np.int32)
    hit_histogram = ", ".join(
        f"{hits}:{int(np.sum(hit_counts == hits))}"
        for hits in range(int(hit_counts.max()) + 1)
    )
    print(f"hit_histogram={hit_histogram}")
    for group in ("normal", "corner"):
        values = arrays[f"escape_{group}"]
        if values:
            print(
                f"{group}: escape_wins={int(np.sum(values))}/{len(values)} "
                f"({np.mean(values) * 100:.1f}%)"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--red-model",
        default=train.RED_MODEL_NAME,
        help="Pursuer model file, relative to code2/model.",
    )
    parser.add_argument(
        "--red-vecnorm",
        default=train.RED_VECNORM_NAME,
        help="Pursuer VecNormalize file, relative to code2/model.",
    )
    parser.add_argument(
        "--escape-model",
        default="escape_escape_hp_v1_best",
    )
    parser.add_argument(
        "--escape-vecnorm",
        default="escape_vec_normalize_escape_hp_v1_best.pkl",
    )
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--stage", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=26_210)
    parser.add_argument("--sims", type=int, default=train.NUM_SIMS)
    parser.add_argument("--separation", type=float)
    parser.add_argument("--contact-slowdown-steps", type=int)
    parser.add_argument("--contact-slowdown-ratio", type=float)
    parser.add_argument("--blue-damage", type=float)
    parser.add_argument("--invuln-steps", type=int)
    parser.add_argument("--min-start-distance", type=float)
    parser.add_argument("--blue-ratio", type=float)
    parser.add_argument("--clamp-speeds", action="store_true")
    args = parser.parse_args()

    episodes, elapsed = run_evaluation(args)
    summarize(episodes, args.red_model, elapsed)


if __name__ == "__main__":
    main()
