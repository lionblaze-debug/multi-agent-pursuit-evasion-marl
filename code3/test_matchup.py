"""Evaluate trained and fixed policies in the escaper's final environment.

The environment and observation layout are imported from code3/train.py.
The escape model controls the blue agent, while the pursuer model controls all
red agents inside the environment.

Examples:
    python -s code3/test_matchup.py --episodes 64
    python -s code3/test_matchup.py --test-mode pursuer-vs-fixed-escaper
    python -s code3/test_matchup.py --test-mode escaper-vs-fixed-pursuer
    python -s code3/test_matchup.py --episodes 4 --visualize
"""

import argparse
import csv
import importlib.util
import json
import os
import time

import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common import base_class
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.vec_env import VecNormalize

import escape_policies


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
ESCAPE_TRAIN_PATH = os.path.join(PROJECT_DIR, "code3", "train.py")
ESCAPE_MODEL_DIR = os.path.join(PROJECT_DIR, "code3", "model")
PURSUIT_MODEL_DIR = os.path.join(PROJECT_DIR, "code3", "model")
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "graph")
DEFAULT_SEED = 26_210
TEST_MODE_MATCHUP = "matchup"
TEST_MODE_PURSUER_VS_RULE_ESCAPER = "pursuer-vs-rule-escaper"
TEST_MODE_PURSUER_VS_FIXED_ESCAPER = "pursuer-vs-fixed-escaper"
TEST_MODE_ESCAPER_VS_RULE_PURSUER = "escaper-vs-rule-pursuer"
TEST_MODE_RULE_PURSUER_VS_FIXED_ESCAPER = (
    "rule-pursuer-vs-fixed-escaper"
)
TEST_MODE_FIXED_PURSUER_VS_RULE_ESCAPER = (
    "fixed-pursuer-vs-rule-escaper"
)
TEST_MODE_FIXED_PURSUER_VS_FIXED_ESCAPER = (
    "fixed-pursuer-vs-fixed-escaper"
)
TEST_MODE_RULE_PURSUER_VS_RULE_ESCAPER = (
    "rule-pursuer-vs-rule-escaper"
)
TEST_MODE_ESCAPER_VS_FIXED_PURSUER = (
    "escaper-vs-fixed-pursuer"
)
TEST_MODE_ALL = "all"
TEST_MODES = (
    TEST_MODE_MATCHUP,
    TEST_MODE_PURSUER_VS_RULE_ESCAPER,
    TEST_MODE_PURSUER_VS_FIXED_ESCAPER,
    TEST_MODE_ESCAPER_VS_RULE_PURSUER,
    TEST_MODE_RULE_PURSUER_VS_FIXED_ESCAPER,
    TEST_MODE_FIXED_PURSUER_VS_RULE_ESCAPER,
    TEST_MODE_FIXED_PURSUER_VS_FIXED_ESCAPER,
    TEST_MODE_RULE_PURSUER_VS_RULE_ESCAPER,
    TEST_MODE_ESCAPER_VS_FIXED_PURSUER,
)
TEST_MODE_CHOICES = (
    TEST_MODES
    + (
        TEST_MODE_ALL,
    )
)
TEST_MODE_POLICIES = {
    TEST_MODE_MATCHUP: ("trained_mappo_red", "trained_blue"),
    TEST_MODE_PURSUER_VS_RULE_ESCAPER: (
        "trained_mappo_red",
        "rule_flee_centroid",
    ),
    TEST_MODE_PURSUER_VS_FIXED_ESCAPER: (
        "trained_mappo_red",
        "fixed_flee_unit",
    ),
    TEST_MODE_ESCAPER_VS_RULE_PURSUER: (
        "rule_pursuit_l1_l4",
        "trained_blue",
    ),
    TEST_MODE_RULE_PURSUER_VS_FIXED_ESCAPER: (
        "rule_pursuit_l1_l4",
        "fixed_flee_unit",
    ),
    TEST_MODE_FIXED_PURSUER_VS_RULE_ESCAPER: (
        "fixed_pursuit_l1",
        "rule_flee_centroid",
    ),
    TEST_MODE_FIXED_PURSUER_VS_FIXED_ESCAPER: (
        "fixed_pursuit_l1",
        "fixed_flee_unit",
    ),
    TEST_MODE_RULE_PURSUER_VS_RULE_ESCAPER: (
        "rule_pursuit_l1_l4",
        "rule_flee_centroid",
    ),
    TEST_MODE_ESCAPER_VS_FIXED_PURSUER: (
        "fixed_pursuit_l1",
        "trained_blue",
    ),
}
TEST_MODE_EXPECTATIONS = {
    TEST_MODE_MATCHUP: ("escaper_win_rate", 0.45, 0.55),
    TEST_MODE_PURSUER_VS_RULE_ESCAPER: (
        "pursuer_win_rate",
        0.60,
        1.0,
    ),
    TEST_MODE_PURSUER_VS_FIXED_ESCAPER: (
        "pursuer_win_rate",
        0.70,
        1.0,
    ),
    TEST_MODE_ESCAPER_VS_RULE_PURSUER: (
        "escaper_win_rate",
        0.40,
        1.0,
    ),
    TEST_MODE_RULE_PURSUER_VS_FIXED_ESCAPER: (
        "pursuer_win_rate",
        0.90,
        1.0,
    ),
    TEST_MODE_FIXED_PURSUER_VS_RULE_ESCAPER: (
        "escaper_win_rate",
        0.40,
        1.0,
    ),
    TEST_MODE_FIXED_PURSUER_VS_FIXED_ESCAPER: (
        "escaper_win_rate",
        0.40,
        1.0,
    ),
    TEST_MODE_RULE_PURSUER_VS_RULE_ESCAPER: (
        "escaper_win_rate",
        0.40,
        1.0,
    ),
}

def _load_escape_train_module():
    if not os.path.exists(ESCAPE_TRAIN_PATH):
        raise FileNotFoundError(
            f"Escape training environment not found: {ESCAPE_TRAIN_PATH}"
        )
    spec = importlib.util.spec_from_file_location(
        "escape_train_env",
        ESCAPE_TRAIN_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


escape_train = _load_escape_train_module()

NEW_ESCAPE_MODEL = f"escape_{escape_train.OUTPUT_TAG}_best"
NEW_ESCAPE_VECNORM = (
    f"escape_vec_normalize_{escape_train.OUTPUT_TAG}_best.pkl"
)
if os.path.exists(
    os.path.join(ESCAPE_MODEL_DIR, NEW_ESCAPE_MODEL + ".zip")
):
    DEFAULT_ESCAPE_MODEL = NEW_ESCAPE_MODEL
    DEFAULT_ESCAPE_VECNORM = NEW_ESCAPE_VECNORM
else:
    DEFAULT_ESCAPE_MODEL = None
    DEFAULT_ESCAPE_VECNORM = None

NEW_RED_MODEL = "mappo_code3_lidar_pursuit_v1_best"
NEW_RED_VECNORM = "vec_normalize_code3_lidar_pursuit_v1_best.pkl"
if os.path.exists(os.path.join(PURSUIT_MODEL_DIR, NEW_RED_MODEL + ".zip")):
    DEFAULT_RED_MODEL = NEW_RED_MODEL
    DEFAULT_RED_VECNORM = NEW_RED_VECNORM
else:
    DEFAULT_RED_MODEL = None
    DEFAULT_RED_VECNORM = None
FINAL_STAGE = float(escape_train.EscapeCurriculum().max_stage)
PURSUIT_CAPTURE_RADIUS = 1.10

RED_REL_START = 3
RED_REL_END = RED_REL_START + 3 * escape_train.NUM_AGENTS
RED_DIST_START = RED_REL_END + 3 * escape_train.NUM_AGENTS
RED_DIST_END = RED_DIST_START + escape_train.NUM_AGENTS
LIDAR_START = RED_DIST_END + escape_train.NUM_AGENTS
LIDAR_END = LIDAR_START + escape_train.LIDAR_RAYS
BOUNDARY_START = LIDAR_END + 1
BOUNDARY_END = BOUNDARY_START + 4
LIDAR_DIRECTIONS = np.asarray(
    escape_train.EscapeMasterEnv._build_lidar_directions(),
    dtype=np.float64,
)
ESCAPE_OBS_LAYOUT = escape_policies.EscapeObservationLayout.from_training_module(
    escape_train
)


class PolicyDummyVecEnv:
    """Minimal VecEnv metadata required by VecNormalize.load."""

    def __init__(self, obs_dim):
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


def _resolve_model_file(name, is_vecnorm=False):
    if os.path.isabs(name):
        paths = [name]
    else:
        paths = [
            os.path.join(ESCAPE_MODEL_DIR, name),
            os.path.join(PURSUIT_MODEL_DIR, name),
        ]
    candidates = []
    for path in paths:
        candidates.append(path)
        if not is_vecnorm and not path.endswith(".zip"):
            candidates.append(path + ".zip")
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        "Model file not found in either model directory: "
        + ", ".join(paths)
    )


def _checkpoint_hidden_width(model_path, device):
    _, parameters, _ = load_from_zip_file(
        model_path,
        load_data=False,
        device=device,
    )
    policy_parameters = parameters.get("policy", {})
    first_layer = policy_parameters.get(
        "mlp_extractor.policy_net.0.weight"
    )
    if first_layer is None:
        return None
    return int(first_layer.shape[0])


def _load_ppo_with_net_arch(model_path, hidden_width, device):
    policy_kwargs = {"net_arch": [hidden_width, hidden_width]}
    original_loader = base_class.load_from_zip_file

    def loader_with_policy_kwargs(*args, **kwargs):
        data, parameters, variables = original_loader(*args, **kwargs)
        if data is not None:
            merged_kwargs = dict(data.get("policy_kwargs", {}))
            merged_kwargs.update(policy_kwargs)
            data["policy_kwargs"] = merged_kwargs
        return data, parameters, variables

    base_class.load_from_zip_file = loader_with_policy_kwargs
    try:
        return PPO.load(
            model_path,
            device=device,
            policy_kwargs=policy_kwargs,
        )
    finally:
        base_class.load_from_zip_file = original_loader


def load_policy(model_name, vecnorm_name, obs_dim, device):
    model_path = _resolve_model_file(model_name)
    vecnorm_path = _resolve_model_file(vecnorm_name, is_vecnorm=True)
    hidden_width = _checkpoint_hidden_width(model_path, device)
    if hidden_width is None or hidden_width == 64:
        model = PPO.load(model_path, device=device)
    else:
        model = _load_ppo_with_net_arch(
            model_path,
            hidden_width,
            device,
        )
    vec_normalize = VecNormalize.load(
        vecnorm_path,
        PolicyDummyVecEnv(obs_dim),
    )
    vec_normalize.training = False
    vec_normalize.norm_reward = False
    return model, vec_normalize


def predict_escape_actions(model, vec_normalize, observations):
    normalized_obs = vec_normalize.normalize_obs(observations)
    actions, _ = model.predict(normalized_obs, deterministic=True)
    return np.clip(
        np.asarray(actions, dtype=np.float64).reshape(-1, 3),
        -1.0,
        1.0,
    )


def fixed_escape_actions(observations):
    """The legacy fixed policy: flee nearby pursuers by unit vectors."""
    return escape_policies.fixed_escape_actions(
        observations,
        ESCAPE_OBS_LAYOUT,
    )


def rule_escape_actions(observations):
    """Flee the threat centroid and repel walls and obstacles."""
    return escape_policies.rule_escape_actions(
        observations,
        ESCAPE_OBS_LAYOUT,
    )


def predict_blue_actions(
    model,
    vec_normalize,
    observations,
    policy_mode="trained",
):
    if policy_mode == "fixed":
        return fixed_escape_actions(observations)
    if policy_mode == "rule":
        return rule_escape_actions(observations)
    if model is None:
        return rule_escape_actions(observations)
    return predict_escape_actions(model, vec_normalize, observations)


def finite_min(*values):
    finite_values = [
        float(value)
        for value in values
        if value is not None and np.isfinite(float(value))
    ]
    return min(finite_values) if finite_values else 100.0


def wilson_interval(successes, total, z=1.96):
    if total <= 0:
        return float("nan"), float("nan")
    probability = successes / total
    denominator = 1.0 + z * z / total
    centre = (
        probability + z * z / (2.0 * total)
    ) / denominator
    radius = (
        z
        * np.sqrt(
            probability * (1.0 - probability) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, centre - radius), min(1.0, centre + radius)


def episode_record(info, steps, min_dist):
    captured = bool(info.get("is_captured", False))
    escaped = bool(info.get("is_success", False))
    obstacle_stats = info.get("obstacle_stats", {})
    active_obstacles = sum(
        int(obstacle_stats.get(key, 0))
        for key in (
            "placed_through",
            "placed_hanging",
            "placed_standing",
            "placed_normal",
        )
    )
    episode_min_dist = finite_min(
        min_dist,
        info.get("min_dist"),
    )
    return {
        "pursuer_win": captured,
        "escaper_win": escaped,
        "distance_capture_win": (
            episode_min_dist <= PURSUIT_CAPTURE_RADIUS
        ),
        "unresolved": not captured and not escaped,
        "steps": int(info.get("step_count", steps)),
        "hits": int(info.get("blue_hits", 0)),
        "blue_hp": float(info.get("blue_hp", escape_train.BLUE_MAX_HP)),
        "min_dist": episode_min_dist,
        "alive_reds": int(
            info.get("alive_reds", escape_train.NUM_AGENTS)
        ),
        "corner_episode": bool(info.get("is_corner_episode", False)),
        "pressure_episode": bool(
            info.get("is_pressure_episode", False)
        ),
        "obstacles": active_obstacles,
        "red_spawn_distribution": info.get(
            "red_spawn_distribution",
            "scenario",
        ),
        "red_policy_mode": info.get("red_policy_mode", "unknown"),
    }


def run_parallel(
    args,
    red_model,
    red_vec_norm,
    escape_model,
    escape_vec_norm,
    red_policy_mode=None,
    blue_policy_mode="trained",
):
    venv = escape_train.ThreadedEscapeVecEnv(
        num_sims=args.sims,
        seed_base=args.seed,
        red_model=red_model,
        red_vec_norm=red_vec_norm,
        force_red_policy_mode=red_policy_mode,
        scenario_mode=args.scenario_mode,
        red_spawn_distribution=args.red_spawn_distribution,
        special_obstacle_reduction=args.special_obstacle_reduction,
    )
    venv.set_curriculum_stage(args.stage)

    obs = venv.reset()
    episodes = []
    steps = np.zeros(args.sims, dtype=np.int32)
    min_dists = np.full(args.sims, np.inf, dtype=np.float64)
    started = time.time()

    try:
        while len(episodes) < args.episodes:
            actions = predict_blue_actions(
                escape_model,
                escape_vec_norm,
                obs,
                blue_policy_mode,
            )
            obs, _, dones, infos = venv.step(actions)
            steps += 1

            for sim_idx in range(args.sims):
                min_dists[sim_idx] = finite_min(
                    min_dists[sim_idx],
                    infos[sim_idx].get("min_dist"),
                )
                if not dones[sim_idx]:
                    continue

                record = episode_record(
                    infos[sim_idx],
                    steps[sim_idx],
                    min_dists[sim_idx],
                )
                episodes.append(record)
                steps[sim_idx] = 0
                min_dists[sim_idx] = np.inf

                if (
                    len(episodes) == 1
                    or len(episodes) % args.progress_every == 0
                ):
                    print(
                        f"episodes={len(episodes)}/{args.episodes} "
                        f"pursuer_wins="
                        f"{sum(e['pursuer_win'] for e in episodes)} "
                        f"escaper_wins="
                        f"{sum(e['escaper_win'] for e in episodes)}",
                        flush=True,
                    )
                if len(episodes) >= args.episodes:
                    break
    finally:
        venv.close()

    return episodes, time.time() - started


def run_visual(
    args,
    red_model,
    red_vec_norm,
    escape_model,
    escape_vec_norm,
    red_policy_mode=None,
    blue_policy_mode="trained",
):
    from mujoco import viewer

    env = escape_train.EscapeMasterEnv(
        seed=args.seed,
        red_model=red_model,
        red_vec_norm=red_vec_norm,
        force_red_policy_mode=red_policy_mode,
        scenario_mode=args.scenario_mode,
        red_spawn_distribution=args.red_spawn_distribution,
        special_obstacle_reduction=args.special_obstacle_reduction,
    )
    env.set_curriculum_stage(args.stage)

    episodes = []
    started = time.time()
    with viewer.launch_passive(env.model, env.data) as live_viewer:
        live_viewer.cam.azimuth = 90
        live_viewer.cam.elevation = -55
        live_viewer.cam.distance = 25
        live_viewer.cam.lookat[:] = [0, 0, 0]

        while len(episodes) < args.episodes and live_viewer.is_running():
            obs = env.reset()
            min_dist = np.inf
            steps = 0
            done = False

            while not done and live_viewer.is_running():
                actions = predict_blue_actions(
                    escape_model,
                    escape_vec_norm,
                    obs[None, :],
                    blue_policy_mode,
                )
                obs, _, done, info = env.step(actions[0])
                steps += 1
                min_dist = finite_min(min_dist, info.get("min_dist"))

                live_viewer.sync()
                if args.delay > 0.0:
                    time.sleep(args.delay)

                print(
                    f"\repisode={len(episodes) + 1}/{args.episodes} "
                    f"step={steps}/{escape_train.MAX_STEPS} "
                    f"min_dist={min_dist:.2f}m",
                    end="",
                    flush=True,
                )

            if not done:
                break

            record = episode_record(info, steps, min_dist)
            episodes.append(record)
            outcome = (
                "pursuer captures"
                if record["pursuer_win"]
                else "escaper survives"
            )
            print(
                f"\nepisode={len(episodes)} outcome={outcome} "
                f"steps={record['steps']} hits={record['hits']} "
                f"blue_hp={record['blue_hp']:.1f} "
                f"min_dist={record['min_dist']:.2f}m",
                flush=True,
            )

    return episodes, time.time() - started


def summarize(episodes, elapsed, test_mode=TEST_MODE_MATCHUP):
    count = len(episodes)
    if not count:
        print("No complete episodes were recorded.")
        return {}

    pursuer_wins = sum(int(e["pursuer_win"]) for e in episodes)
    escaper_wins = sum(int(e["escaper_win"]) for e in episodes)
    distance_capture_wins = sum(
        int(e["distance_capture_win"]) for e in episodes
    )
    unresolved = count - pursuer_wins - escaper_wins
    ci_low, ci_high = wilson_interval(escaper_wins, count)
    corner_episodes = [e for e in episodes if e["corner_episode"]]
    corner_escaper_wins = sum(
        int(e["escaper_win"]) for e in corner_episodes
    )
    pressure_episodes = [
        e for e in episodes if e["pressure_episode"]
    ]
    pressure_pursuer_wins = sum(
        int(e["pursuer_win"]) for e in pressure_episodes
    )
    summary = {
        "test_mode": test_mode,
        "red_policy": TEST_MODE_POLICIES[test_mode][0],
        "blue_policy": TEST_MODE_POLICIES[test_mode][1],
        "episodes": count,
        "pursuer_wins": pursuer_wins,
        "escaper_wins": escaper_wins,
        "unresolved": unresolved,
        "pursuer_win_rate": pursuer_wins / count,
        "escaper_win_rate": escaper_wins / count,
        "distance_capture_wins": distance_capture_wins,
        "distance_capture_rate": distance_capture_wins / count,
        "distance_escape_rate": 1.0 - distance_capture_wins / count,
        "escaper_win_rate_ci95_low": ci_low,
        "escaper_win_rate_ci95_high": ci_high,
        "mean_steps": float(np.mean([e["steps"] for e in episodes])),
        "mean_hits": float(np.mean([e["hits"] for e in episodes])),
        "mean_blue_hp": float(
            np.mean([e["blue_hp"] for e in episodes])
        ),
        "mean_min_dist": float(
            np.mean([e["min_dist"] for e in episodes])
        ),
        "mean_alive_reds": float(
            np.mean([e["alive_reds"] for e in episodes])
        ),
        "corner_episodes": len(corner_episodes),
        "corner_escaper_win_rate": (
            corner_escaper_wins / len(corner_episodes)
            if corner_episodes
            else None
        ),
        "pressure_episodes": len(pressure_episodes),
        "pressure_pursuer_win_rate": (
            pressure_pursuer_wins / len(pressure_episodes)
            if pressure_episodes
            else None
        ),
        "elapsed_seconds": float(elapsed),
    }
    expectation = TEST_MODE_EXPECTATIONS.get(test_mode)
    if expectation is not None:
        metric, minimum, maximum = expectation
        observed = float(summary[metric])
        summary["expectation"] = {
            "metric": metric,
            "minimum": minimum,
            "maximum": maximum,
            "passed": minimum <= observed <= maximum,
        }
        distance_metric = (
            "distance_escape_rate"
            if metric == "escaper_win_rate"
            else "distance_capture_rate"
        )
        distance_observed = float(summary[distance_metric])
        summary["distance_expectation"] = {
            "metric": distance_metric,
            "minimum": minimum,
            "maximum": maximum,
            "passed": minimum <= distance_observed <= maximum,
        }

    print(f"\nMatchup summary: {test_mode}")
    print(
        f"red_policy={summary['red_policy']} "
        f"blue_policy={summary['blue_policy']}"
    )
    print(
        f"episodes={count} "
        f"pursuer={pursuer_wins} "
        f"({summary['pursuer_win_rate'] * 100:.1f}%) "
        f"escaper={escaper_wins} "
        f"({summary['escaper_win_rate'] * 100:.1f}%) "
        f"escaper_CI95={ci_low * 100:.1f}-{ci_high * 100:.1f}% "
        f"unresolved={unresolved}"
    )
    print(
        f"distance_rule(radius={PURSUIT_CAPTURE_RADIUS:.2f}m): "
        f"pursuer={distance_capture_wins} "
        f"({summary['distance_capture_rate'] * 100:.1f}%) "
        f"escaper={summary['distance_escape_rate'] * 100:.1f}%"
    )
    print(
        f"steps={summary['mean_steps']:.0f} "
        f"hits={summary['mean_hits']:.2f} "
        f"blue_hp={summary['mean_blue_hp']:.1f} "
        f"min_dist={summary['mean_min_dist']:.2f}m "
        f"alive_reds={summary['mean_alive_reds']:.2f} "
        f"corner_episodes={len(corner_episodes)} "
        f"pressure_episodes={len(pressure_episodes)} "
        f"elapsed={elapsed:.1f}s"
    )
    if "expectation" in summary:
        expectation = summary["expectation"]
        status = "PASS" if expectation["passed"] else "FAIL"
        print(
            f"expectation={status} "
            f"{expectation['metric']}="
            f"{summary[expectation['metric']] * 100:.1f}% "
            f"(target {expectation['minimum'] * 100:.0f}-"
            f"{expectation['maximum'] * 100:.0f}%)"
        )
    if "distance_expectation" in summary:
        expectation = summary["distance_expectation"]
        status = "PASS" if expectation["passed"] else "FAIL"
        print(
            f"distance_expectation={status} "
            f"{expectation['metric']}="
            f"{summary[expectation['metric']] * 100:.1f}% "
            f"(target {expectation['minimum'] * 100:.0f}-"
            f"{expectation['maximum'] * 100:.0f}%)"
        )
    return summary


def stage_label(stage):
    numeric_stage = float(stage)
    if numeric_stage.is_integer():
        return str(int(numeric_stage))
    return f"{numeric_stage:g}"


def result_stem(stage, test_mode=TEST_MODE_MATCHUP):
    stem = f"matchup_escape_env_stage{stage_label(stage)}"
    if test_mode == TEST_MODE_MATCHUP:
        return stem
    return f"{stem}_{test_mode.replace('-', '_')}"


def suite_result_stem(stage):
    return f"matchup_escape_env_stage{stage_label(stage)}_suite"


def save_results(episodes, summary, args, test_mode):
    os.makedirs(args.output_dir, exist_ok=True)
    stem = result_stem(args.stage, test_mode)
    json_path = os.path.join(args.output_dir, stem + ".json")
    csv_path = os.path.join(args.output_dir, stem + ".csv")

    payload = dict(summary)
    payload.update(
        {
            "environment": "code3/train.py",
            "final_training_stage": FINAL_STAGE,
            "pursuit_capture_radius": PURSUIT_CAPTURE_RADIUS,
            "rule_pursuer_speed_ratio": (
                escape_train.RULE_PURSUER_SPEED_RATIO
            ),
            "stage": args.stage,
            "seed": args.seed,
            "scenario_mode": args.scenario_mode,
            "red_spawn_distribution": args.red_spawn_distribution,
            "special_obstacle_reduction": (
                args.special_obstacle_reduction
            ),
            "test_mode": test_mode,
            "red_policy": TEST_MODE_POLICIES[test_mode][0],
            "blue_policy": TEST_MODE_POLICIES[test_mode][1],
            "red_model": (
                args.red_model
                if TEST_MODE_POLICIES[test_mode][0]
                == "trained_mappo_red"
                else None
            ),
            "escape_model": (
                args.escape_model
                if TEST_MODE_POLICIES[test_mode][1] == "trained_blue"
                else None
            ),
            "episodes_detail": episodes,
        }
    )
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)

    fields = [
        "episode",
        "pursuer_win",
        "escaper_win",
        "distance_capture_win",
        "unresolved",
        "steps",
        "hits",
        "blue_hp",
        "min_dist",
        "alive_reds",
        "corner_episode",
        "pressure_episode",
        "obstacles",
        "red_spawn_distribution",
        "red_policy_mode",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index, record in enumerate(episodes, start=1):
            row = dict(record)
            row["episode"] = index
            writer.writerow(row)

    return json_path, csv_path


def save_plot(episodes, args, test_mode):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(
        args.output_dir,
        result_stem(args.stage, test_mode) + ".png",
    )
    pursuer_wins = np.asarray(
        [e["pursuer_win"] for e in episodes],
        dtype=np.float64,
    )
    escaper_wins = np.asarray(
        [e["escaper_win"] for e in episodes],
        dtype=np.float64,
    )
    distance_captures = np.asarray(
        [e["distance_capture_win"] for e in episodes],
        dtype=np.float64,
    )
    indices = np.arange(1, len(pursuer_wins) + 1)
    window = min(10, len(escaper_wins))
    rolling_escape = np.asarray(
        [
            np.mean(escaper_wins[max(0, index - window + 1):index + 1])
            for index in range(len(escaper_wins))
        ]
    )
    rolling_distance_escape = np.asarray(
        [
            np.mean(
                1.0
                - distance_captures[
                    max(0, index - window + 1):index + 1
                ]
            )
            for index in range(len(distance_captures))
        ]
    )

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    pursuit_count = int(np.sum(pursuer_wins))
    escape_count = int(np.sum(escaper_wins))
    distance_capture_count = int(np.sum(distance_captures))
    bars = axes[0].bar(
        ["Capture P", "Survive E", "Dist P", "Dist E"],
        [
            pursuit_count,
            escape_count,
            distance_capture_count,
            len(episodes) - distance_capture_count,
        ],
        color=["#c53b32", "#2869b2", "#d98a33", "#5b9bd5"],
    )
    axes[0].set_title(
        f"Outcomes: {test_mode}\n"
        f"(escape env stage {stage_label(args.stage)})"
    )
    axes[0].set_ylabel("Episodes")
    axes[0].set_ylim(0, len(episodes) * 1.2)
    for bar, value in zip(
        bars,
        [
            pursuit_count,
            escape_count,
            distance_capture_count,
            len(episodes) - distance_capture_count,
        ],
    ):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value}\n({value / len(episodes) * 100:.1f}%)",
            ha="center",
            va="bottom",
        )

    axes[1].plot(
        indices,
        rolling_escape * 100.0,
        color="#2869b2",
        linewidth=2,
        label=f"Escaper survival, window={window}",
    )
    axes[1].plot(
        indices,
        rolling_distance_escape * 100.0,
        color="#d98a33",
        linewidth=2,
        linestyle="--",
        label=f"Distance escaper, window={window}",
    )
    axes[1].axhline(50.0, color="#555555", linestyle="--", linewidth=1)
    axes[1].set_title("Rolling escaper win rate")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Win rate (%)")
    axes[1].set_ylim(0, 100)
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="best")

    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def save_suite_results(results, args):
    os.makedirs(args.output_dir, exist_ok=True)
    stem = suite_result_stem(args.stage)
    json_path = os.path.join(args.output_dir, stem + ".json")
    csv_path = os.path.join(args.output_dir, stem + ".csv")
    stage_config = escape_train.EscapeCurriculum(
        stage=args.stage
    ).get_stage_config()

    payload = {
        "environment": "code3/train.py",
        "final_training_stage": FINAL_STAGE,
        "pursuit_capture_radius": PURSUIT_CAPTURE_RADIUS,
        "rule_pursuer_speed_ratio": (
            escape_train.RULE_PURSUER_SPEED_RATIO
        ),
        "fixed_pursuer_speed_ratio": (
            escape_train.FIXED_PURSUER_SPEED_RATIO
        ),
        "stage": args.stage,
        "stage_config": {
            "blue_speed_ratio": stage_config[0],
            "red_agents": stage_config[1],
            "red_rule_weight": stage_config[2],
            "obstacles": stage_config[3],
        },
        "seed": args.seed,
        "episodes_per_mode": args.episodes,
        "summaries": {
            test_mode: result["summary"]
            for test_mode, result in results.items()
        },
        "episodes_detail": {
            test_mode: result["episodes"]
            for test_mode, result in results.items()
        },
    }
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)

    fields = [
        "test_mode",
        "episode",
        "pursuer_win",
        "escaper_win",
        "distance_capture_win",
        "unresolved",
        "steps",
        "hits",
        "blue_hp",
        "min_dist",
        "alive_reds",
        "corner_episode",
        "pressure_episode",
        "red_policy_mode",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for test_mode, result in results.items():
            for index, record in enumerate(result["episodes"], start=1):
                row = dict(record)
                row["test_mode"] = test_mode
                row["episode"] = index
                writer.writerow(row)
    return json_path, csv_path


def save_suite_plot(results, args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes = [mode for mode in TEST_MODES if mode in results]
    labels = {
        TEST_MODE_MATCHUP: "Trained pursuit\nvs trained escape",
        TEST_MODE_PURSUER_VS_RULE_ESCAPER: (
            "Trained pursuit\nvs rule escape"
        ),
        TEST_MODE_PURSUER_VS_FIXED_ESCAPER: (
            "Trained pursuit\nvs fixed escape"
        ),
        TEST_MODE_ESCAPER_VS_RULE_PURSUER: (
            "Rule pursuit\nvs trained escape"
        ),
        TEST_MODE_RULE_PURSUER_VS_FIXED_ESCAPER: (
            "Rule pursuit\nvs fixed escape"
        ),
        TEST_MODE_FIXED_PURSUER_VS_RULE_ESCAPER: (
            "Fixed pursuit\nvs rule escape"
        ),
        TEST_MODE_FIXED_PURSUER_VS_FIXED_ESCAPER: (
            "Fixed pursuit\nvs fixed escape"
        ),
        TEST_MODE_RULE_PURSUER_VS_RULE_ESCAPER: (
            "Rule pursuit\nvs rule escape"
        ),
        TEST_MODE_ESCAPER_VS_FIXED_PURSUER: (
            "Fixed pursuit\nvs trained escape"
        ),
    }
    capture_rates = [
        results[mode]["summary"]["pursuer_win_rate"] * 100.0
        for mode in modes
    ]
    escape_rates = [
        results[mode]["summary"]["escaper_win_rate"] * 100.0
        for mode in modes
    ]
    distance_pursuit_rates = [
        results[mode]["summary"]["distance_capture_rate"] * 100.0
        for mode in modes
    ]
    distance_escape_rates = [
        results[mode]["summary"]["distance_escape_rate"] * 100.0
        for mode in modes
    ]

    x_positions = np.arange(len(modes))
    width = 0.20
    figure, axis = plt.subplots(
        figsize=(max(12, 2.5 * len(modes)), 5.0)
    )
    capture_bars = axis.bar(
        x_positions - 1.5 * width,
        capture_rates,
        width,
        label="Pursuer captures",
        color="#c53b32",
    )
    escape_bars = axis.bar(
        x_positions - 0.5 * width,
        escape_rates,
        width,
        label="Escaper survives",
        color="#2869b2",
    )
    distance_pursuit_bars = axis.bar(
        x_positions + 0.5 * width,
        distance_pursuit_rates,
        width,
        label=f"Pursuer wins (<= {PURSUIT_CAPTURE_RADIUS:.2f} m)",
        color="#d98a33",
    )
    distance_escape_bars = axis.bar(
        x_positions + 1.5 * width,
        distance_escape_rates,
        width,
        label=f"Escaper wins (> {PURSUIT_CAPTURE_RADIUS:.2f} m)",
        color="#5b9bd5",
    )
    for bars, values in (
        (capture_bars, capture_rates),
        (escape_bars, escape_rates),
        (distance_pursuit_bars, distance_pursuit_rates),
        (distance_escape_bars, distance_escape_rates),
    ):
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{value:.0f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    axis.set_title(
        f"Policy comparison (escape env stage {stage_label(args.stage)})"
    )
    axis.set_ylabel("Rate (%)")
    axis.set_ylim(0, 110)
    axis.set_xticks(x_positions)
    axis.set_xticklabels([labels[mode] for mode in modes])
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    figure.tight_layout()

    output_path = os.path.join(
        args.output_dir,
        suite_result_stem(args.stage) + ".png",
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Run model and fixed-policy matchups in the escaper's final "
            "training environment."
        )
    )
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument(
        "--test-mode",
        choices=TEST_MODE_CHOICES,
        default=TEST_MODE_ALL,
        help="Matchup suite to run; 'all' includes model-vs-model.",
    )
    parser.add_argument("--stage", type=float, default=FINAL_STAGE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--sims", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--red-model", default=DEFAULT_RED_MODEL)
    parser.add_argument("--red-vecnorm", default=DEFAULT_RED_VECNORM)
    parser.add_argument("--escape-model", default=DEFAULT_ESCAPE_MODEL)
    parser.add_argument(
        "--escape-vecnorm",
        default=DEFAULT_ESCAPE_VECNORM,
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--scenario-mode",
        choices=escape_train.SCENARIO_MODES,
        default="mixed",
        help=(
            "Start-state distribution. Use 'normal' for 100-HP fixed-rule "
            "validation."
        ),
    )
    parser.add_argument(
        "--red-spawn-distribution",
        choices=escape_train.RED_SPAWN_DISTRIBUTIONS,
        default="scenario",
        help=(
            "Use scenario-specific close red spawns or uniformly random "
            "positions across the arena."
        ),
    )
    parser.add_argument(
        "--special-obstacle-reduction",
        type=int,
        default=None,
        help=(
            "Obstacles removed from special starts. Use 0 to keep all "
            "Stage-9 obstacles."
        ),
    )
    parser.add_argument(
        "--rule-speed-ratio",
        type=float,
        default=None,
        help="Override the rule pursuer speed multiplier.",
    )
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--delay", type=float, default=0.02)
    parser.add_argument("--no-plot", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    if args.episodes <= 0:
        raise ValueError("--episodes must be positive")
    if args.sims <= 0:
        raise ValueError("--sims must be positive")
    if args.progress_every <= 0:
        raise ValueError("--progress-every must be positive")
    if (
        args.special_obstacle_reduction is not None
        and not 0 <= args.special_obstacle_reduction
        <= escape_train.MAX_OBSTACLES
    ):
        raise ValueError(
            "--special-obstacle-reduction must be in "
            f"[0, {escape_train.MAX_OBSTACLES}]"
        )
    if args.rule_speed_ratio is not None:
        if not 0.0 < args.rule_speed_ratio <= 1.0:
            raise ValueError("--rule-speed-ratio must be in (0, 1]")
        escape_train.RULE_PURSUER_SPEED_RATIO = args.rule_speed_ratio
    if args.visualize and args.sims != 1:
        print("Visualization uses one simulation; overriding --sims to 1.")
        args.sims = 1

    selected_modes = (
        TEST_MODES
        if args.test_mode == TEST_MODE_ALL
        else (args.test_mode,)
    )
    need_red_model = any(
        TEST_MODE_POLICIES[mode][0] == "trained_mappo_red"
        for mode in selected_modes
    )
    need_escape_model = any(
        TEST_MODE_POLICIES[mode][1] == "trained_blue"
        for mode in selected_modes
    )

    if need_red_model:
        red_model, red_vec_norm = load_policy(
            args.red_model,
            args.red_vecnorm,
            escape_train.RED_TOTAL_OBS_DIM,
            args.device,
        )
    else:
        red_model, red_vec_norm = None, None

    if need_escape_model:
        escape_model, escape_vec_norm = load_policy(
            args.escape_model,
            args.escape_vecnorm,
            escape_train.BLUE_TOTAL_OBS_DIM,
            args.device,
        )
    else:
        escape_model, escape_vec_norm = None, None

    stage_config = escape_train.EscapeCurriculum(
        stage=args.stage
    ).get_stage_config()
    print(
        f"environment=code3/train.py "
        f"final_stage={stage_label(FINAL_STAGE)} "
        f"test_stage={stage_label(args.stage)} "
        f"seed={args.seed} episodes={args.episodes} "
        f"scenario={args.scenario_mode} "
        f"red_spawn={args.red_spawn_distribution} "
        f"special_obs_reduction={args.special_obstacle_reduction}"
    )
    print(
        f"stage_config blue_ratio={stage_config[0]:.2f} "
        f"red_agents={stage_config[1]} "
        f"red_rule_weight={stage_config[2]:.2f} "
        f"obstacles={stage_config[3]}"
    )

    results = {}
    for mode_index, test_mode in enumerate(selected_modes, start=1):
        red_policy, blue_policy = TEST_MODE_POLICIES[test_mode]
        mode_red_model = (
            red_model
            if red_policy == "trained_mappo_red"
            else None
        )
        mode_escape_model = (
            escape_model
            if blue_policy == "trained_blue"
            else None
        )
        mode_red_policy = (
            "mappo"
            if red_policy == "trained_mappo_red"
            else (
                "fixed"
                if red_policy == "fixed_pursuit_l1"
                else "rule"
            )
        )
        mode_blue_policy = {
            "trained_blue": "trained",
            "fixed_flee_unit": "fixed",
            "rule_flee_centroid": "rule",
        }[blue_policy]
        print(
            f"\nrun={mode_index}/{len(selected_modes)} "
            f"test_mode={test_mode} red_policy={red_policy} "
            f"blue_policy={blue_policy}"
        )

        if args.visualize:
            episodes, elapsed = run_visual(
                args,
                mode_red_model,
                red_vec_norm,
                mode_escape_model,
                escape_vec_norm,
                mode_red_policy,
                mode_blue_policy,
            )
        else:
            episodes, elapsed = run_parallel(
                args,
                mode_red_model,
                red_vec_norm,
                mode_escape_model,
                escape_vec_norm,
                mode_red_policy,
                mode_blue_policy,
            )

        summary = summarize(episodes, elapsed, test_mode)
        if not episodes:
            continue

        results[test_mode] = {
            "episodes": episodes,
            "summary": summary,
            "elapsed": elapsed,
        }
        json_path, csv_path = save_results(
            episodes,
            summary,
            args,
            test_mode,
        )
        print(f"json={json_path}")
        print(f"csv={csv_path}")
        if not args.no_plot:
            plot_path = save_plot(episodes, args, test_mode)
            print(f"plot={plot_path}")

    if args.test_mode == TEST_MODE_ALL and results:
        json_path, csv_path = save_suite_results(results, args)
        print(f"\nsuite_json={json_path}")
        print(f"suite_csv={csv_path}")
        if not args.no_plot:
            plot_path = save_suite_plot(results, args)
            print(f"suite_plot={plot_path}")


if __name__ == "__main__":
    main()
