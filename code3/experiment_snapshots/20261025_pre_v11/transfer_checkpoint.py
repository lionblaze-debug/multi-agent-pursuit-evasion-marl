"""Expand a code2 escape checkpoint to the code3 lidar observation layout.

The policy observations are identical except that code3 uses a 64-ray lidar
instead of code2's 16-ray sensor. This utility maps the first linear layer by
field, using the closest ray direction for the expanded lidar block, and keeps
all source files untouched.
"""

import argparse
import importlib.util
import os
import sys

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
MODEL_DIR = os.path.join(SCRIPT_DIR, "model")


class PolicyDummyVecEnv:
    """Minimal VecEnv metadata needed by VecNormalize."""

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


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_numpy2_pickle_aliases():
    """Allow NumPy 2 checkpoints to deserialize under NumPy 1.26."""
    import numpy.core as numpy_core

    for name in (
        "numeric",
        "multiarray",
        "umath",
        "_multiarray_umath",
    ):
        value = getattr(numpy_core, name, None)
        if value is not None:
            sys.modules[f"numpy._core.{name}"] = value


def _resolve_path(value, suffix):
    path = os.path.expanduser(value)
    if not os.path.isabs(path):
        path = os.path.abspath(path)
    if not path.endswith(suffix):
        path += suffix
    return os.path.abspath(path)


def _nearest_ray_indices(source_directions, target_directions):
    source = np.asarray(source_directions, dtype=np.float64)
    target = np.asarray(target_directions, dtype=np.float64)
    similarity = target @ source.T
    return np.argmax(similarity, axis=1)


def _build_index_map(source_module, target_module):
    source_rays = int(source_module.LIDAR_RAYS)
    target_rays = int(target_module.LIDAR_RAYS)
    source_global = int(source_module.BLUE_GLOBAL_DIM)
    target_global = int(target_module.BLUE_GLOBAL_DIM)
    if source_global != target_global:
        raise ValueError(
            "Global observation dimensions differ: "
            f"{source_global} != {target_global}"
        )

    source_tail = 1 + 4 + 2
    target_tail = source_tail
    source_prefix = (
        int(source_module.BLUE_LOCAL_DIM)
        - source_rays
        - source_tail
    )
    target_prefix = (
        int(target_module.BLUE_LOCAL_DIM)
        - target_rays
        - target_tail
    )
    if source_prefix != target_prefix:
        raise ValueError(
            "Non-lidar local observation layouts differ: "
            f"{source_prefix} != {target_prefix}"
        )

    source_directions = source_module.EscapeMasterEnv._build_lidar_directions()
    target_directions = target_module.EscapeMasterEnv._build_lidar_directions()
    ray_map = _nearest_ray_indices(source_directions, target_directions)

    target_to_source = np.full(
        int(target_module.BLUE_TOTAL_OBS_DIM),
        -1,
        dtype=np.int64,
    )

    source_index = 0
    target_index = 0
    for _ in range(source_prefix):
        target_to_source[target_index] = source_index
        source_index += 1
        target_index += 1
    for target_ray, source_ray in enumerate(ray_map):
        target_to_source[target_index + target_ray] = source_index + int(source_ray)
    source_index += source_rays
    target_index += target_rays
    for _ in range(source_tail):
        target_to_source[target_index] = source_index
        source_index += 1
        target_index += 1
    for _ in range(source_global):
        target_to_source[target_index] = source_index
        source_index += 1
        target_index += 1

    if source_index != int(source_module.BLUE_TOTAL_OBS_DIM):
        raise ValueError("Source observation traversal is incomplete")
    if target_index != target_to_source.size:
        raise ValueError("Target observation map is incomplete")
    if np.any(target_to_source < 0):
        raise ValueError("Observation map contains unmapped fields")
    return target_to_source


def _expand_linear(linear, index_map):
    target_dim = int(index_map.size)
    expanded = th.nn.Linear(
        target_dim,
        int(linear.out_features),
        bias=linear.bias is not None,
    ).to(device=linear.weight.device, dtype=linear.weight.dtype)
    with th.no_grad():
        for target_index, source_index in enumerate(index_map):
            expanded.weight[:, target_index] = linear.weight[:, source_index]
        if linear.bias is not None:
            expanded.bias.copy_(linear.bias)
    return expanded


def _expand_model(model, target_dim, target_to_source):
    source_dim = int(np.max(target_to_source)) + 1
    first_layers = (
        model.policy.mlp_extractor.policy_net[0],
        model.policy.mlp_extractor.value_net[0],
    )
    for name, layer in zip(("policy_net", "value_net"), first_layers):
        if not isinstance(layer, th.nn.Linear):
            raise TypeError(f"Expected a Linear first layer in {name}")
        if int(layer.in_features) != source_dim:
            raise ValueError(
                f"Source {name} input dimension "
                f"{layer.in_features} does not match "
                f"{source_dim}"
            )

    for name, attr in (
        ("policy_net", "policy_net"),
        ("value_net", "value_net"),
    ):
        network = getattr(model.policy.mlp_extractor, attr)
        network[0] = _expand_linear(network[0], target_to_source)

    observation_space = spaces.Box(
        low=-np.inf,
        high=np.inf,
        shape=(int(target_dim),),
        dtype=np.float32,
    )
    model.observation_space = observation_space
    model.policy.observation_space = observation_space


def _expand_vec_normalize(source_path, target_dim, target_to_source):
    source_env = PolicyDummyVecEnv(
        int(np.max(target_to_source)) + 1
    )
    source_vec = VecNormalize.load(source_path, source_env)
    target_env = PolicyDummyVecEnv(int(target_dim))
    target_vec = VecNormalize(
        target_env,
        training=source_vec.training,
        norm_obs=source_vec.norm_obs,
        norm_reward=source_vec.norm_reward,
        clip_obs=source_vec.clip_obs,
        clip_reward=source_vec.clip_reward,
        gamma=source_vec.gamma,
        epsilon=source_vec.epsilon,
    )
    target_vec.obs_rms.mean = np.asarray(
        source_vec.obs_rms.mean,
        dtype=np.float64,
    )[target_to_source]
    target_vec.obs_rms.var = np.asarray(
        source_vec.obs_rms.var,
        dtype=np.float64,
    )[target_to_source]
    target_vec.obs_rms.count = float(source_vec.obs_rms.count)
    target_vec.ret_rms.mean = np.asarray(
        source_vec.ret_rms.mean,
        dtype=np.float64,
    ).copy()
    target_vec.ret_rms.var = np.asarray(
        source_vec.ret_rms.var,
        dtype=np.float64,
    ).copy()
    target_vec.ret_rms.count = float(source_vec.ret_rms.count)
    target_vec.returns = np.asarray(
        source_vec.returns,
        dtype=np.float64,
    ).copy()
    return target_vec


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-model", required=True)
    parser.add_argument("--source-vecnorm", required=True)
    parser.add_argument("--output-tag", required=True)
    parser.add_argument(
        "--source-train",
        default=os.path.join(PROJECT_DIR, "code2", "train.py"),
    )
    parser.add_argument(
        "--target-train",
        default=os.path.join(SCRIPT_DIR, "train.py"),
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    _install_numpy2_pickle_aliases()
    source_module = _load_module("code2_train_transfer", args.source_train)
    target_module = _load_module("code3_train_transfer", args.target_train)
    target_to_source = _build_index_map(
        source_module,
        target_module,
    )

    source_model_path = _resolve_path(
        args.source_model,
        ".zip",
    )
    source_vecnorm_path = _resolve_path(
        args.source_vecnorm,
        ".pkl",
    )
    model = PPO.load(source_model_path, device="cpu")
    _expand_model(
        model,
        int(target_module.BLUE_TOTAL_OBS_DIM),
        target_to_source,
    )
    vec_normalize = _expand_vec_normalize(
        source_vecnorm_path,
        int(target_module.BLUE_TOTAL_OBS_DIM),
        target_to_source,
    )

    os.makedirs(MODEL_DIR, exist_ok=True)
    output_model = os.path.join(
        MODEL_DIR,
        f"escape_{args.output_tag}",
    )
    output_vecnorm = os.path.join(
        MODEL_DIR,
        f"escape_vec_normalize_{args.output_tag}.pkl",
    )
    model.save(output_model)
    vec_normalize.save(output_vecnorm)
    print(
        f"source={source_model_path}\n"
        f"target_obs_dim={target_module.BLUE_TOTAL_OBS_DIM}\n"
        f"model={output_model}.zip\n"
        f"vecnorm={output_vecnorm}"
    )


if __name__ == "__main__":
    main()
