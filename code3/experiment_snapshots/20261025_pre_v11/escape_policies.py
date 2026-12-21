"""Shared fixed and rule escape policies.

The observation layout mirrors ``code2/train.py``. Keeping the policies here
lets both evaluation and aligned pursuer training use identical actions.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EscapeObservationLayout:
    num_agents: int
    lidar_rays: int
    lidar_max_range: float
    wall_inner_center_limit: float
    lidar_directions: np.ndarray

    @classmethod
    def from_training_module(cls, training_module):
        return cls(
            num_agents=int(training_module.NUM_AGENTS),
            lidar_rays=int(training_module.LIDAR_RAYS),
            lidar_max_range=float(training_module.LIDAR_MAX_RANGE),
            wall_inner_center_limit=float(
                training_module.WALL_INNER_CENTER_LIMIT
            ),
            lidar_directions=np.asarray(
                training_module.EscapeMasterEnv._build_lidar_directions(),
                dtype=np.float64,
            ),
        )

    @property
    def red_rel_start(self):
        return 3

    @property
    def red_rel_end(self):
        return self.red_rel_start + 3 * self.num_agents

    @property
    def red_dist_start(self):
        return self.red_rel_end + 3 * self.num_agents

    @property
    def red_dist_end(self):
        return self.red_dist_start + self.num_agents

    @property
    def lidar_start(self):
        return self.red_dist_end + self.num_agents

    @property
    def lidar_end(self):
        return self.lidar_start + self.lidar_rays

    @property
    def boundary_start(self):
        return self.lidar_end + 1

    @property
    def boundary_end(self):
        return self.boundary_start + 4


def fixed_escape_actions(observations, layout):
    """Flee nearby pursuers by unit vectors."""
    observations = np.asarray(observations, dtype=np.float64)
    if observations.ndim == 1:
        observations = observations[None, :]

    red_rel = observations[
        :, layout.red_rel_start:layout.red_rel_end
    ].reshape(-1, layout.num_agents, 3)
    boundary = (
        observations[:, layout.boundary_start:layout.boundary_end]
        * layout.lidar_max_range
    )
    actions = np.zeros((observations.shape[0], 3), dtype=np.float64)

    for batch_idx in range(observations.shape[0]):
        escape = np.zeros(3, dtype=np.float64)
        for red_idx in range(layout.num_agents):
            relative = red_rel[batch_idx, red_idx]
            if abs(relative[2] + 5.0) < 1e-3:
                continue
            away = -relative
            norm = np.linalg.norm(away)
            if norm > 1e-8:
                escape += away / norm

        x_pos = layout.wall_inner_center_limit - boundary[batch_idx, 0]
        y_pos = layout.wall_inner_center_limit - boundary[batch_idx, 2]
        escape[0] += 1.5 if x_pos < -8.0 else 0.0
        escape[0] -= 1.5 if x_pos > 8.0 else 0.0
        escape[1] += 1.5 if y_pos < -8.0 else 0.0
        escape[1] -= 1.5 if y_pos > 8.0 else 0.0

        norm = np.linalg.norm(escape)
        direction = (
            escape / norm
            if norm > 1e-8
            else np.array([1.0, 0.0, 0.0])
        )
        actions[batch_idx] = np.clip(direction, -1.0, 1.0)
    return actions


def rule_escape_actions(observations, layout):
    """Flee the threat centroid and repel walls and obstacles."""
    observations = np.asarray(observations, dtype=np.float64)
    if observations.ndim == 1:
        observations = observations[None, :]

    red_rel = observations[
        :, layout.red_rel_start:layout.red_rel_end
    ].reshape(-1, layout.num_agents, 3)
    boundary = (
        observations[:, layout.boundary_start:layout.boundary_end]
        * layout.lidar_max_range
    )
    lidar = (
        observations[:, layout.lidar_start:layout.lidar_end]
        * layout.lidar_max_range
    )
    actions = np.zeros((observations.shape[0], 3), dtype=np.float64)

    for batch_idx in range(observations.shape[0]):
        alive_relatives = [
            red_rel[batch_idx, red_idx]
            for red_idx in range(layout.num_agents)
            if abs(red_rel[batch_idx, red_idx, 2] + 5.0) >= 1e-3
        ]
        if alive_relatives:
            centroid_relative = np.mean(alive_relatives, axis=0)
            escape = -centroid_relative
        else:
            escape = np.zeros(3, dtype=np.float64)

        norm = np.linalg.norm(escape)
        escape = (
            escape / norm
            if norm > 1e-8
            else np.array([1.0, 0.0, 0.0])
        )

        wall_normals = (
            np.array([1.0, 0.0, 0.0]),
            np.array([-1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, -1.0, 0.0]),
        )
        for clearance, normal in zip(boundary[batch_idx], wall_normals):
            if clearance < 0.8:
                escape += normal * (0.8 - clearance) * 2.0

        for ray_distance, ray_direction in zip(
            lidar[batch_idx],
            layout.lidar_directions,
        ):
            if ray_distance < 0.8:
                escape -= ray_direction * (0.8 - ray_distance) * 2.0

        norm = np.linalg.norm(escape)
        direction = (
            escape / norm
            if norm > 1e-8
            else np.array([1.0, 0.0, 0.0])
        )
        actions[batch_idx] = np.clip(direction, -1.0, 1.0)
    return actions
