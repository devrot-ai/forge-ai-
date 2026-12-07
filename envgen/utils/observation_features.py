"""Shared feature extraction for structured EnvGen observations."""

from __future__ import annotations

import numpy as np

from envgen.utils.types import Observation


def extract_observation_features(observation: Observation) -> np.ndarray:
    """Convert an environment observation into a normalized feature vector."""
    state = observation.state

    agent_pos = state.get("agent_pos", [0, 0])
    goal_pos = state.get("goal_pos", state.get("exit_pos", [0, 0]))
    default_grid_size = state.get("grid_size", 5)
    grid_width = max(
        state.get("grid_width", state.get("maze_width", default_grid_size)), 1
    )
    grid_height = max(
        state.get("grid_height", state.get("maze_height", default_grid_size)), 1
    )
    grid_extent = max(grid_width, grid_height)

    agent_x = agent_pos[0] / grid_width if len(agent_pos) > 0 else 0.0
    agent_y = agent_pos[1] / grid_height if len(agent_pos) > 1 else 0.0
    goal_x = goal_pos[0] / grid_width if len(goal_pos) > 0 else 0.0
    goal_y = goal_pos[1] / grid_height if len(goal_pos) > 1 else 0.0

    items_remaining = state.get("items_remaining", 0)
    items_collected = state.get("items_collected", 0)
    max_items = max(state.get("num_items", 3), 1)

    dist_to_goal = (abs(agent_x - goal_x) + abs(agent_y - goal_y)) / 2.0

    visited = state.get("visited", 0)
    visited_ratio = visited / (grid_width * grid_height)

    current_step = state.get("current_step", 0)
    max_steps = max(state.get("max_steps", 50), 1)
    step_ratio = current_step / max_steps

    return np.array(
        [
            agent_x,
            agent_y,
            goal_x,
            goal_y,
            items_remaining / max_items,
            items_collected / max_items,
            dist_to_goal,
            visited_ratio,
            step_ratio,
            1.0 / grid_extent,
        ],
        dtype=np.float32,
    )
