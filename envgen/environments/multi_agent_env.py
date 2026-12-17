"""Multi-agent competitive environment.

This environment implements a multi-agent scenario where two agents operate on a
shared grid, competing or cooperating to collect items. It demonstrates the
framework's ability to handle multi-agent interactions.

Game mechanics:
- Two agents on a shared grid
- Items scattered across the grid
- First agent to collect target count wins (competitive mode)
- In cooperative mode, both agents share rewards

Skills trained:
- navigation: Moving efficiently on the grid
- planning: Strategizing item collection order
- reasoning: Adapting to opponent behavior
- efficiency: Collecting items in fewer steps
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

from envgen.environments.base import Environment, EnvironmentConfig
from envgen.utils.types import Action, DifficultyLevel, Observation


class MultiAgentEnvironment(Environment):
    """Multi-agent competitive/cooperative environment on a shared grid.

    Two agents operate on a shared grid, competing or cooperating to collect items.
    Configuration parameters control:
    - Grid size: Width and height of the grid
    - Number of items: Items scattered on the grid
    - Target count: Items needed to win (competitive mode)
    - Cooperation mode: Competitive vs cooperative rewards
    - Visibility range: How far each agent can see

    Actions:
    - move up/down/left/right: Move in cardinal directions
    - collect: Collect item at current position
    - noop: Do nothing

    Observation:
    - own_position: Agent's current position
    - opponent_position: Last known opponent position (may be hidden)
    - visible_items: Items within visibility range
    - own_inventory: Items collected by this agent
    - opponent_inventory: Items collected by opponent (may be hidden)

    `step_agents` advances both players from their selected actions and returns
    separate observations, rewards, and info dictionaries for each player.
    """

    # Action definitions
    ACTION_UP = "up"
    ACTION_DOWN = "down"
    ACTION_LEFT = "left"
    ACTION_RIGHT = "right"
    ACTION_COLLECT = "collect"
    ACTION_NOOP = "noop"

    def __init__(self, config: EnvironmentConfig):
        super().__init__(config)

        # Parse config parameters
        params = config.parameters

        # Grid configuration
        difficulty = config.difficulty
        if difficulty == DifficultyLevel.EASY:
            self.grid_width: int = 8
            self.grid_height: int = 8
            self.num_items: int = 5
            self.target_count: int = 3
            self.visibility_range: int = 4
        elif difficulty == DifficultyLevel.MEDIUM:
            self.grid_width = 12
            self.grid_height = 12
            self.num_items = 8
            self.target_count = 5
            self.visibility_range = 3
        elif difficulty == DifficultyLevel.HARD:
            self.grid_width = 16
            self.grid_height = 16
            self.num_items = 12
            self.target_count = 7
            self.visibility_range = 2
        else:  # EXPERT
            self.grid_width = 20
            self.grid_height = 20
            self.num_items = 15
            self.target_count = 10
            self.visibility_range = 2

        # Override with explicit params
        self.grid_width = params.get("grid_width", self.grid_width)
        self.grid_height = params.get("grid_height", self.grid_height)
        self.num_items = params.get("num_items", self.num_items)
        self.target_count = params.get("target_count", self.target_count)
        self.visibility_range = params.get("visibility_range", self.visibility_range)
        self.cooperation_mode: bool = params.get("cooperation_mode", False)

        for name, value in (
            ("grid_width", self.grid_width),
            ("grid_height", self.grid_height),
            ("num_items", self.num_items),
            ("target_count", self.target_count),
            ("visibility_range", self.visibility_range),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")

        if "target_count" not in params:
            self.target_count = min(self.target_count, self.num_items)

        if self.grid_width <= 0:
            raise ValueError("grid_width must be a positive integer")
        if self.grid_height <= 0:
            raise ValueError("grid_height must be a positive integer")
        if self.num_items < 0:
            raise ValueError("num_items must be non-negative")
        if self.target_count < 1 or self.target_count > self.num_items:
            raise ValueError("target_count must be between 1 and num_items")
        if self.visibility_range < 0:
            raise ValueError("visibility_range must be non-negative")

        required_cells = self.num_items + 2
        if self.grid_width * self.grid_height < required_cells:
            raise ValueError(
                "Grid must have at least "
                f"{required_cells} cells to place two players and all items"
            )

        # State variables
        self.agent_pos: Tuple[int, int] = (0, 0)
        self.opponent_pos: Tuple[int, int] = (0, 0)
        self.items: List[Tuple[int, int]] = []
        self.agent_inventory: int = 0
        self.opponent_inventory: int = 0
        self.opponent_last_known: Optional[Tuple[int, int]] = None
        self.winner: Optional[str] = None

        # Available actions
        self._available_actions: List[Action] = [
            Action("move", {"direction": self.ACTION_UP}),
            Action("move", {"direction": self.ACTION_DOWN}),
            Action("move", {"direction": self.ACTION_LEFT}),
            Action("move", {"direction": self.ACTION_RIGHT}),
            Action("collect", {}),
            Action("noop", {}),
        ]

    def reset(self) -> Observation:
        """Reset the environment with new random positions."""
        self.current_step = 0
        self._done = False
        self.agent_inventory = 0
        self.opponent_inventory = 0
        self.winner = None

        # Place agent at random position
        self.agent_pos = (
            self._rng.randint(0, self.grid_width - 1),
            self._rng.randint(0, self.grid_height - 1),
        )

        # Place opponent at random position (not on agent)
        while True:
            self.opponent_pos = (
                self._rng.randint(0, self.grid_width - 1),
                self._rng.randint(0, self.grid_height - 1),
            )
            if self.opponent_pos != self.agent_pos:
                break

        self.opponent_last_known = self.opponent_pos

        # Scatter items
        self.items = []
        for _ in range(self.num_items):
            while True:
                pos = (
                    self._rng.randint(0, self.grid_width - 1),
                    self._rng.randint(0, self.grid_height - 1),
                )
                if (
                    pos not in self.items
                    and pos != self.agent_pos
                    and pos != self.opponent_pos
                ):
                    self.items.append(pos)
                    break

        return self.get_observation()

    def step(self, action: Action) -> tuple[Observation, float, bool, Dict[str, Any]]:
        """Execute an action and update the environment."""
        if self._done:
            return self.get_observation(), 0.0, True, {}

        reward = 0.0
        info: Dict[str, Any] = {}
        skills_this_step: List[str] = []

        action_type = action.action_type
        params = action.parameters or {}

        # Handle primary agent action
        if action_type == "move":
            reward, info, skills_this_step = self._handle_move(
                params.get("direction", "")
            )
        elif action_type == "collect":
            reward, info, skills_this_step = self._handle_collect()
        elif action_type == "noop":
            pass

        # Step penalty for efficiency
        reward -= 0.05

        # Simulate opponent action (simple random policy)
        self._simulate_opponent()

        # Check win conditions
        if self.agent_inventory >= self.target_count:
            self.winner = "agent"
            reward += 10.0
            self._done = True
            info["result"] = "win"
        elif self.opponent_inventory >= self.target_count:
            self.winner = "opponent"
            reward -= 5.0
            self._done = True
            info["result"] = "lose"

        # Check if all items collected
        if (
            not self.items
            and self.agent_inventory + self.opponent_inventory >= self.num_items
        ):
            if self.cooperation_mode:
                reward += 5.0
            elif self.agent_inventory > self.opponent_inventory:
                reward += 5.0
                self.winner = "agent"
                info["result"] = "win"
            elif self.agent_inventory < self.opponent_inventory:
                reward -= 3.0
                self.winner = "opponent"
                info["result"] = "lose"
            self._done = True

        if self.current_step + 1 >= self.max_steps:
            if not self._done:
                info["truncated"] = True
            self._done = True
            if self.winner is None:
                if self.agent_inventory > self.opponent_inventory:
                    self.winner = "agent"
                    info["result"] = "win"
                elif self.agent_inventory < self.opponent_inventory:
                    self.winner = "opponent"
                    info["result"] = "lose"
                else:
                    info["result"] = "draw"

        skills_this_step.extend(["navigation", "planning"])
        info["skills_demonstrated"] = skills_this_step
        info["agent_inventory"] = self.agent_inventory
        info["opponent_inventory"] = self.opponent_inventory

        self.current_step += 1

        return self.get_observation(), self._scale_reward(reward), self._done, info

    def step_agents(
        self, actions: List[Action]
    ) -> tuple[List[Observation], List[float], bool, List[Dict[str, Any]]]:
        """Apply one action per player and return player-specific outcomes."""
        if len(actions) != 2:
            raise ValueError(f"Expected actions for 2 players, got {len(actions)}")
        if self._done:
            return (
                [self.get_agent_observation(index) for index in range(2)],
                [0.0, 0.0],
                True,
                [{}, {}],
            )

        rewards = [0.0, 0.0]
        infos: List[Dict[str, Any]] = [{}, {}]
        skills: List[List[str]] = [[], []]
        positions = [self.agent_pos, self.opponent_pos]

        for player_index, action in enumerate(actions):
            action_params = action.parameters or {}
            if action.action_type == "move":
                direction = action_params.get("direction", "")
                deltas = {
                    self.ACTION_UP: (0, -1),
                    self.ACTION_DOWN: (0, 1),
                    self.ACTION_LEFT: (-1, 0),
                    self.ACTION_RIGHT: (1, 0),
                }
                if direction not in deltas:
                    rewards[player_index] -= 0.1
                    infos[player_index]["error"] = "invalid direction"
                else:
                    dx, dy = deltas[direction]
                    positions[player_index] = (
                        max(
                            0, min(self.grid_width - 1, positions[player_index][0] + dx)
                        ),
                        max(
                            0,
                            min(self.grid_height - 1, positions[player_index][1] + dy),
                        ),
                    )
                    skills[player_index].append("navigation")

        if positions[0] == positions[1]:
            for player_index in range(2):
                rewards[player_index] -= 0.5
                infos[player_index]["collision"] = True

        self.agent_pos, self.opponent_pos = positions
        contested_positions = set()
        if (
            actions[0].action_type == actions[1].action_type == "collect"
            and positions[0] == positions[1]
            and positions[0] in self.items
        ):
            contested_positions.add(positions[0])

        for player_index, action in enumerate(actions):
            if action.action_type == "collect":
                position = positions[player_index]
                inventory_attribute = (
                    "agent_inventory" if player_index == 0 else "opponent_inventory"
                )
                if position in contested_positions:
                    rewards[player_index] -= 0.2
                    infos[player_index]["collected"] = False
                    infos[player_index]["contested"] = True
                elif position in self.items:
                    self.items.remove(position)
                    setattr(
                        self,
                        inventory_attribute,
                        getattr(self, inventory_attribute) + 1,
                    )
                    rewards[player_index] += 2.0
                    infos[player_index]["collected"] = True
                    skills[player_index].extend(["reasoning", "efficiency"])
                else:
                    rewards[player_index] -= 0.2
                    infos[player_index]["collected"] = False

            rewards[player_index] -= 0.05

        if self.cooperation_mode:
            shared_reward = sum(rewards)
            rewards = [shared_reward, shared_reward]

        self.current_step += 1
        inventories = [self.agent_inventory, self.opponent_inventory]
        target_winners = [
            index
            for index, inventory in enumerate(inventories)
            if inventory >= self.target_count
        ]
        if self.cooperation_mode and target_winners:
            self.winner = "team"
            rewards = [reward + 10.0 for reward in rewards]
            for info in infos:
                info["result"] = "complete"
            self._done = True
        elif len(target_winners) == 2:
            self.winner = None
            for info in infos:
                info["result"] = "draw"
            self._done = True
        elif target_winners:
            winner_index = target_winners[0]
            self.winner = "agent" if winner_index == 0 else "opponent"
            loser_index = 1 - winner_index
            rewards[winner_index] += 10.0
            rewards[loser_index] -= 5.0
            infos[winner_index]["result"] = "win"
            infos[loser_index]["result"] = "lose"
            self._done = True

        if not self._done and not self.items and sum(inventories) >= self.num_items:
            if self.cooperation_mode:
                self.winner = "team"
                rewards = [reward + 5.0 for reward in rewards]
                for info in infos:
                    info["result"] = "complete"
            elif inventories[0] > inventories[1]:
                self.winner = "agent"
                rewards[0] += 5.0
                rewards[1] -= 3.0
                infos[0]["result"] = "win"
                infos[1]["result"] = "lose"
            elif inventories[1] > inventories[0]:
                self.winner = "opponent"
                rewards[1] += 5.0
                rewards[0] -= 3.0
                infos[1]["result"] = "win"
                infos[0]["result"] = "lose"
            else:
                for info in infos:
                    info["result"] = "draw"
            self._done = True

        if self.current_step >= self.max_steps:
            if not self._done:
                for info in infos:
                    info["truncated"] = True
            self._done = True
            if self.winner is None and not self.cooperation_mode:
                if inventories[0] > inventories[1]:
                    self.winner = "agent"
                    infos[0]["result"] = "win"
                    infos[1]["result"] = "lose"
                elif inventories[1] > inventories[0]:
                    self.winner = "opponent"
                    infos[1]["result"] = "win"
                    infos[0]["result"] = "lose"
                else:
                    for info in infos:
                        info["result"] = "draw"
            elif self.winner is None:
                for info in infos:
                    info["result"] = "incomplete"

        for player_index, info in enumerate(infos):
            info["skills_demonstrated"] = skills[player_index]
            info["agent_inventory"] = inventories[player_index]
            info["opponent_inventory"] = inventories[1 - player_index]

        return (
            [self.get_agent_observation(index) for index in range(2)],
            [self._scale_reward(reward) for reward in rewards],
            self._done,
            infos,
        )

    def get_observation(self) -> Observation:
        """Return the current observation."""
        return self.get_agent_observation(0)

    def get_agent_observation(self, agent_index: int) -> Observation:
        """Return the observation from one player's perspective."""
        if agent_index not in (0, 1):
            raise ValueError(f"Expected agent index 0 or 1, got {agent_index}")

        if agent_index == 0:
            own_position = self.agent_pos
            opponent_position = self.opponent_pos
            own_inventory = self.agent_inventory
            opponent_inventory = self.opponent_inventory
        else:
            own_position = self.opponent_pos
            opponent_position = self.agent_pos
            own_inventory = self.opponent_inventory
            opponent_inventory = self.agent_inventory

        # Determine visible items (within visibility range)
        visible_items = [
            (x, y)
            for x, y in self.items
            if abs(x - own_position[0]) + abs(y - own_position[1])
            <= self.visibility_range
        ]

        # Determine if opponent is visible
        opponent_visible = (
            abs(opponent_position[0] - own_position[0])
            + abs(opponent_position[1] - own_position[1])
        ) <= self.visibility_range

        # Check if there's an item at current position
        item_at_position = own_position in self.items

        state = {
            "own_position": list(own_position),
            "opponent_position": list(opponent_position) if opponent_visible else None,
            "visible_items": visible_items,
            "item_at_position": item_at_position,
            "own_inventory": own_inventory,
            "opponent_inventory": opponent_inventory if opponent_visible else None,
            "target_count": self.target_count,
            "grid_width": self.grid_width,
            "grid_height": self.grid_height,
            "remaining_items": len(self.items),
            "current_step": self.current_step,
            "max_steps": self.max_steps,
        }

        return Observation(state=state)

    def get_available_actions(self) -> List[Action]:
        """Return the list of valid actions."""
        return self._available_actions.copy()

    def render(self) -> str:
        """Return a text representation of the grid."""
        grid = [["." for _ in range(self.grid_width)] for _ in range(self.grid_height)]

        # Mark items
        for x, y in self.items:
            if 0 <= y < self.grid_height and 0 <= x < self.grid_width:
                grid[y][x] = "*"

        # Mark opponent
        ox, oy = self.opponent_pos
        if 0 <= oy < self.grid_height and 0 <= ox < self.grid_width:
            grid[oy][ox] = "O"

        # Mark agent
        ax, ay = self.agent_pos
        if 0 <= ay < self.grid_height and 0 <= ax < self.grid_width:
            grid[ay][ax] = "@"

        lines = []
        for row in grid:
            lines.append(" ".join(row))

        info = (
            f"Agent: {self.agent_inventory}/{self.target_count} | "
            f"Opponent: {self.opponent_inventory}/{self.target_count}"
        )
        lines.append(info)

        return "\n".join(lines)

    def _handle_move(self, direction: str) -> tuple[float, Dict[str, Any], List[str]]:
        """Handle a move action."""
        reward = 0.0
        info = {}
        skills = []

        dx, dy = 0, 0
        if direction == self.ACTION_UP:
            dy = -1
        elif direction == self.ACTION_DOWN:
            dy = 1
        elif direction == self.ACTION_LEFT:
            dx = -1
        elif direction == self.ACTION_RIGHT:
            dx = 1
        else:
            return -0.1, {"error": "invalid direction"}, []

        new_x = max(0, min(self.grid_width - 1, self.agent_pos[0] + dx))
        new_y = max(0, min(self.grid_height - 1, self.agent_pos[1] + dy))
        self.agent_pos = (new_x, new_y)

        # Collision with opponent
        if self.agent_pos == self.opponent_pos:
            reward -= 0.5
            info["collision"] = True

        skills.append("navigation")
        return reward, info, skills

    def _handle_collect(self) -> tuple[float, Dict[str, Any], List[str]]:
        """Handle a collect action."""
        reward = 0.0
        info = {}
        skills = []

        if self.agent_pos in self.items:
            self.items.remove(self.agent_pos)
            self.agent_inventory += 1
            reward += 2.0
            info["collected"] = True
            skills.extend(["reasoning", "efficiency"])
        else:
            reward -= 0.2
            info["collected"] = False

        return reward, info, skills

    def _simulate_opponent(self) -> None:
        """Simulate opponent behavior using a simple heuristic policy."""
        # Find nearest item to opponent
        if not self.items:
            return

        nearest = None
        nearest_dist = float("inf")
        for item in self.items:
            dist = abs(item[0] - self.opponent_pos[0]) + abs(
                item[1] - self.opponent_pos[1]
            )
            if dist < nearest_dist:
                nearest_dist = dist
                nearest = item

        if nearest:
            # Move toward nearest item
            dx = 0
            dy = 0
            if nearest[0] > self.opponent_pos[0]:
                dx = 1
            elif nearest[0] < self.opponent_pos[0]:
                dx = -1
            elif nearest[1] > self.opponent_pos[1]:
                dy = 1
            elif nearest[1] < self.opponent_pos[1]:
                dy = -1
            else:
                # At the item, collect it
                self.items.remove(nearest)
                self.opponent_inventory += 1
                return

            new_x = max(0, min(self.grid_width - 1, self.opponent_pos[0] + dx))
            new_y = max(0, min(self.grid_height - 1, self.opponent_pos[1] + dy))
            self.opponent_pos = (new_x, new_y)

            # Check if opponent collected an item
            if self.opponent_pos in self.items:
                self.items.remove(self.opponent_pos)
                self.opponent_inventory += 1
