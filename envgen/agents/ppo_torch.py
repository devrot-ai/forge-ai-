"""PyTorch-based PPO agent with neural network policy.

This agent implements Proximal Policy Optimization using PyTorch neural
networks for both the policy (action selection) and value function
(state value estimation). It supports the EnvGen-LLM agent interface
and can be dropped into the training pipeline.

Requires: pip install torch numpy
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
from typing import Any, Dict, List, Optional

import numpy as np

from envgen.agents.base import Agent
from envgen.utils.observation_features import extract_observation_features
from envgen.utils.types import Action, Episode, Observation

logger = logging.getLogger(__name__)


class PPOAgentTorch(Agent):
    """PPO agent with PyTorch neural networks.

    Uses two MLP networks:
    - Policy network: maps flattened observations to action probabilities
    - Value network: maps flattened observations to state values

    Training uses the clipped surrogate objective from PPO with
    Generalized Advantage Estimation (GAE) for advantage computation.
    """

    def __init__(
        self, name: str = "ppo_torch", config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name, config)

        try:
            global torch
            import torch
        except ImportError:
            raise ImportError(
                "The 'torch' package is required for PPOAgentTorch. "
                "Install it with: pip install torch"
            )

        # PPO hyperparameters
        self.learning_rate: float = self.config.get("learning_rate", 3e-4)
        self.discount_factor: float = self.config.get("discount_factor", 0.99)
        self.gae_lambda: float = self.config.get("gae_lambda", 0.95)
        self.clip_epsilon: float = self.config.get("clip_epsilon", 0.2)
        self.ent_coef: float = self.config.get("ent_coef", 0.01)
        self.vf_coef: float = self.config.get("vf_coef", 0.5)
        self.max_grad_norm: float = self.config.get("max_grad_norm", 0.5)
        self.ppo_epochs: int = self.config.get("ppo_epochs", 4)

        # Exploration (for action selection during interaction)
        self.epsilon: float = self.config.get("initial_epsilon", 0.3)
        self.epsilon_min: float = self.config.get("epsilon_min", 0.05)
        self.epsilon_decay: float = self.config.get("epsilon_decay", 0.98)

        # Network architecture
        self.hidden_size: int = self.config.get("hidden_size", 128)
        self.num_layers: int = self.config.get("num_layers", 2)

        # Automatic Mixed Precision
        self.use_amp: bool = self.config.get("use_amp", False)
        self.scaler: Optional[Any] = self._create_grad_scaler(torch)

        # Observation/action dimensions (set after first observation)
        self.obs_dim: Optional[int] = None
        self.action_dim: Optional[int] = None

        # Networks
        self.policy_net = None
        self.value_net = None
        self.optimizer = None

        # Training buffer
        self.buffer: List[Dict[str, Any]] = []
        self.max_buffer_size: int = self.config.get("max_buffer_size", 2048)
        self._pending_action_metadata: Dict[str, Any] = {}

        # Stats
        self.update_count: int = 0
        self.total_reward_history: List[float] = []

    def _create_grad_scaler(self, torch: Any) -> Optional[Any]:
        """Create a gradient scaler when mixed precision is enabled."""
        if not self.use_amp:
            return None
        try:
            return torch.amp.GradScaler("cuda" if torch.cuda.is_available() else None)
        except (AttributeError, Exception):
            return torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    def _init_networks(self, obs_dim: int, action_dim: int) -> None:
        """Initialize neural networks once dimensions are known."""
        import torch
        import torch.nn as nn

        # Build policy network: obs -> hidden layers -> action logits
        policy_layers = [nn.Linear(obs_dim, self.hidden_size)]
        for _ in range(self.num_layers - 1):
            policy_layers.append(nn.ReLU())
            policy_layers.append(nn.Linear(self.hidden_size, self.hidden_size))
        policy_layers.append(nn.Linear(self.hidden_size, action_dim))
        self.policy_net = nn.Sequential(*policy_layers)

        # Build value network: obs -> hidden layers -> value
        value_layers = [nn.Linear(obs_dim, self.hidden_size)]
        for _ in range(self.num_layers - 1):
            value_layers.append(nn.ReLU())
            value_layers.append(nn.Linear(self.hidden_size, self.hidden_size))
        value_layers.append(nn.Linear(self.hidden_size, 1))
        self.value_net = nn.Sequential(*value_layers)

        # Optimizer
        all_params = list(self.policy_net.parameters()) + list(
            self.value_net.parameters()
        )
        self.optimizer = torch.optim.Adam(all_params, lr=self.learning_rate)

        logger.info(
            f"PPOAgentTorch networks initialized: obs_dim={obs_dim}, "
            f"action_dim={action_dim}, hidden={self.hidden_size}"
        )

    def _flatten_observation(self, observation: Observation) -> np.ndarray:
        """Convert an observation into the shared normalized feature vector."""
        return extract_observation_features(observation)

    def _get_obs_dim(self) -> int:
        """Return the observation feature dimension."""
        return 10  # Fixed feature vector size

    def _encode_action(self, action: Action, available_actions: List[Action]) -> int:
        """Encode an action as an index into available actions."""
        action_type = action.action_type
        action_params = (
            json.dumps(action.parameters, sort_keys=True) if action.parameters else ""
        )

        for i, avail in enumerate(available_actions):
            avail_type = avail.action_type
            avail_params = (
                json.dumps(avail.parameters, sort_keys=True) if avail.parameters else ""
            )
            if avail_type == action_type and avail_params == action_params:
                return i
        return 0  # Default to first action if not found

    def _decode_action(
        self, action_idx: int, available_actions: List[Action]
    ) -> Action:
        """Decode an action index back to an Action object."""
        idx = min(max(action_idx, 0), len(available_actions) - 1)
        return available_actions[idx]

    def select_action(
        self, observation: Observation, available_actions: List[Action]
    ) -> Action:
        """Select an action using the policy network with epsilon-greedy exploration."""
        import torch

        # Initialize networks on first call
        if self.policy_net is None:
            self.obs_dim = self._get_obs_dim()
            self.action_dim = len(available_actions)
            self._init_networks(self.obs_dim, self.action_dim)

        # Handle variable action space: if action count changed, rebuild
        if self.action_dim != len(available_actions):
            self.action_dim = len(available_actions)
            self._init_networks(self.obs_dim, self.action_dim)

        # Flatten observation
        obs_vec = self._flatten_observation(observation)
        obs_tensor = torch.FloatTensor(obs_vec).unsqueeze(0)

        # Get action probabilities from policy
        with torch.no_grad():
            logits = self.policy_net(obs_tensor)
            probs = torch.softmax(logits, dim=-1)

        epsilon = min(max(float(self.epsilon), 0.0), 1.0)
        if random.random() < epsilon:
            action_idx = random.randrange(len(available_actions))
        else:
            action_idx = torch.multinomial(probs, num_samples=1).item()

        behavior_probability = (1.0 - epsilon) * probs[
            0, action_idx
        ].item() + epsilon / len(available_actions)
        self._pending_action_metadata = {
            "action_index": action_idx,
            "behavior_log_prob": math.log(max(behavior_probability, 1e-8)),
            "epsilon": epsilon,
            "action_count": len(available_actions),
        }
        return self._decode_action(action_idx, available_actions)

    def _get_action_metadata(
        self, observation: Observation, action: Action
    ) -> Dict[str, Any]:
        """Return and clear metadata recorded for the most recently selected action."""
        metadata = self._pending_action_metadata
        self._pending_action_metadata = {}
        return dict(metadata)

    def _get_rollout_metadata(self, transition: Any) -> Dict[str, Any]:
        """Return PPO metadata stored on a collected transition, if present."""
        metadata = transition.info.get("_agent", {})
        return metadata if isinstance(metadata, dict) else {}

    def train(self, episodes: List[Episode]) -> Dict[str, float]:
        """Train the agent using PPO with GAE advantage estimation.

        Args:
            episodes: List of completed episodes.

        Returns:
            Training metrics including policy loss, value loss, and entropy.
        """
        import torch

        if not episodes:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        # Collect transitions from episodes
        transitions = []
        for episode in episodes:
            for index, transition in enumerate(episode.transitions):
                is_episode_end = index == len(episode.transitions) - 1
                transitions.append((transition, is_episode_end))

        if not transitions:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        # Initialize networks if not yet done
        if self.policy_net is None:
            self.obs_dim = self._get_obs_dim()
            default_actions = self._reconstruct_actions(transitions[0][0])
            self.action_dim = len(default_actions)
            self._init_networks(self.obs_dim, self.action_dim)

        # Store in buffer
        self.buffer.extend(
            [
                {
                    "obs": self._flatten_observation(t.observation),
                    "next_obs": self._flatten_observation(t.next_observation),
                    "action": self._get_rollout_metadata(t).get(
                        "action_index",
                        self._encode_action(t.action, self._reconstruct_actions(t)),
                    ),
                    "old_log_prob": self._get_rollout_metadata(t).get(
                        "behavior_log_prob"
                    ),
                    "epsilon": self._get_rollout_metadata(t).get("epsilon", 0.0),
                    "action_count": self._get_rollout_metadata(t).get(
                        "action_count", self.action_dim
                    ),
                    "reward": t.reward,
                    "terminated": bool(
                        t.done
                        and not t.info.get(
                            "truncated", t.info.get("TimeLimit.truncated", False)
                        )
                    ),
                    "episode_end": is_episode_end,
                }
                for t, is_episode_end in transitions
            ]
        )

        if len(self.buffer) > self.max_buffer_size:
            self.buffer = self.buffer[-self.max_buffer_size :]

        # Train if we have enough data
        if len(self.buffer) < 32:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        # Convert buffer to tensors
        obs_array = np.array([b["obs"] for b in self.buffer], dtype=np.float32)
        next_obs_array = np.array(
            [b["next_obs"] for b in self.buffer], dtype=np.float32
        )
        action_array = np.array([b["action"] for b in self.buffer], dtype=np.int64)
        reward_array = np.array([b["reward"] for b in self.buffer], dtype=np.float32)
        terminated_array = np.array(
            [b["terminated"] for b in self.buffer], dtype=np.float32
        )

        obs_tensor = torch.FloatTensor(obs_array)
        next_obs_tensor = torch.FloatTensor(next_obs_array)
        action_tensor = torch.LongTensor(action_array)
        reward_tensor = torch.FloatTensor(reward_array)
        terminated_tensor = torch.FloatTensor(terminated_array)
        action_epsilon_tensor = torch.FloatTensor([b["epsilon"] for b in self.buffer])
        action_count_tensor = torch.FloatTensor(
            [b["action_count"] or self.action_dim for b in self.buffer]
        )

        # Compute GAE advantages
        with torch.no_grad():
            values = self.value_net(obs_tensor).squeeze(-1)
            next_values = self.value_net(next_obs_tensor).squeeze(-1)
            old_policy_probs = torch.softmax(self.policy_net(obs_tensor), dim=-1)
            old_action_probs = old_policy_probs.gather(
                1, action_tensor.unsqueeze(1)
            ).squeeze(1)
            fallback_old_probs = (
                1 - action_epsilon_tensor
            ) * old_action_probs + action_epsilon_tensor / action_count_tensor
            old_log_probs = torch.tensor(
                [
                    (
                        b["old_log_prob"]
                        if b["old_log_prob"] is not None
                        else math.log(max(fallback_old_probs[i].item(), 1e-8))
                    )
                    for i, b in enumerate(self.buffer)
                ],
                dtype=torch.float32,
            )
            for i, rollout in enumerate(self.buffer):
                if rollout["old_log_prob"] is None:
                    rollout["old_log_prob"] = old_log_probs[i].item()

        advantages = torch.zeros_like(reward_tensor)
        gae = 0.0

        for t in reversed(range(len(reward_tensor))):
            next_value = next_values[t]
            delta = (
                reward_tensor[t]
                + self.discount_factor * next_value * (1 - terminated_tensor[t])
                - values[t]
            )
            continuation = 0.0 if self.buffer[t]["episode_end"] else 1.0
            gae = (
                delta
                + self.discount_factor
                * self.gae_lambda
                * (1 - terminated_tensor[t])
                * continuation
                * gae
            )
            advantages[t] = gae

        # Normalize advantages
        if advantages.std() > 0:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # PPO updates
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0

        for epoch in range(self.ppo_epochs):
            # Current policy probabilities (with AMP if enabled)
            if self.use_amp and self.scaler is not None:
                with torch.amp.autocast(
                    "cuda" if torch.cuda.is_available() else "cpu",
                    enabled=torch.cuda.is_available(),
                ):
                    logits = self.policy_net(obs_tensor)
                    probs = torch.softmax(logits, dim=-1)
                    log_probs = torch.log_softmax(logits, dim=-1)
            else:
                logits = self.policy_net(obs_tensor)
                probs = torch.softmax(logits, dim=-1)
                log_probs = torch.log_softmax(logits, dim=-1)

            # Compare the current behavior policy with the policy that generated
            # each rollout action, including epsilon-greedy exploration.
            action_policy_probs = probs.gather(1, action_tensor.unsqueeze(1)).squeeze(1)
            action_probs = (
                1 - action_epsilon_tensor
            ) * action_policy_probs + action_epsilon_tensor / action_count_tensor
            action_log_probs = torch.log(action_probs.clamp_min(1e-8))
            ratio = torch.exp(action_log_probs - old_log_probs)

            # Clipped surrogate objective
            surr1 = ratio * advantages
            surr2 = (
                torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon)
                * advantages
            )
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss (with AMP if enabled)
            if self.use_amp and self.scaler is not None:
                with torch.amp.autocast(
                    "cuda" if torch.cuda.is_available() else "cpu",
                    enabled=torch.cuda.is_available(),
                ):
                    current_values = self.value_net(obs_tensor).squeeze(-1)
            else:
                current_values = self.value_net(obs_tensor).squeeze(-1)
            returns = advantages + values.detach()
            value_loss = torch.nn.functional.mse_loss(current_values, returns)

            # Entropy bonus for exploration
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()

            # Combined loss
            loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

            # Optimize (with AMP scaler if enabled)
            self.optimizer.zero_grad()
            if self.use_amp and self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(self.policy_net.parameters())
                    + list(self.value_net.parameters()),
                    self.max_grad_norm,
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.policy_net.parameters())
                    + list(self.value_net.parameters()),
                    self.max_grad_norm,
                )
                self.optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy += entropy.item()

        # Decay exploration
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # Update stats
        self.update_count += 1
        for episode in episodes:
            self.total_reward_history.append(episode.total_reward)
            self.total_episodes_trained += 1
            self.total_steps_trained += episode.length

        self.buffer.clear()

        return {
            "policy_loss": total_policy_loss / self.ppo_epochs,
            "value_loss": total_value_loss / self.ppo_epochs,
            "entropy": total_entropy / self.ppo_epochs,
            "num_updates": self.update_count,
            "epsilon": self.epsilon,
        }

    def _reconstruct_actions(self, transition: Any) -> List[Action]:
        """Reconstruct a list of available actions for encoding.

        Since we don't have the exact available actions at training time,
        we use a default set of actions based on the environment type.
        """
        # Default action set for puzzle environment
        return [
            Action("move", {"direction": "up"}),
            Action("move", {"direction": "down"}),
            Action("move", {"direction": "left"}),
            Action("move", {"direction": "right"}),
            Action("collect", {}),
            Action("check_goal", {}),
        ]

    def save(self, path: str) -> None:
        """Save the agent's state including neural network weights."""
        import torch

        save_data = {
            "name": self.name,
            "config": self.config,
            "agent_id": self.agent_id,
            "total_episodes_trained": self.total_episodes_trained,
            "total_steps_trained": self.total_steps_trained,
            "update_count": self.update_count,
            "epsilon": self.epsilon,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "total_reward_history": self.total_reward_history[-100:],  # Last 100
        }

        # Save network state dicts
        if self.policy_net is not None:
            save_data["policy_state_dict"] = self.policy_net.state_dict()
        if self.value_net is not None:
            save_data["value_state_dict"] = self.value_net.state_dict()
        if self.optimizer is not None:
            save_data["optimizer_state_dict"] = self.optimizer.state_dict()
        if self.scaler is not None:
            save_data["scaler_state_dict"] = self.scaler.state_dict()

        # Save to path
        os.makedirs(
            os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True
        )

        # Save network weights separately (for torch.load compatibility)
        weights_path = path + ".pt"
        torch.save(save_data, weights_path)

        # Save metadata as JSON
        meta_path = path + ".json"
        meta_save = {
            k: v for k, v in save_data.items() if not k.endswith("_state_dict")
        }
        with open(meta_path, "w") as f:
            json.dump(meta_save, f, indent=2, default=str)

        logger.info(f"PPOAgentTorch saved to {path}")

    def load(self, path: str) -> None:
        """Load the agent's state including neural network weights."""
        import torch

        weights_path = path + ".pt"
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

        save_data = torch.load(weights_path, map_location="cpu", weights_only=True)

        # Restore config
        self.name = save_data.get("name", self.name)
        self.agent_id = save_data.get("agent_id", self.agent_id)
        self.config = save_data.get("config", self.config)
        self.learning_rate = self.config.get("learning_rate", 3e-4)
        self.discount_factor = self.config.get("discount_factor", 0.99)
        self.gae_lambda = self.config.get("gae_lambda", 0.95)
        self.clip_epsilon = self.config.get("clip_epsilon", 0.2)
        self.ent_coef = self.config.get("ent_coef", 0.01)
        self.vf_coef = self.config.get("vf_coef", 0.5)
        self.max_grad_norm = self.config.get("max_grad_norm", 0.5)
        self.ppo_epochs = self.config.get("ppo_epochs", 4)
        self.epsilon_min = self.config.get("epsilon_min", 0.05)
        self.epsilon_decay = self.config.get("epsilon_decay", 0.98)
        self.hidden_size = self.config.get("hidden_size", 128)
        self.num_layers = self.config.get("num_layers", 2)
        self.max_buffer_size = self.config.get("max_buffer_size", 2048)
        self.use_amp = self.config.get("use_amp", False)
        self.scaler = self._create_grad_scaler(torch)
        self.total_episodes_trained = save_data.get("total_episodes_trained", 0)
        self.total_steps_trained = save_data.get("total_steps_trained", 0)
        self.update_count = save_data.get("update_count", 0)
        self.epsilon = save_data.get("epsilon", self.epsilon)
        self.obs_dim = save_data.get("obs_dim")
        self.action_dim = save_data.get("action_dim")
        self.total_reward_history = save_data.get("total_reward_history", [])

        # Restore networks
        if self.obs_dim and self.action_dim:
            self._init_networks(self.obs_dim, self.action_dim)
            if "policy_state_dict" in save_data:
                self.policy_net.load_state_dict(save_data["policy_state_dict"])
            if "value_state_dict" in save_data:
                self.value_net.load_state_dict(save_data["value_state_dict"])
            if "optimizer_state_dict" in save_data:
                self.optimizer.load_state_dict(save_data["optimizer_state_dict"])
            if self.scaler is not None and "scaler_state_dict" in save_data:
                self.scaler.load_state_dict(save_data["scaler_state_dict"])

        logger.info(f"PPOAgentTorch loaded from {path}")

    def get_stats(self) -> Dict[str, Any]:
        """Return agent statistics."""
        stats = super().get_stats()
        stats.update(
            {
                "update_count": self.update_count,
                "epsilon": self.epsilon,
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "buffer_size": len(self.buffer),
            }
        )
        if self.total_reward_history:
            recent = self.total_reward_history[-10:]
            stats["avg_recent_reward"] = float(np.mean(recent))
        return stats
