"""Multi-agent training pipeline for joint or independent agent rollouts.

Joint-action environments train agents together with player-specific outcomes;
standard environments run a separate episode for each agent. Each agent
maintains its own experience buffer, policy updates, and evaluation.

Example:
    pipeline = MultiAgentPipeline(
        num_agents=2,
        mode="competitive",
        config=pipeline_config,
        ...
    )
    results = pipeline.train()
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from envgen.agents.base import Agent
from envgen.environments.base import Environment, EnvironmentConfig
from envgen.evaluators.base import Evaluator
from envgen.utils.seeding import seed_everything
from envgen.utils.types import (
    Action,
    DifficultyLevel,
    Episode,
    EvaluationResult,
    Observation,
    Transition,
)

logger = logging.getLogger(__name__)


class MultiAgentPipeline:
    """Training pipeline for multiple agents.

    Joint-action environments run agents together and return player-specific
    transitions. Standard single-agent environments run a separate episode for
    each agent, ensuring each recorded action was actually executed.

    Args:
        num_agents: Number of agents to train simultaneously.
        mode: Training mode — "competitive" or "cooperative".
        config: Pipeline configuration dictionary with an optional seed.
        agents: List of agent instances (one per agent slot).
        env_factory: Callable that creates an environment. Joint-action
            environments can implement `step_agents` and
            `get_agent_observation` for simultaneous interactions.
        evaluator: Evaluator for measuring agent performance.
        curriculum_manager: Curriculum manager for difficulty progression.
        reward_engine: Reward engine for computing rewards.
        experiment_logger: Optional experiment logger.
    """

    def __init__(
        self,
        num_agents: int,
        mode: str,
        config: Dict[str, Any],
        agents: List[Agent],
        env_factory: Any,
        evaluator: Evaluator,
        curriculum_manager: Any,
        reward_engine: Any,
        experiment_logger: Any = None,
    ):
        """Initialize the multi-agent training pipeline.

        Args:
            num_agents: Number of agents to train.
            mode: "competitive" or "cooperative".
            config: Pipeline configuration.
            agents: List of agent instances.
            env_factory: Environment factory callable.
            evaluator: Performance evaluator.
            curriculum_manager: Curriculum manager.
            reward_engine: Reward computation engine.
            experiment_logger: Optional logger.
        """
        if len(agents) != num_agents:
            raise ValueError(f"Expected {num_agents} agents, got {len(agents)}")

        self.num_agents = num_agents
        self.mode = mode
        self.config = config
        self.agents = agents
        self.env_factory = env_factory
        self.evaluator = evaluator
        self.curriculum = curriculum_manager
        self.reward_engine = reward_engine
        self.experiment_logger = experiment_logger
        self._seed_initialized = False

        # Per-agent episode storage
        self.agent_episodes: List[List[Episode]] = [[] for _ in range(num_agents)]

        # Training history
        self.history: List[Dict[str, Any]] = []

        # Current difficulty
        self.current_difficulty = config.get("initial_difficulty", "easy")

    def _create_environment(self) -> Environment:
        """Create a new environment instance."""
        seed = self.config.get("seed")
        if seed is not None:
            seed = int(seed)
            if not self._seed_initialized:
                seed_everything(seed)
                for index, agent in enumerate(self.agents):
                    set_seed = getattr(agent, "set_seed", None)
                    if callable(set_seed):
                        set_seed(seed + index)
                self._seed_initialized = True

        env = self.env_factory()
        if hasattr(env, "cooperation_mode"):
            env.cooperation_mode = self.mode == "cooperative"
        if seed is not None:
            env.seed(seed + len(self.history) * 10_000)
        return env

    @staticmethod
    def _merge_action_metadata(
        info: Dict[str, Any], action_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Include agent-side rollout data in a transition's info dictionary."""
        transition_info = dict(info)
        if action_metadata:
            existing_agent_metadata = transition_info.get("_agent")
            if not isinstance(existing_agent_metadata, dict):
                existing_agent_metadata = {}
            transition_info["_agent"] = {
                **existing_agent_metadata,
                **action_metadata,
            }
        return transition_info

    @staticmethod
    def _collect_action_metadata(
        agent: Agent, observation: Observation, action: Action
    ) -> Dict[str, Any]:
        """Collect optional action metadata from agents that provide it."""
        get_action_metadata = getattr(agent, "_get_action_metadata", None)
        if not callable(get_action_metadata):
            return {}
        metadata = get_action_metadata(observation, action)
        return metadata if isinstance(metadata, dict) else {}

    def _collect_episode(
        self, env: Environment, max_steps: int = 100
    ) -> List[List[Transition]]:
        """Collect one episode of interactions from all agents.

        Args:
            env: Environment to interact with.
            max_steps: Maximum steps per episode.

        Returns:
            List of transition lists, one per agent.
        """
        step_agents = getattr(env, "step_agents", None)
        get_agent_observation = getattr(env, "get_agent_observation", None)
        if callable(step_agents) != callable(get_agent_observation):
            raise TypeError(
                "Joint-action environments must implement both step_agents(actions) "
                "and get_agent_observation(agent_index)"
            )
        if not callable(step_agents):
            return self._collect_independent_episodes(env, max_steps)

        env.reset()
        agent_transitions: List[List[Transition]] = [[] for _ in range(self.num_agents)]
        observations = [
            get_agent_observation(index) for index in range(self.num_agents)
        ]
        available_actions = env.get_available_actions()

        done = False
        step = 0
        while not done and step < max_steps:
            step += 1

            # Each agent selects an action
            actions: List[Action] = []
            action_metadata: List[Dict[str, Any]] = []
            for i, agent in enumerate(self.agents):
                action = agent.select_action(observations[i], available_actions)
                actions.append(action)
                action_metadata.append(
                    self._collect_action_metadata(agent, observations[i], action)
                )

            next_observations, rewards, done, infos = step_agents(actions)
            if not all(
                len(values) == self.num_agents
                for values in (next_observations, rewards, infos)
            ):
                raise ValueError(
                    "step_agents must return one observation, reward, and info "
                    "dictionary per agent"
                )
            available_actions = env.get_available_actions()

            for i, agent in enumerate(self.agents):
                transition = Transition(
                    observation=observations[i],
                    action=actions[i],
                    reward=rewards[i],
                    next_observation=next_observations[i],
                    done=done,
                    info=self._merge_action_metadata(infos[i], action_metadata[i]),
                )
                agent_transitions[i].append(transition)

            observations = next_observations

        return agent_transitions

    def _collect_independent_episodes(
        self, env: Environment, max_steps: int
    ) -> List[List[Transition]]:
        """Collect valid, independent episodes from a single-agent environment."""
        agent_transitions: List[List[Transition]] = [[] for _ in range(self.num_agents)]

        for agent_index, agent in enumerate(self.agents):
            observation = env.reset()
            done = False
            step = 0
            while not done and step < max_steps:
                step += 1
                action = agent.select_action(observation, env.get_available_actions())
                action_metadata = self._collect_action_metadata(
                    agent, observation, action
                )
                next_observation, reward, done, info = env.step(action)
                agent_transitions[agent_index].append(
                    Transition(
                        observation=observation,
                        action=action,
                        reward=reward,
                        next_observation=next_observation,
                        done=done,
                        info=self._merge_action_metadata(info, action_metadata),
                    )
                )
                observation = next_observation

        return agent_transitions

    def train_cycle(self, episodes_per_cycle: int = 20) -> Dict[str, Any]:
        """Run one training cycle: collect episodes, train agents, evaluate.

        Args:
            episodes_per_cycle: Number of episodes to collect per cycle.

        Returns:
            Dict with training results for this cycle.
        """
        env = self._create_environment()
        cycle_start = time.time()

        # Collect episodes
        for ep_idx in range(episodes_per_cycle):
            agent_transitions = self._collect_episode(env)

            # Create episodes per agent
            for i, agent in enumerate(self.agents):
                transitions = agent_transitions[i]
                if not transitions:
                    continue

                total_reward = sum(t.reward for t in transitions)
                episode = Episode(transitions=transitions, total_reward=total_reward)
                self.agent_episodes[i].append(episode)

        # Train agents on collected experience
        for i, agent in enumerate(self.agents):
            if self.agent_episodes[i]:
                agent.train(self.agent_episodes[i])

        cycle_time = time.time() - cycle_start

        # Evaluate all agents
        eval_results = self._evaluate_all(env)

        # Log results
        result = {
            "cycle": len(self.history) + 1,
            "mode": self.mode,
            "difficulty": self.current_difficulty,
            "episodes_collected": episodes_per_cycle,
            "cycle_time": cycle_time,
            "agent_results": eval_results,
        }
        self.history.append(result)

        # Log to experiment logger if available
        if self.experiment_logger:
            rewards = [r.get("mean_reward", 0.0) for r in eval_results]
            self.experiment_logger.log_cycle(
                cycle=len(self.history),
                rewards=rewards,
                difficulty=self.current_difficulty,
                episode_count=episodes_per_cycle,
                training_time=cycle_time,
                extra_metrics={"mode": self.mode, "num_agents": self.num_agents},
            )

        return result

    def _evaluate_all(self, env: Environment) -> List[Dict[str, Any]]:
        """Evaluate all agents.

        Args:
            env: Environment to evaluate in.

        Returns:
            List of evaluation result dicts, one per agent.
        """
        eval_results = []

        for i, agent in enumerate(self.agents):
            if not self.agent_episodes[i]:
                eval_results.append(
                    {
                        "agent_index": i,
                        "agent_name": agent.name,
                        "mean_reward": 0.0,
                        "overall_score": 0.0,
                        "skill_scores": {},
                    }
                )
                continue

            episodes = self.agent_episodes[i][-10:]  # Last 10 episodes
            eval_result = self.evaluator.evaluate(episodes, agent.name)

            result = {
                "agent_index": i,
                "agent_name": agent.name,
                "mean_reward": eval_result.episode_stats.get("mean_reward", 0.0),
                "overall_score": eval_result.overall_score,
                "skill_scores": {
                    s.skill_name: s.score for s in eval_result.skill_scores
                },
            }
            eval_results.append(result)

            # Clear old episodes for next cycle
            self.agent_episodes[i] = episodes

        return eval_results

    def train(
        self,
        max_cycles: int = 10,
        episodes_per_cycle: int = 20,
    ) -> List[Dict[str, Any]]:
        """Run full multi-agent training.

        Args:
            max_cycles: Maximum number of training cycles.
            episodes_per_cycle: Episodes per cycle.

        Returns:
            List of cycle results.
        """
        print(f"\n{'=' * 60}")
        print(f"  Multi-Agent Training ({self.mode} mode)")
        print(f"  Agents: {self.num_agents}")
        print(f"  Cycles: {max_cycles}")
        print(f"{'=' * 60}")

        for cycle in range(max_cycles):
            result = self.train_cycle(episodes_per_cycle)

            # Print cycle summary
            print(
                f"\n  Cycle {result['cycle']}/{max_cycles} "
                f"(difficulty: {result['difficulty']})"
            )
            for agent_result in result["agent_results"]:
                print(
                    f"    Agent {agent_result['agent_index']} ({agent_result['agent_name']}): "
                    f"score={agent_result['overall_score']:.3f}, "
                    f"reward={agent_result['mean_reward']:.2f}"
                )

        return self.history

    def get_agent_stats(self) -> List[Dict[str, Any]]:
        """Get statistics for all agents.

        Returns:
            List of stats dicts, one per agent.
        """
        stats = []
        for i, agent in enumerate(self.agents):
            agent_stats = agent.get_stats() if hasattr(agent, "get_stats") else {}
            agent_stats["agent_index"] = i
            agent_stats["agent_name"] = agent.name
            agent_stats["episodes_trained"] = len(self.agent_episodes[i])
            stats.append(agent_stats)
        return stats

    def save_checkpoints(self, checkpoint_dir: str) -> List[str]:
        """Save checkpoints for all agents.

        Args:
            checkpoint_dir: Directory to save checkpoints.

        Returns:
            List of checkpoint file paths.
        """
        import os

        os.makedirs(checkpoint_dir, exist_ok=True)

        paths = []
        for i, agent in enumerate(self.agents):
            if hasattr(agent, "save"):
                path = os.path.join(checkpoint_dir, f"agent_{i}.json")
                agent.save(path)
                paths.append(path)
        return paths
