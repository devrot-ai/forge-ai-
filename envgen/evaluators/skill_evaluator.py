"""Skill-based evaluator for measuring agent performance.

This evaluator measures agent performance across multiple skill dimensions
by analyzing episodes and computing skill-specific scores.
"""

from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional

from envgen.evaluators.base import Evaluator
from envgen.utils.types import Episode, EvaluationResult, SkillScore


class SkillEvaluator(Evaluator):
    """Evaluator that measures performance across skill dimensions.

    Skills measured:
    - navigation: How efficiently the agent moves through the environment
    - planning: How well the agent plans toward goals
    - reasoning: How well the agent makes correct decisions
    - memory: How well the agent remembers and uses information
    - efficiency: How few steps the agent uses to complete tasks

    Each skill is scored in [0, 1] based on episode analysis.
    """

    def __init__(
        self, name: str = "skill_evaluator", config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name, config)

        self.skill_names = [
            "navigation",
            "planning",
            "reasoning",
            "memory",
            "efficiency",
        ]

        # Scoring parameters
        self.success_weight: float = self.config.get("success_weight", 0.4)
        self.progress_weight: float = self.config.get("progress_weight", 0.3)
        self.efficiency_weight: float = self.config.get("efficiency_weight", 0.3)

    def evaluate(self, episodes: List[Episode], agent_id: str) -> EvaluationResult:
        """Evaluate agent performance from episodes.

        Args:
            episodes: Episodes to evaluate.
            agent_id: ID of the agent.

        Returns:
            Evaluation result with skill scores.
        """
        if not episodes:
            return EvaluationResult(
                agent_id=agent_id,
                overall_score=0.0,
            )

        # Compute skill scores
        skill_scores = self._compute_skill_scores(episodes)

        # Compute overall score (weighted average)
        if skill_scores:
            overall_score = statistics.mean([ss.score for ss in skill_scores])
        else:
            overall_score = 0.0

        # Compute episode statistics
        episode_stats = self._compute_episode_stats(episodes)

        # Get environment configs
        env_configs = []
        for ep in episodes:
            if ep.environment_config and ep.environment_config not in env_configs:
                env_configs.append(ep.environment_config)

        return EvaluationResult(
            agent_id=agent_id,
            skill_scores=skill_scores,
            overall_score=overall_score,
            episode_stats=episode_stats,
            environment_configs=env_configs,
        )

    def get_skill_names(self) -> List[str]:
        """Return the list of skill names."""
        return self.skill_names.copy()

    def _compute_skill_scores(self, episodes: List[Episode]) -> List[SkillScore]:
        """Compute scores for each skill dimension."""
        scores = {}

        for skill in self.skill_names:
            skill_episodes = []
            for ep in episodes:
                score = self._score_skill(ep, skill)
                skill_episodes.append(score)

            if skill_episodes:
                avg_score = statistics.mean(skill_episodes)
                # Normalize to [0, 1]
                avg_score = max(0.0, min(1.0, avg_score))

                raw_value = sum(
                    self._get_raw_skill_value(ep, skill) for ep in episodes
                ) / len(episodes)

                scores[skill] = SkillScore(
                    skill_name=skill,
                    score=avg_score,
                    raw_value=raw_value,
                )

        return list(scores.values())

    def _score_skill(self, episode: Episode, skill: str) -> float:
        """Score a single episode for a specific skill."""
        if not episode.transitions:
            return 0.0

        if skill == "navigation":
            return self._score_navigation(episode)
        elif skill == "planning":
            return self._score_planning(episode)
        elif skill == "reasoning":
            return self._score_reasoning(episode)
        elif skill == "memory":
            return self._score_memory(episode)
        elif skill == "efficiency":
            return self._score_efficiency(episode)
        else:
            return 0.0

    def _score_navigation(self, episode: Episode) -> float:
        """Score navigation from observed movement outcomes."""
        moves = [t for t in episode.transitions if t.action.action_type == "move"]
        if not moves:
            return 0.0
        return sum(self._did_move(t) for t in moves) / len(moves)

    def _score_planning(self, episode: Episode) -> float:
        """Score planning from task completion and measurable task progress."""
        if self._episode_succeeded(episode):
            return 1.0
        if not episode.transitions:
            return 0.0

        start_state = episode.transitions[0].observation.state
        end_state = episode.transitions[-1].next_observation.state
        start_remaining = start_state.get("items_remaining")
        end_remaining = end_state.get("items_remaining")
        if not isinstance(start_remaining, (int, float)) or not isinstance(
            end_remaining, (int, float)
        ):
            return 0.0

        parameters = (episode.environment_config or {}).get("parameters", {})
        total_items = parameters.get("num_items", start_remaining)
        if (
            isinstance(total_items, bool)
            or not isinstance(total_items, (int, float))
            or total_items <= 0
        ):
            return 0.0
        return min(1.0, max(0.0, start_remaining - end_remaining) / total_items)

    def _score_reasoning(self, episode: Episode) -> float:
        """Score reasoning from correct collection attempts."""
        attempts = [t for t in episode.transitions if t.action.action_type == "collect"]
        if not attempts:
            return 0.0
        return sum(self._did_collect(t) for t in attempts) / len(attempts)

    def _score_memory(self, episode: Episode) -> float:
        """Score memory from the fraction of task items actually collected."""
        if not episode.transitions:
            return 0.0

        parameters = (episode.environment_config or {}).get("parameters", {})
        max_items = parameters.get("num_items", 3)
        if (
            isinstance(max_items, bool)
            or not isinstance(max_items, (int, float))
            or max_items <= 0
        ):
            return 0.0
        collected = sum(self._did_collect(t) for t in episode.transitions)
        return min(1.0, collected / max_items)

    def _score_efficiency(self, episode: Episode) -> float:
        """Score efficiency for completed tasks relative to an estimated path length."""
        if not episode.transitions or not self._episode_succeeded(episode):
            return 0.0

        # Get grid size to estimate optimal path
        grid_size = 5
        if episode.environment_config:
            grid_size = episode.environment_config.get("parameters", {}).get(
                "grid_size", 5
            )

        # Optimal steps ≈ grid_size * num_items (rough estimate)
        num_items = 3
        if episode.environment_config:
            num_items = episode.environment_config.get("parameters", {}).get(
                "num_items", 3
            )

        optimal_steps = grid_size * num_items
        actual_steps = episode.length

        efficiency = optimal_steps / max(1, actual_steps)
        return min(1.0, efficiency)

    def _get_raw_skill_value(self, episode: Episode, skill: str) -> float:
        """Get raw outcome counts for a skill."""
        if skill == "navigation":
            return float(
                sum(
                    self._did_move(t)
                    for t in episode.transitions
                    if t.action.action_type == "move"
                )
            )
        if skill == "planning":
            return float(self._episode_succeeded(episode))
        if skill == "reasoning":
            return float(
                sum(
                    self._did_collect(t)
                    for t in episode.transitions
                    if t.action.action_type == "collect"
                )
            )
        if skill == "memory":
            return float(sum(self._did_collect(t) for t in episode.transitions))
        if skill == "efficiency":
            return float(episode.length) if self._episode_succeeded(episode) else 0.0
        return 0.0

    @staticmethod
    def _episode_succeeded(episode: Episode) -> bool:
        """Return whether the environment reported an objective terminal success."""
        return any(
            t.info.get("goal_reached") is True
            or (t.done and t.info.get("success") is True)
            for t in episode.transitions
        )

    @staticmethod
    def _did_move(transition: Any) -> bool:
        """Infer movement from observed state, falling back to environment outcome info."""
        for key in ("position", "agent_pos"):
            start = transition.observation.state.get(key)
            end = transition.next_observation.state.get(key)
            if start is not None and end is not None:
                return start != end
        return transition.info.get("moved") is True

    @staticmethod
    def _did_collect(transition: Any) -> bool:
        """Infer a successful collection from outcome info or inventory change."""
        collected = transition.info.get("collected")
        if collected is not None and collected is not False:
            return True

        start = transition.observation.state.get("collected_items")
        end = transition.next_observation.state.get("collected_items")
        if isinstance(start, (list, tuple, set)) and isinstance(
            end, (list, tuple, set)
        ):
            return len(end) > len(start)
        return False

    def _compute_episode_stats(self, episodes: List[Episode]) -> Dict[str, float]:
        """Compute aggregate statistics over episodes."""
        if not episodes:
            return {}

        rewards = [ep.total_reward for ep in episodes]
        lengths = [ep.length for ep in episodes]

        success_flags = [self._episode_succeeded(ep) for ep in episodes]
        successes = sum(success_flags)

        return {
            "mean_reward": statistics.mean(rewards),
            "std_reward": statistics.stdev(rewards) if len(rewards) > 1 else 0.0,
            "max_reward": max(rewards),
            "min_reward": min(rewards),
            "mean_length": statistics.mean(lengths),
            "std_length": statistics.stdev(lengths) if len(lengths) > 1 else 0.0,
            "success_rate": successes / len(episodes),
            "success_std": (
                statistics.stdev([float(success) for success in success_flags])
                if len(episodes) > 1
                else 0.0
            ),
            "total_episodes": len(episodes),
        }
