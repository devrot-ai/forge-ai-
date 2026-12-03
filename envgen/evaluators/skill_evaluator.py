"""Outcome-based evaluator for measuring agent performance.

The historical class name is retained for compatibility, but its scores are
observable task outcomes rather than validated cognitive-skill measurements.
"""

from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional

from envgen.evaluators.base import Evaluator
from envgen.utils.types import Episode, EvaluationResult, SkillScore


class SkillEvaluator(Evaluator):
    """Evaluate observable task outcomes and expose them as normalized metrics.

    These measures describe behavior in the evaluated episodes; they do not
    directly measure capabilities such as planning, reasoning, or memory.
    """

    def __init__(
        self, name: str = "skill_evaluator", config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name, config)

        self.skill_names = [
            "movement_success_rate",
            "objective_progress",
            "collection_success_rate",
            "collection_completion_fraction",
            "estimated_path_efficiency",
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
        """Return metric names through the legacy skill-names API."""
        return self.skill_names.copy()

    def get_metric_names(self) -> List[str]:
        """Return the names of the observable outcome metrics."""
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

        if skill == "movement_success_rate":
            return self._score_movement_success_rate(episode)
        elif skill == "objective_progress":
            return self._score_objective_progress(episode)
        elif skill == "collection_success_rate":
            return self._score_collection_success_rate(episode)
        elif skill == "collection_completion_fraction":
            return self._score_collection_completion_fraction(episode)
        elif skill == "estimated_path_efficiency":
            return self._score_estimated_path_efficiency(episode)
        else:
            return 0.0

    def _score_movement_success_rate(self, episode: Episode) -> float:
        """Return the fraction of move actions that changed the position."""
        moves = [t for t in episode.transitions if t.action.action_type == "move"]
        if not moves:
            return 0.0
        return sum(self._did_move(t) for t in moves) / len(moves)

    def _score_objective_progress(self, episode: Episode) -> float:
        """Return completion or measurable progress toward the item objective."""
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

    def _score_collection_success_rate(self, episode: Episode) -> float:
        """Return the fraction of collection attempts that succeeded."""
        attempts = [t for t in episode.transitions if t.action.action_type == "collect"]
        if not attempts:
            return 0.0
        return sum(self._did_collect(t) for t in attempts) / len(attempts)

    def _score_collection_completion_fraction(self, episode: Episode) -> float:
        """Return successful collection events divided by the configured item count."""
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

    def _score_estimated_path_efficiency(self, episode: Episode) -> float:
        """Return a rough estimated-path ratio for successfully completed tasks."""
        if not episode.transitions or not self._episode_succeeded(episode):
            return 0.0

        # Get grid size to estimate optimal path
        grid_size = 5
        if episode.environment_config:
            grid_size = episode.environment_config.get("parameters", {}).get(
                "grid_size", 5
            )

        # This is a coarse estimate, not a shortest-path calculation.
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
        if skill == "movement_success_rate":
            return float(
                sum(
                    self._did_move(t)
                    for t in episode.transitions
                    if t.action.action_type == "move"
                )
            )
        if skill == "objective_progress":
            if not episode.transitions:
                return 0.0
            start_remaining = episode.transitions[0].observation.state.get(
                "items_remaining"
            )
            end_remaining = episode.transitions[-1].next_observation.state.get(
                "items_remaining"
            )
            return float(
                max(0.0, start_remaining - end_remaining)
                if isinstance(start_remaining, (int, float))
                and isinstance(end_remaining, (int, float))
                else self._episode_succeeded(episode)
            )
        if skill == "collection_success_rate":
            return float(
                sum(
                    self._did_collect(t)
                    for t in episode.transitions
                    if t.action.action_type == "collect"
                )
            )
        if skill == "collection_completion_fraction":
            return float(sum(self._did_collect(t) for t in episode.transitions))
        if skill == "estimated_path_efficiency":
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
