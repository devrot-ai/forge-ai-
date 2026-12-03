"""Benchmark runner for standardized agent evaluation.

This module provides a standardized way to evaluate agents across all environments
with fixed seeds, producing comparable performance scores. It runs each agent
through a fixed set of episodes in each environment type and difficulty level,
then aggregates the results into a summary table.

No external dependencies required — uses only the core framework.

Example:
    runner = BenchmarkRunner(agent, episodes_per_env=10)
    results = runner.run()
    runner.print_summary()
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from envgen.agents.base import Agent
from envgen.environments.base import Environment, EnvironmentConfig
from envgen.evaluators.skill_evaluator import SkillEvaluator
from envgen.utils.types import DifficultyLevel, Episode

# All available environment types and their factory functions
ENV_TYPES = [
    "puzzle",
    "maze",
    "resource",
    "text",
    "cartpole",
    "multi_agent",
]

DIFFICULTIES = [
    DifficultyLevel.EASY,
    DifficultyLevel.MEDIUM,
    DifficultyLevel.HARD,
]

HELD_OUT_ENV_TYPES = ["maze", "resource", "text", "cartpole", "multi_agent"]


class RandomBaselineAgent(Agent):
    """Seeded uniform-random policy used as a simple benchmark baseline."""

    def __init__(self, seed: int = 0):
        super().__init__(name="random_baseline")
        self._rng = random.Random(seed)

    def set_seed(self, seed: int) -> None:
        """Reset the baseline policy's random number generator."""
        self._rng.seed(seed)

    def select_action(self, observation: Any, available_actions: List[Any]) -> Any:
        if not available_actions:
            raise ValueError(
                "RandomBaselineAgent requires at least one available action"
            )
        return self._rng.choice(available_actions)

    def train(self, episodes: List[Episode]) -> Dict[str, float]:
        return {}

    def save(self, path: str) -> None:
        return None

    def load(self, path: str) -> None:
        return None


def create_env(env_type: str, difficulty: DifficultyLevel, seed: int) -> Environment:
    """Create an environment of the specified type and difficulty.

    Args:
        env_type: Environment type name
        difficulty: Difficulty level
        seed: Random seed for reproducibility

    Returns:
        Configured environment instance
    """
    params = {"seed": seed}

    # Type-specific default parameters
    if env_type == "puzzle":
        params["grid_size"] = 5
        params["num_items"] = 3
        params["num_obstacles"] = 2
        config = EnvironmentConfig(
            name=f"benchmark_{env_type}_{difficulty.value}",
            description=f"Benchmark {env_type} at {difficulty.value}",
            difficulty=difficulty,
            parameters=params,
            max_steps=50,
            seed=seed,
        )
        from envgen.environments.puzzle_env import PuzzleEnvironment

        return PuzzleEnvironment(config)

    elif env_type == "maze":
        params["maze_width"] = 7
        params["maze_height"] = 7
        params["complexity"] = 0.5
        config = EnvironmentConfig(
            name=f"benchmark_{env_type}_{difficulty.value}",
            description=f"Benchmark {env_type} at {difficulty.value}",
            difficulty=difficulty,
            parameters=params,
            max_steps=50,
            seed=seed,
        )
        from envgen.environments.maze_env import MazeEnvironment

        return MazeEnvironment(config)

    elif env_type == "resource":
        params["num_resource_types"] = 3
        params["num_tasks"] = 3
        config = EnvironmentConfig(
            name=f"benchmark_{env_type}_{difficulty.value}",
            description=f"Benchmark {env_type} at {difficulty.value}",
            difficulty=difficulty,
            parameters=params,
            max_steps=30,
            seed=seed,
        )
        from envgen.environments.resource_env import ResourceEnvironment

        return ResourceEnvironment(config)

    elif env_type == "text":
        params["task_type"] = "mixed"
        params["num_choices"] = 4
        config = EnvironmentConfig(
            name=f"benchmark_{env_type}_{difficulty.value}",
            description=f"Benchmark {env_type} at {difficulty.value}",
            difficulty=difficulty,
            parameters=params,
            max_steps=10,
            seed=seed,
        )
        from envgen.environments.text_env import TextTaskEnvironment

        return TextTaskEnvironment(config)

    elif env_type == "cartpole":
        config = EnvironmentConfig(
            name=f"benchmark_{env_type}_{difficulty.value}",
            description=f"Benchmark {env_type} at {difficulty.value}",
            difficulty=difficulty,
            parameters={},
            max_steps=200,
            seed=seed,
        )
        from envgen.environments.cartpole_env import CartPoleEnvironment

        return CartPoleEnvironment(config)

    elif env_type == "multi_agent":
        params["grid_width"] = 8
        params["grid_height"] = 8
        params["num_items"] = 5
        params["target_count"] = 3
        config = EnvironmentConfig(
            name=f"benchmark_{env_type}_{difficulty.value}",
            description=f"Benchmark {env_type} at {difficulty.value}",
            difficulty=difficulty,
            parameters=params,
            max_steps=50,
            seed=seed,
        )
        from envgen.environments.multi_agent_env import MultiAgentEnvironment

        return MultiAgentEnvironment(config)

    else:
        raise ValueError(f"Unknown environment type: {env_type}")


class BenchmarkResult:
    """Stores the results of a single benchmark run."""

    def __init__(
        self,
        env_type: str,
        difficulty: str,
        episodes: List[Episode],
        skill_scores: Dict[str, float],
        overall_score: float,
        seeds: Optional[List[int]] = None,
        seed_results: Optional[List[Dict[str, float]]] = None,
        baseline_metrics: Optional[Dict[str, float]] = None,
        baseline_seed_results: Optional[List[Dict[str, float]]] = None,
    ):
        self.env_type = env_type
        self.difficulty = difficulty
        self.episodes = episodes
        self.skill_scores = skill_scores
        self.overall_score = overall_score
        self.mean_reward = (
            sum(ep.total_reward for ep in episodes) / len(episodes) if episodes else 0.0
        )
        self.mean_steps = (
            sum(ep.length for ep in episodes) / len(episodes) if episodes else 0.0
        )
        rewards = [ep.total_reward for ep in episodes]
        self.std_reward = statistics.stdev(rewards) if len(rewards) > 1 else 0.0
        successes = [
            any(
                t.info.get("goal_reached") is True
                or (t.done and t.info.get("success") is True)
                for t in ep.transitions
            )
            for ep in episodes
        ]
        self.success_rate = sum(successes) / len(successes) if successes else 0.0
        self.seeds = list(seeds or [])
        self.seed_results = list(seed_results or [])
        self.seed_score_std = (
            statistics.stdev([item["overall_score"] for item in self.seed_results])
            if len(self.seed_results) > 1
            else 0.0
        )
        self.seed_success_std = (
            statistics.stdev([item["success_rate"] for item in self.seed_results])
            if len(self.seed_results) > 1
            else 0.0
        )
        self.baseline_metrics = (
            dict(baseline_metrics) if baseline_metrics is not None else None
        )
        self.baseline_seed_results = list(baseline_seed_results or [])

    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable benchmark metrics for this environment."""
        baseline = self.baseline_metrics
        return {
            "env_type": self.env_type,
            "difficulty": self.difficulty,
            "seeds": self.seeds,
            "seed_results": self.seed_results,
            "overall_score": self.overall_score,
            "seed_score_std": self.seed_score_std,
            "success_rate": self.success_rate,
            "seed_success_std": self.seed_success_std,
            "mean_reward": self.mean_reward,
            "reward_std": self.std_reward,
            "mean_steps": self.mean_steps,
            "baseline": baseline,
            "baseline_seed_results": self.baseline_seed_results,
            "overall_score_delta": (
                self.overall_score - baseline["overall_score"] if baseline else None
            ),
            "success_rate_delta": (
                self.success_rate - baseline["success_rate"] if baseline else None
            ),
        }


class BenchmarkRunner:
    """Runs standardized benchmarks across environments.

    Evaluates an agent across all specified environment types and difficulty
    levels with fixed seeds for reproducibility.

    Configuration:
    - episodes_per_env: Number of episodes per environment (default: 10)
    - env_types: List of environment types to test (default: all)
    - difficulties: List of difficulty levels to test (default: EASY, MEDIUM, HARD)
    - seed: Base random seed (default: 42)
    - num_seeds: Number of deterministic environment seeds per environment/difficulty pair
    - baseline_agent: Optional agent evaluated on the same environment seeds
    - held_out: Use the non-puzzle cross-environment suite when env_types is not supplied

    Example:
        runner = BenchmarkRunner(agent, episodes_per_env=10)
        results = runner.run()
        runner.print_summary()
    """

    def __init__(
        self,
        agent: Agent,
        episodes_per_env: int = 10,
        env_types: Optional[List[str]] = None,
        difficulties: Optional[List[DifficultyLevel]] = None,
        seed: int = 42,
        num_seeds: int = 1,
        baseline_agent: Optional[Agent] = None,
        held_out: bool = False,
    ):
        """Initialize the benchmark runner.

        Args:
            agent: Agent to evaluate
            episodes_per_env: Episodes per environment type
            env_types: Environment types to test (default: all)
            difficulties: Difficulty levels to test (default: EASY, MEDIUM, HARD)
            seed: Base random seed
            num_seeds: Number of seeds to repeat per environment/difficulty pair
            baseline_agent: Optional baseline to compare using identical environment seeds
            held_out: Use the held-out cross-environment suite if env_types is omitted
        """
        if episodes_per_env <= 0:
            raise ValueError("episodes_per_env must be positive")
        if num_seeds <= 0:
            raise ValueError("num_seeds must be positive")
        if baseline_agent is agent:
            raise ValueError("baseline_agent must be a different agent instance")

        self.agent = agent
        self.episodes_per_env = episodes_per_env
        self.held_out = held_out and env_types is None
        self.env_types = (
            list(env_types)
            if env_types is not None
            else list(HELD_OUT_ENV_TYPES if held_out else ENV_TYPES)
        )
        self.difficulties = difficulties or DIFFICULTIES
        self.seed = seed
        self.num_seeds = num_seeds
        self.baseline_agent = baseline_agent
        self.evaluator = SkillEvaluator()
        self.results: List[BenchmarkResult] = []
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None

    def run(self) -> List[BenchmarkResult]:
        """Run the benchmark across all environments.

        Returns:
            List of BenchmarkResult objects, one per environment-difficulty pair.
        """
        self.start_time = time.time()
        self.results = []

        for env_type in self.env_types:
            for difficulty in self.difficulties:
                result = self._run_single(env_type, difficulty)
                self.results.append(result)

        self.end_time = time.time()
        return self.results

    def _run_single(
        self, env_type: str, difficulty: DifficultyLevel
    ) -> BenchmarkResult:
        """Run benchmark for a single environment type and difficulty.

        Args:
            env_type: Environment type name
            difficulty: Difficulty level

        Returns:
            BenchmarkResult for this configuration
        """
        seed_key = f"{env_type}:{difficulty.value}".encode("utf-8")
        first_seed = self.seed + zlib.crc32(seed_key)
        episodes: List[Episode] = []
        baseline_episodes: List[Episode] = []
        seed_results: List[Dict[str, float]] = []
        baseline_seed_results: List[Dict[str, float]] = []
        seeds = [first_seed + offset for offset in range(self.num_seeds)]

        for seed in seeds:
            seed_episodes = self._run_agent_episodes(
                self.agent, env_type, difficulty, seed
            )
            episodes.extend(seed_episodes)
            seed_evaluation = self.evaluator.evaluate(
                seed_episodes, self.agent.agent_id
            )
            seed_results.append(
                {
                    "seed": seed,
                    "overall_score": seed_evaluation.overall_score,
                    "success_rate": seed_evaluation.episode_stats.get(
                        "success_rate", 0.0
                    ),
                }
            )

            if self.baseline_agent is not None:
                baseline_seed_episodes = self._run_agent_episodes(
                    self.baseline_agent, env_type, difficulty, seed
                )
                baseline_episodes.extend(baseline_seed_episodes)
                baseline_evaluation = self.evaluator.evaluate(
                    baseline_seed_episodes, self.baseline_agent.agent_id
                )
                baseline_seed_results.append(
                    {
                        "seed": seed,
                        "overall_score": baseline_evaluation.overall_score,
                        "success_rate": baseline_evaluation.episode_stats.get(
                            "success_rate", 0.0
                        ),
                    }
                )

        # Evaluate
        eval_result = self.evaluator.evaluate(episodes, self.agent.agent_id)
        skill_scores = {ss.skill_name: ss.score for ss in eval_result.skill_scores}
        overall = eval_result.overall_score
        baseline_metrics = None
        if baseline_episodes and self.baseline_agent is not None:
            baseline_eval_result = self.evaluator.evaluate(
                baseline_episodes, self.baseline_agent.agent_id
            )
            baseline_metrics = {
                "overall_score": baseline_eval_result.overall_score,
                "success_rate": baseline_eval_result.episode_stats.get(
                    "success_rate", 0.0
                ),
                "mean_reward": baseline_eval_result.episode_stats.get(
                    "mean_reward", 0.0
                ),
            }

        return BenchmarkResult(
            env_type=env_type,
            difficulty=difficulty.value,
            episodes=episodes,
            skill_scores=skill_scores,
            overall_score=overall,
            seeds=seeds,
            seed_results=seed_results,
            baseline_metrics=baseline_metrics,
            baseline_seed_results=baseline_seed_results,
        )

    def _run_agent_episodes(
        self, agent: Agent, env_type: str, difficulty: DifficultyLevel, seed: int
    ) -> List[Episode]:
        """Run one seed's episodes while isolating supported random generators."""
        random_state = random.getstate()
        numpy_module = sys.modules.get("numpy")
        numpy_state = numpy_module.random.get_state() if numpy_module else None
        torch_module = sys.modules.get("torch")
        torch_state = torch_module.get_rng_state() if torch_module else None
        torch_cuda_states = (
            torch_module.cuda.get_rng_state_all()
            if torch_module is not None and torch_module.cuda.is_available()
            else None
        )
        try:
            random.seed(seed)
            if numpy_module is not None:
                numpy_module.random.seed(seed % (2**32))
            if torch_module is not None:
                torch_module.manual_seed(seed)

            set_seed = getattr(agent, "set_seed", None)
            if callable(set_seed):
                set_seed(seed)

            env = create_env(env_type, difficulty, seed)
            return [agent.run_episode(env) for _ in range(self.episodes_per_env)]
        finally:
            random.setstate(random_state)
            if numpy_module is not None:
                numpy_module.random.set_state(numpy_state)
            if torch_module is not None:
                torch_module.set_rng_state(torch_state)
                if torch_cuda_states is not None:
                    torch_module.cuda.set_rng_state_all(torch_cuda_states)

    def print_summary(self) -> str:
        """Print a formatted summary table of benchmark results.

        Returns:
            The summary as a string.
        """
        lines = []
        lines.append("=" * 80)
        lines.append("  EnvGen-LLM Benchmark Results")
        lines.append(f"  Agent: {self.agent.name}")
        lines.append(
            f"  Episodes per seed: {self.episodes_per_env}; seeds per env: {self.num_seeds}"
        )
        if self.baseline_agent is not None:
            lines.append(f"  Baseline: {self.baseline_agent.name}")
        lines.append("=" * 80)

        if not self.results:
            lines.append("  No results to display.")
            return "\n".join(lines)

        elapsed = (self.end_time or time.time()) - (self.start_time or time.time())
        lines.append(f"  Total time: {elapsed:.1f}s")
        lines.append("")

        # Table header
        header = (
            f"  {'Environment':<15} {'Difficulty':<10} {'Overall':>8} {'Seed SD':>8} {'Success':>8} "
            f"{'Mean Reward':>12} {'Reward SD':>10} {'Baseline':>9} {'Delta':>8}"
        )
        lines.append(header)
        lines.append("  " + "-" * 105)

        for r in self.results:
            row = (
                f"  {r.env_type:<15} {r.difficulty:<10} "
                f"{r.overall_score:>8.3f} {r.seed_score_std:>8.3f} {r.success_rate:>8.1%} {r.mean_reward:>12.2f} "
                f"{r.std_reward:>10.2f} {r.baseline_metrics['overall_score']:>9.3f} "
                f"{r.overall_score - r.baseline_metrics['overall_score']:>8.3f}"
                if r.baseline_metrics is not None
                else (
                    f"  {r.env_type:<15} {r.difficulty:<10} "
                    f"{r.overall_score:>8.3f} {r.seed_score_std:>8.3f} {r.success_rate:>8.1%} "
                    f"{r.mean_reward:>12.2f} {r.std_reward:>10.2f} {'-':>9} {'-':>8}"
                )
            )
            lines.append(row)

        lines.append("")

        # Aggregate scores by environment type
        lines.append("  Aggregate by Environment Type:")
        lines.append("  " + "-" * 40)
        env_totals: Dict[str, List[float]] = {}
        for r in self.results:
            env_totals.setdefault(r.env_type, []).append(r.overall_score)

        for env_type, scores in env_totals.items():
            avg = sum(scores) / len(scores)
            lines.append(f"  {env_type:<15} avg: {avg:.3f}")

        # Overall aggregate
        all_scores = [r.overall_score for r in self.results]
        overall_avg = sum(all_scores) / len(all_scores) if all_scores else 0.0
        lines.append("")
        lines.append(f"  Overall Average Score: {overall_avg:.3f}")
        lines.append("=" * 80)

        summary = "\n".join(lines)
        print(summary)
        return summary

    def get_overall_score(self) -> float:
        """Get the overall average score across all benchmarks.

        Returns:
            Average overall score across all environment-difficulty pairs.
        """
        if not self.results:
            return 0.0
        return sum(r.overall_score for r in self.results) / len(self.results)

    def get_results_by_env(self, env_type: str) -> List[BenchmarkResult]:
        """Get results filtered by environment type.

        Args:
            env_type: Environment type to filter by.

        Returns:
            List of matching BenchmarkResult objects.
        """
        return [r for r in self.results if r.env_type == env_type]

    def to_dict(self) -> Dict[str, Any]:
        """Return the complete benchmark report in a JSON-serializable form."""
        return {
            "schema_version": 1,
            "agent": {"name": self.agent.name, "agent_id": self.agent.agent_id},
            "baseline_agent": (
                {
                    "name": self.baseline_agent.name,
                    "agent_id": self.baseline_agent.agent_id,
                }
                if self.baseline_agent is not None
                else None
            ),
            "settings": {
                "base_seed": self.seed,
                "num_seeds": self.num_seeds,
                "episodes_per_seed": self.episodes_per_env,
                "held_out_suite": self.held_out,
                "env_types": self.env_types,
                "difficulties": [difficulty.value for difficulty in self.difficulties],
            },
            "overall_score": self.get_overall_score(),
            "results": [result.to_dict() for result in self.results],
        }

    def save_results(self, path: str) -> Path:
        """Write benchmark settings and results as formatted JSON."""
        output_path = Path(path)
        output_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return output_path
