"""LLM integration for environment generation."""

from __future__ import annotations

import json
import logging
import math
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from envgen.environments.base import EnvironmentConfig
from envgen.utils.types import DifficultyLevel, EvaluationResult

logger = logging.getLogger(__name__)


class LLMClient(ABC):
    """Abstract interface for LLM backends.

    Subclasses implement the actual API calls to different LLM providers
    (OpenAI, Anthropic, local models, etc.).
    """

    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate a response from the LLM.

        Args:
            prompt: The user prompt.
            system_prompt: Optional system prompt.

        Returns:
            The LLM's response text.
        """
        raise NotImplementedError

    @abstractmethod
    def generate_json(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate a JSON response from the LLM.

        Args:
            prompt: The user prompt.
            system_prompt: Optional system prompt.

        Returns:
            Parsed JSON response.
        """
        raise NotImplementedError


class MockLLMClient(LLMClient):
    """Mock LLM client for testing and demonstration.

    This client generates plausible environment configurations without
    actually calling an LLM API. It uses rule-based generation based on
    the task description and evaluation feedback.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._call_count = 0

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        self._call_count += 1
        logger.info(f"MockLLM call #{self._call_count}: {prompt[:100]}...")
        return json.dumps(self._generate_response(prompt))

    def generate_json(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        self._call_count += 1
        logger.info(f"MockLLM JSON call #{self._call_count}: {prompt[:100]}...")
        return self._generate_response(prompt)

    def _generate_response(self, prompt: str) -> Dict[str, Any]:
        """Generate a mock response based on prompt analysis."""
        prompt_lower = prompt.lower()

        # Detect if this is an adaptation request (contains evaluation feedback)
        is_adaptation = any(
            kw in prompt_lower
            for kw in ["weak", "improve", "feedback", "performance", "score"]
        )

        if is_adaptation:
            return self._generate_adaptation(prompt)
        return self._generate_initial(prompt)

    def _generate_initial(self, prompt: str) -> Dict[str, Any]:
        """Generate initial environment configurations."""
        prompt_lower = prompt.lower()

        # Extract difficulty from prompt
        if "expert" in prompt_lower:
            difficulty = DifficultyLevel.EXPERT
        elif "hard" in prompt_lower:
            difficulty = DifficultyLevel.HARD
        elif "medium" in prompt_lower:
            difficulty = DifficultyLevel.MEDIUM
        else:
            difficulty = DifficultyLevel.EASY

        # Generate environments based on detected skills/tasks
        skills = self._extract_skills(prompt)

        environments = []
        for i, skill in enumerate(skills):
            env_config = {
                "name": f"{skill}_training_{i}",
                "description": f"Environment for training {skill} skill",
                "difficulty": difficulty.value,
                "parameters": {
                    "skill_focus": skill,
                    "complexity": min(1.0, (i + 1) * 0.2),
                    "noise_level": 0.1 * (i + 1),
                },
                "target_skills": [skill],
                "max_steps": 50 + i * 25,
                "reward_scale": 1.0,
            }
            environments.append(env_config)

        return {
            "environments": environments,
            "reasoning": f"Generated {len(environments)} environments targeting skills: {skills}",
        }

    def _generate_adaptation(self, prompt: str) -> Dict[str, Any]:
        """Generate adapted environments based on feedback."""
        weak_metrics = self._extract_weak_metrics(prompt)

        environments = []
        for metric in weak_metrics:
            env_config = {
                "name": f"{metric}_improvement",
                "description": f"Adapted environment to practice the {metric} outcome",
                "difficulty": "medium",
                "parameters": {
                    "skill_focus": metric,
                    "complexity": 0.3,
                    "scaffolding": True,
                    "hint_frequency": 0.3,
                },
                "target_skills": [metric],
                "max_steps": 75,
                "reward_scale": 1.5,
            }
            environments.append(env_config)

        return {
            "environments": environments,
            "reasoning": f"Adapted environments to focus on weak outcome metrics: {weak_metrics}",
        }

    def _extract_skills(self, prompt: str) -> List[str]:
        """Extract skill names from prompt."""
        # Simple keyword-based extraction
        skill_keywords = {
            "navigation": "navigation",
            "planning": "planning",
            "reasoning": "reasoning",
            "memory": "memory",
            "tool": "tool_use",
            "search": "search",
            "solve": "problem_solving",
            "pattern": "pattern_recognition",
            "logic": "logical_reasoning",
            "math": "mathematical_reasoning",
        }
        prompt_lower = prompt.lower()
        skills = [skill for kw, skill in skill_keywords.items() if kw in prompt_lower]
        return skills if skills else ["general_task"]

    def _extract_weak_metrics(self, prompt: str) -> List[str]:
        """Extract metric names listed in the feedback section."""
        metrics = []
        in_weak_section = False
        for line in prompt.splitlines():
            line_lower = line.strip().lower()
            if line_lower.startswith("weak outcome metrics"):
                in_weak_section = True
                continue
            if in_weak_section and line_lower.startswith(
                ("strong outcome metrics", "current environments")
            ):
                in_weak_section = False
            if in_weak_section and line.strip().startswith("-"):
                metric = line.strip().lstrip("- ").split(":", 1)[0].strip()
                if metric:
                    metrics.append(metric)
        return metrics if metrics else ["general_task"]

    @property
    def call_count(self) -> int:
        return self._call_count


class EnvironmentGenerator:
    """Generates training environments using an LLM.

    The generator prompts the LLM to create environment configurations
    based on task descriptions and agent performance feedback. It follows
    the EnvGen paradigm: generate → train → evaluate → adapt.

    Workflow:
    1. Initial generation: LLM creates diverse environments for all skills
    2. Training: Agent trains in generated environments
    3. Evaluation: Agent performance is measured per skill
    4. Adaptation: LLM adapts environments to focus on weak skills
    """

    def __init__(
        self,
        llm_client: LLMClient,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.llm_client = llm_client
        self.config = config or {}
        self.generated_configs: List[EnvironmentConfig] = []
        self.generation_history: List[Dict[str, Any]] = []

    def generate_initial(
        self,
        task_description: str,
        skills: List[str],
        difficulty: DifficultyLevel = DifficultyLevel.EASY,
        num_environments: int = 5,
    ) -> List[EnvironmentConfig]:
        """Generate initial set of training environments.

        Args:
            task_description: Description of the overall task.
            skills: List of skills to train.
            difficulty: Base difficulty level.
            num_environments: Number of environments to generate.

        Returns:
            List of environment configurations.
        """
        prompt = self._build_initial_prompt(
            task_description, skills, difficulty, num_environments
        )
        response = self.llm_client.generate_json(prompt)

        configs = self._parse_response(response)
        used_fallback = not configs
        if used_fallback:
            logger.warning(
                "LLM returned no valid environments; using deterministic fallback configs"
            )
            configs = self._build_fallback_configs(skills, difficulty, num_environments)
        self.generated_configs = configs

        self.generation_history.append(
            {
                "type": "initial",
                "task": task_description,
                "skills": skills,
                "num_generated": len(configs),
                "used_fallback": used_fallback,
                "response": response,
            }
        )

        logger.info(f"Generated {len(configs)} initial environments")
        return configs

    def adapt_environments(
        self,
        evaluation_result: EvaluationResult,
        current_configs: List[EnvironmentConfig],
        task_description: str,
    ) -> List[EnvironmentConfig]:
        """Adapt environments based on evaluation feedback.

        Args:
            evaluation_result: Latest evaluation results.
            current_configs: Current environment configurations.
            task_description: Description of the overall task.

        Returns:
            Updated environment configurations.
        """
        prompt = self._build_adaptation_prompt(
            evaluation_result, current_configs, task_description
        )
        response = self.llm_client.generate_json(prompt)

        new_configs = self._parse_response(response)

        # Merge with existing configs, keeping successful ones
        used_fallback = not new_configs
        if used_fallback:
            logger.warning(
                "LLM returned no valid adapted environments; keeping current configs"
            )
            merged = list(current_configs)
        else:
            merged = self._merge_configs(
                current_configs, new_configs, evaluation_result
            )
        self.generated_configs = merged

        self.generation_history.append(
            {
                "type": "adaptation",
                "evaluation_summary": {
                    "overall_score": evaluation_result.overall_score,
                    "weak_metrics": [
                        f"{ss.skill_name}:{ss.score:.2f}"
                        for ss in evaluation_result.get_weak_skills()
                    ],
                },
                "num_generated": len(new_configs),
                "num_merged": len(merged),
                "used_fallback": used_fallback,
                "response": response,
            }
        )

        logger.info(f"Adapted environments: {len(current_configs)} -> {len(merged)}")
        return merged

    def _build_initial_prompt(
        self,
        task_description: str,
        skills: List[str],
        difficulty: DifficultyLevel,
        num_environments: int,
    ) -> str:
        """Build the initial generation prompt."""
        return (
            f"Generate {num_environments} training environments for the following task:\n\n"
            f"Task: {task_description}\n\n"
            f"Skills to train: {', '.join(skills)}\n"
            f"Difficulty level: {difficulty.value}\n\n"
            f"Create diverse environments that allow an agent to learn these skills in parallel.\n"
            f"Each environment should focus on specific skills while contributing to overall competence.\n"
            f"Return a JSON object with an 'environments' array."
        )

    def _build_adaptation_prompt(
        self,
        result: EvaluationResult,
        configs: List[EnvironmentConfig],
        task_description: str,
    ) -> str:
        """Build the adaptation prompt with performance feedback."""
        weak = result.get_weak_skills()
        strong = result.get_strong_skills()

        weak_str = "\n".join(
            f"  - {ss.skill_name}: {ss.score:.2f} (raw: {ss.raw_value:.2f})"
            for ss in weak
        )
        strong_str = "\n".join(
            f"  - {ss.skill_name}: {ss.score:.2f} (raw: {ss.raw_value:.2f})"
            for ss in strong
        )

        current_envs = "\n".join(
            f"  - {c.name} (difficulty: {c.difficulty.value}, skills: {c.target_skills})"
            for c in configs
        )

        return (
            f"Adapt training environments based on agent performance feedback.\n\n"
            f"Task: {task_description}\n\n"
            f"Overall score: {result.overall_score:.2f}\n\n"
            f"Weak outcome metrics (consider focusing on these):\n{weak_str}\n\n"
            f"Strong outcome metrics:\n{strong_str}\n\n"
            f"Current environments:\n{current_envs}\n\n"
            f"Generate new or modified environments that specifically target the weak outcome metrics.\n"
            f"Consider:\n"
            f"1. Reducing difficulty for environments with weak outcomes\n"
            f"2. Adding scaffolding or hints\n"
            f"3. Increasing reward density where outcome feedback suggests a need\n"
            f"4. Creating focused micro-tasks for each weak outcome metric\n\n"
            f"Return a JSON object with an 'environments' array."
        )

    def _parse_response(self, response: Any) -> List[EnvironmentConfig]:
        """Parse LLM response into EnvironmentConfig objects."""
        configs = []
        if not isinstance(response, dict):
            logger.warning("Failed to parse environment response: expected an object")
            return configs

        env_data = response.get("environments", [])
        if not isinstance(env_data, list):
            logger.warning(
                "Failed to parse environment response: 'environments' must be a list"
            )
            return configs

        for index, item in enumerate(env_data):
            try:
                self._validate_environment_data(item)
                config = EnvironmentConfig.from_dict(item)
                configs.append(config)
            except (KeyError, TypeError, ValueError) as e:
                logger.warning(
                    f"Failed to parse environment config at index {index}: {e}"
                )
                continue

        return configs

    @staticmethod
    def _validate_environment_data(data: Any) -> None:
        """Validate fields that are shared by generated environment configs."""
        if not isinstance(data, dict):
            raise TypeError("each environment config must be an object")

        for field in ("name", "description"):
            value = data.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"'{field}' must be a non-empty string")

        difficulty = data.get("difficulty", DifficultyLevel.EASY)
        if isinstance(difficulty, str):
            DifficultyLevel(difficulty)
        elif not isinstance(difficulty, DifficultyLevel):
            raise TypeError("'difficulty' must be a valid difficulty string")

        parameters = data.get("parameters", {})
        if not isinstance(parameters, dict):
            raise TypeError("'parameters' must be an object")

        for field in ("grid_size", "num_items", "num_obstacles"):
            if field not in parameters:
                continue
            value = parameters[field]
            minimum = 2 if field == "grid_size" else 0
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"parameter '{field}' must be an integer >= {minimum}")

        for field in ("complexity", "noise_level", "hint_frequency"):
            if field not in parameters:
                continue
            value = parameters[field]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError(
                    f"parameter '{field}' must be a finite number in [0, 1]"
                )

        if "skill_focus" in parameters:
            skill_focus = parameters["skill_focus"]
            if not isinstance(skill_focus, str) or not skill_focus.strip():
                raise ValueError("parameter 'skill_focus' must be a non-empty string")
        if "scaffolding" in parameters and not isinstance(
            parameters["scaffolding"], bool
        ):
            raise TypeError("parameter 'scaffolding' must be a boolean")

        target_skills = data.get("target_skills", [])
        if not isinstance(target_skills, list) or any(
            not isinstance(skill, str) or not skill.strip() for skill in target_skills
        ):
            raise TypeError("'target_skills' must be a list of non-empty strings")

        max_steps = data.get("max_steps", 100)
        if (
            isinstance(max_steps, bool)
            or not isinstance(max_steps, int)
            or max_steps <= 0
        ):
            raise ValueError("'max_steps' must be a positive integer")

        reward_scale = data.get("reward_scale", 1.0)
        if (
            isinstance(reward_scale, bool)
            or not isinstance(reward_scale, (int, float))
            or not math.isfinite(reward_scale)
            or reward_scale <= 0
        ):
            raise ValueError("'reward_scale' must be a finite positive number")

        seed = data.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise TypeError("'seed' must be an integer or null")

        metadata = data.get("metadata", {})
        if not isinstance(metadata, dict):
            raise TypeError("'metadata' must be an object")

    @staticmethod
    def _build_fallback_configs(
        skills: List[str],
        difficulty: DifficultyLevel,
        num_environments: int,
    ) -> List[EnvironmentConfig]:
        """Build simple deterministic configs when generation yields no valid entries."""
        fallback_skills = [
            skill.strip()
            for skill in skills
            if isinstance(skill, str) and skill.strip()
        ]
        if not fallback_skills:
            fallback_skills = ["general_task"]

        return [
            EnvironmentConfig(
                name=f"fallback_training_{index}",
                description=f"Fallback environment for training {skill}",
                difficulty=difficulty,
                parameters={
                    "skill_focus": skill,
                    "grid_size": 5,
                    "num_items": 3,
                    "num_obstacles": 2,
                },
                target_skills=[skill],
            )
            for index in range(num_environments)
            for skill in [fallback_skills[index % len(fallback_skills)]]
        ]

    def _merge_configs(
        self,
        current: List[EnvironmentConfig],
        new: List[EnvironmentConfig],
        result: EvaluationResult,
    ) -> List[EnvironmentConfig]:
        """Merge current and new configs, keeping effective ones."""
        # Preserve task targets that do not map directly to evaluator metrics.
        metric_names = {ss.skill_name for ss in result.skill_scores}
        strong_metrics = {ss.skill_name for ss in result.get_strong_skills()}
        kept = [
            config
            for config in current
            if not set(config.target_skills).intersection(metric_names)
            or set(config.target_skills).intersection(strong_metrics)
        ]

        # Add all new configs
        merged = kept + new

        # Deduplicate by name
        seen = set()
        deduplicated = []
        for c in merged:
            if c.name not in seen:
                seen.add(c.name)
                deduplicated.append(c)

        return deduplicated
