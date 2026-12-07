"""Basic tests for the EnvGen-LLM framework."""

import sys
import unittest
from pathlib import Path

# isort: off
sys.path.insert(0, str(Path(__file__).parent.parent))
# isort: on

from envgen.agents.ppo_agent import PPOAgent
from envgen.curriculum.manager import CurriculumManager
from envgen.environments.base import EnvironmentConfig
from envgen.environments.maze_env import MazeEnvironment
from envgen.environments.puzzle_env import PuzzleEnvironment
from envgen.evaluators.skill_evaluator import SkillEvaluator
from envgen.llm.generator import EnvironmentGenerator, MockLLMClient
from envgen.llm.ollama_client import OllamaLLMClient
from envgen.rewards.engine import RewardEngine
from envgen.utils.types import (
    Action,
    DifficultyLevel,
    Episode,
    EvaluationResult,
    Observation,
    SkillScore,
    Transition,
)


class TestTypes(unittest.TestCase):
    """Test core data types."""

    def test_observation(self):
        obs = Observation(state={"x": 1, "y": 2})
        self.assertEqual(obs.state["x"], 1)
        self.assertEqual(obs.state["y"], 2)
        d = obs.to_dict()
        self.assertIn("state", d)

    def test_action(self):
        action = Action(action_type="move", parameters={"direction": "up"})
        self.assertEqual(action.action_type, "move")
        self.assertEqual(action.parameters["direction"], "up")

    def test_episode(self):
        ep = Episode()
        obs1 = Observation(state={"pos": [0, 0]})
        obs2 = Observation(state={"pos": [0, 1]})
        action = Action(action_type="move")
        t = Transition(observation=obs1, action=action, reward=1.0, next_observation=obs2, done=False)
        ep.add_transition(t)
        self.assertEqual(ep.length, 1)
        self.assertEqual(ep.total_reward, 1.0)

    def test_evaluation_result(self):
        result = EvaluationResult(
            agent_id="test",
            skill_scores=[
                SkillScore("navigation", 0.8, 8.0),
                SkillScore("planning", 0.3, 3.0),
                SkillScore("reasoning", 0.6, 6.0),
            ],
            overall_score=0.57,
        )
        self.assertEqual(result.get_skill_score("navigation"), 0.8)
        self.assertIsNone(result.get_skill_score("unknown"))
        weak = result.get_weak_skills(threshold=0.5)
        self.assertEqual(len(weak), 1)
        self.assertEqual(weak[0].skill_name, "planning")

    def test_environment_config(self):
        cfg = EnvironmentConfig(
            name="test_env",
            description="A test environment",
            difficulty=DifficultyLevel.MEDIUM,
            parameters={"grid_size": 5},
            target_skills=["navigation"],
        )
        d = cfg.to_dict()
        self.assertEqual(d["name"], "test_env")
        self.assertEqual(d["difficulty"], "medium")

        restored = EnvironmentConfig.from_dict(d)
        self.assertEqual(restored.name, "test_env")
        self.assertEqual(restored.difficulty, DifficultyLevel.MEDIUM)


class TestOllamaClient(unittest.TestCase):
    def test_rejects_non_http_base_urls(self):
        for base_url in ("file:///tmp/ollama", "ftp://localhost:11434"):
            with self.subTest(base_url=base_url):
                with self.assertRaises(ValueError):
                    OllamaLLMClient({"base_url": base_url})


class TestPuzzleEnvironment(unittest.TestCase):
    """Test the puzzle environment."""

    def test_complexity_and_probability_parameters_must_be_between_zero_and_one(self):
        invalid_values = (
            True,
            "0.5",
            float("nan"),
            float("inf"),
            -0.1,
            1.1,
        )
        for parameter in ("complexity", "noise_level", "hint_frequency"):
            for value in invalid_values:
                with self.subTest(parameter=parameter, value=value):
                    config = EnvironmentConfig(
                        name="invalid_puzzle_parameter",
                        description="Reject invalid puzzle parameter values",
                        parameters={parameter: value},
                    )

                    with self.assertRaises(ValueError):
                        PuzzleEnvironment(config)

    def test_complexity_and_probability_parameters_accept_boundaries(self):
        config = EnvironmentConfig(
            name="boundary_puzzle_parameters",
            description="Accept supported puzzle parameter boundaries",
            parameters={
                "complexity": 0.0,
                "noise_level": 1.0,
                "hint_frequency": 0.0,
            },
        )

        env = PuzzleEnvironment(config)

        self.assertEqual(env.complexity, 0.0)
        self.assertEqual(env.noise_level, 1.0)
        self.assertEqual(env.hint_frequency, 0.0)

    def test_max_steps_must_be_a_positive_integer(self):
        for max_steps in (0, -1, 1.5, True):
            with self.subTest(max_steps=max_steps):
                config = EnvironmentConfig(
                    name="invalid_step_limit",
                    description="Reject invalid episode step limits",
                    max_steps=max_steps,
                )

                with self.assertRaisesRegex(
                    ValueError, "max_steps must be a positive integer"
                ):
                    PuzzleEnvironment(config)

    def setUp(self):
        self.cfg = EnvironmentConfig(
            name="test_puzzle",
            description="Test puzzle",
            difficulty=DifficultyLevel.EASY,
            parameters={
                "grid_size": 5,
                "num_items": 2,
                "num_obstacles": 1,
                "complexity": 0.2,
                "noise_level": 0.0,
            },
            target_skills=["navigation", "planning"],
            max_steps=50,
            seed=42,
        )
        self.env = PuzzleEnvironment(self.cfg)

    def test_reset(self):
        obs = self.env.reset()
        self.assertIsInstance(obs, Observation)
        self.assertIn("position", obs.state)
        self.assertFalse(self.env.done)

    def test_generated_items_and_goal_are_reachable(self):
        for seed in range(25):
            config = EnvironmentConfig(
                name="reachable_puzzle",
                description="Keep puzzle objectives reachable",
                parameters={"grid_size": 3, "num_items": 2, "num_obstacles": 3},
                seed=seed,
            )
            env = PuzzleEnvironment(config)
            env.reset()

            reachable = {(0, 0)}
            frontier = [(0, 0)]
            while frontier:
                y, x = frontier.pop()
                for neighbor in (
                    (y - 1, x),
                    (y + 1, x),
                    (y, x - 1),
                    (y, x + 1),
                ):
                    ny, nx = neighbor
                    if (
                        0 <= ny < env.grid_size
                        and 0 <= nx < env.grid_size
                        and neighbor not in env.obstacles
                        and neighbor not in reachable
                    ):
                        reachable.add(neighbor)
                        frontier.append(neighbor)

            required_positions = {env.goal_pos, *env.items}
            self.assertTrue(
                required_positions.issubset(reachable),
                f"Puzzle objectives are unreachable for seed {seed}",
            )

    def test_step(self):
        self.env.reset()
        self.env.get_observation()
        actions = self.env.get_available_actions()
        self.assertTrue(len(actions) > 0)

        action = Action(action_type="move", parameters={"direction": "right"})
        next_obs, reward, done, info = self.env.step(action)
        self.assertIsInstance(next_obs, Observation)
        self.assertIsInstance(reward, float)
        self.assertIsInstance(done, bool)

    def test_move_toward_goal_receives_planning_reward(self):
        self.env.agent_pos = (1, 1)
        self.env.goal_pos = (1, 3)
        self.env.obstacles.clear()
        self.env.visited = {(1, 1)}

        reward, _, skills = self.env._handle_move("right")

        self.assertAlmostEqual(reward, 0.15)
        self.assertIn("navigation", skills)
        self.assertIn("planning", skills)

    def test_revisiting_a_cell_does_not_receive_exploration_reward(self):
        self.env.agent_pos = (1, 1)
        self.env.goal_pos = (0, 0)
        self.env.obstacles.clear()
        self.env.visited = {(1, 1), (1, 2)}

        reward, _, skills = self.env._handle_move("right")

        self.assertEqual(reward, 0.0)
        self.assertNotIn("navigation", skills)

    def test_render(self):
        self.env.reset()
        rendered = self.env.render()
        self.assertIsInstance(rendered, str)
        self.assertIn("@", rendered)  # Agent marker

    def test_collect_item(self):
        self.env.reset()
        # Move to an item position and collect
        for _ in range(10):
            if self.env.is_terminal():
                break
            actions = self.env.get_available_actions()
            for a in actions:
                if a.action_type == "collect":
                    obs, reward, done, info = self.env.step(a)
                    if info.get("collected"):
                        self.assertIn("reasoning", info.get("skills_demonstrated", []))
                        return
            # Random move
            action = self.env.random_action()
            self.env.step(action)

        # If we didn't collect, that's OK — depends on random layout


class TestTerminalEnvironmentSteps(unittest.TestCase):
    def test_puzzle_ignores_actions_after_step_limit(self):
        env = PuzzleEnvironment(
            EnvironmentConfig(
                name="terminal_puzzle",
                description="Test terminal puzzle steps",
                max_steps=1,
                parameters={"noise_level": 0},
                seed=1,
            )
        )
        env.reset()
        _, _, done, _ = env.step(Action("noop"))
        self.assertTrue(done)
        terminal_state = (env.current_step, env.agent_pos, env.items.copy())

        _, reward, done, info = env.step(Action("collect"))

        self.assertTrue(done)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info, {})
        self.assertEqual((env.current_step, env.agent_pos, env.items), terminal_state)

    def test_maze_ignores_actions_after_step_limit(self):
        env = MazeEnvironment(
            EnvironmentConfig(
                name="terminal_maze",
                description="Test terminal maze steps",
                max_steps=1,
                parameters={"noise_level": 0},
                seed=1,
            )
        )
        env.reset()
        _, _, done, _ = env.step(Action("noop"))
        self.assertTrue(done)
        terminal_state = (env.current_step, env.steps_taken, env.agent_pos)

        _, reward, done, info = env.step(Action("move", {"direction": "right"}))

        self.assertTrue(done)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info, {})
        self.assertEqual(
            (env.current_step, env.steps_taken, env.agent_pos), terminal_state
        )

    def test_agent_episode_respects_maze_step_limit(self):
        env = MazeEnvironment(
            EnvironmentConfig(
                name="agent_step_limit_maze",
                description="Test agent episode step counting",
                max_steps=4,
                parameters={"noise_level": 0},
                seed=3,
            )
        )
        agent = PPOAgent()
        agent.select_action = lambda observation, actions: actions[-1]

        episode = agent.run_episode(env)

        self.assertEqual(episode.length, 4)
        self.assertEqual(env.steps_taken, 4)
        self.assertEqual(env.current_step, 4)
        self.assertTrue(episode.transitions[-1].done)
        self.assertEqual(
            [
                transition.next_observation.state["current_step"]
                for transition in episode.transitions
            ],
            [1, 2, 3, 4],
        )


class TestPPOAgent(unittest.TestCase):
    """Test the PPO agent."""

    def setUp(self):
        self.agent = PPOAgent(
            name="test_agent",
            config={"learning_rate": 0.1, "initial_epsilon": 0.5},
        )

    def test_select_action(self):
        obs = Observation(state={"position": [0, 0], "collected_items": [], "items_remaining": 3, "grid_size": 5})
        actions = [
            Action(action_type="move", parameters={"direction": "up"}),
            Action(action_type="move", parameters={"direction": "right"}),
        ]
        action = self.agent.select_action(obs, actions)
        self.assertIn(action, actions)

    def test_train(self):
        # Create a simple episode
        obs1 = Observation(state={"position": [0, 0], "collected_items": [], "items_remaining": 3, "grid_size": 5})
        obs2 = Observation(state={"position": [0, 1], "collected_items": [], "items_remaining": 3, "grid_size": 5})
        action = Action(action_type="move", parameters={"direction": "right"})
        t = Transition(observation=obs1, action=action, reward=0.5, next_observation=obs2, done=False)
        ep = Episode()
        ep.add_transition(t)
        ep.environment_config = {"parameters": {"grid_size": 5, "num_items": 3}}

        metrics = self.agent.train([ep])
        self.assertIn("loss", metrics)
        self.assertIn("num_updates", metrics)
        self.assertGreater(metrics["num_updates"], 0)

    def test_save_load(self):
        import os
        import tempfile

        # Train a bit
        obs = Observation(state={"position": [0, 0], "collected_items": [], "items_remaining": 3, "grid_size": 5})
        action = Action(action_type="move", parameters={"direction": "right"})
        t = Transition(observation=obs, action=action, reward=0.5, next_observation=obs, done=False)
        ep = Episode()
        ep.add_transition(t)
        self.agent.train([ep])

        # Save and load
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            path = f.name

        try:
            self.agent.save(path)
            new_agent = PPOAgent(name="loaded_agent")
            new_agent.load(path)
            self.assertEqual(len(new_agent.value_function), len(self.agent.value_function))
        finally:
            os.unlink(path)


class TestSkillEvaluator(unittest.TestCase):
    """Test the skill evaluator."""

    def setUp(self):
        self.evaluator = SkillEvaluator()

    def test_skill_names(self):
        names = self.evaluator.get_metric_names()
        self.assertEqual(
            names,
            [
                "movement_success_rate",
                "objective_progress",
                "collection_success_rate",
                "collection_completion_fraction",
                "estimated_path_efficiency",
            ],
        )
        self.assertEqual(self.evaluator.get_skill_names(), names)

    def test_empty_episodes(self):
        result = self.evaluator.evaluate([], "test_agent")
        self.assertEqual(result.overall_score, 0.0)
        self.assertEqual(len(result.skill_scores), 0)

    def test_evaluate_episodes(self):
        # Create episodes with some skill demonstrations
        episodes = []
        for _ in range(5):
            obs1 = Observation(state={"position": [0, 0], "collected_items": [], "items_remaining": 3, "grid_size": 5})
            obs2 = Observation(
                state={"position": [0, 1], "collected_items": ["key"], "items_remaining": 2, "grid_size": 5}
            )
            action = Action(action_type="move", parameters={"direction": "right"})
            t = Transition(
                observation=obs1,
                action=action,
                reward=1.0,
                next_observation=obs2,
                done=False,
                info={"moved": True, "skills_demonstrated": ["navigation", "planning"]},
            )
            ep = Episode()
            ep.add_transition(t)
            ep.environment_config = {"parameters": {"grid_size": 5, "num_items": 3}}
            episodes.append(ep)

        result = self.evaluator.evaluate(episodes, "test_agent")
        self.assertGreater(len(result.skill_scores), 0)
        self.assertGreater(result.overall_score, 0)
        self.assertIn("mean_reward", result.episode_stats)

    def test_skill_scores_use_outcomes_not_skill_labels(self):
        obs = Observation(
            state={"position": [0, 0], "collected_items": [], "items_remaining": 3, "grid_size": 5}
        )
        transition = Transition(
            observation=obs,
            action=Action(action_type="move", parameters={"direction": "left"}),
            reward=0.0,
            next_observation=obs,
            done=False,
            info={"moved": False, "skills_demonstrated": self.evaluator.get_skill_names()},
        )
        episode = Episode()
        episode.add_transition(transition)
        episode.environment_config = {"parameters": {"grid_size": 5, "num_items": 3}}

        result = self.evaluator.evaluate([episode], "test_agent")

        for metric in self.evaluator.get_metric_names():
            self.assertEqual(result.get_skill_score(metric), 0.0)
        self.assertEqual(result.episode_stats["success_rate"], 0.0)

    def test_outcome_metric_scores_match_observed_transitions(self):
        states = [
            {"position": [0, 0], "items_remaining": 3, "collected_items": []},
            {"position": [0, 1], "items_remaining": 3, "collected_items": []},
            {"position": [0, 1], "items_remaining": 3, "collected_items": []},
            {"position": [0, 1], "items_remaining": 2, "collected_items": ["key"]},
            {"position": [0, 1], "items_remaining": 2, "collected_items": ["key"]},
        ]
        actions = [
            Action("move"),
            Action("move"),
            Action("collect"),
            Action("collect"),
        ]
        infos = [{}, {"moved": False}, {"collected": True}, {"collected": False}]
        episode = Episode(
            environment_config={"parameters": {"grid_size": 5, "num_items": 3}}
        )
        for index, action in enumerate(actions):
            episode.add_transition(
                Transition(
                    observation=Observation(state=states[index]),
                    action=action,
                    reward=0.0,
                    next_observation=Observation(state=states[index + 1]),
                    done=False,
                    info=infos[index],
                )
            )

        result = self.evaluator.evaluate([episode], "test_agent")

        self.assertAlmostEqual(result.get_skill_score("movement_success_rate"), 0.5)
        self.assertAlmostEqual(result.get_skill_score("objective_progress"), 1 / 3)
        self.assertAlmostEqual(result.get_skill_score("collection_success_rate"), 0.5)
        self.assertAlmostEqual(
            result.get_skill_score("collection_completion_fraction"), 1 / 3
        )
        self.assertEqual(result.get_skill_score("estimated_path_efficiency"), 0.0)

        completed_episode = Episode(
            environment_config={"parameters": {"grid_size": 5, "num_items": 3}}
        )
        observation = Observation(state={"items_remaining": 0})
        for index in range(30):
            completed_episode.add_transition(
                Transition(
                    observation=observation,
                    action=Action("wait"),
                    reward=0.0,
                    next_observation=observation,
                    done=index == 29,
                    info={"goal_reached": index == 29},
                )
            )

        completed_result = self.evaluator.evaluate([completed_episode], "test_agent")
        self.assertAlmostEqual(
            completed_result.get_skill_score("estimated_path_efficiency"), 0.5
        )


class TestEnvironmentGeneratorValidation(unittest.TestCase):
    """Test validation and fallback behavior for generated environments."""

    def setUp(self):
        self.generator = EnvironmentGenerator(MockLLMClient())

    def test_parse_response_validates_configs(self):
        response = {
            "environments": [
                {
                    "name": "valid_env",
                    "description": "A valid generated environment",
                    "difficulty": "medium",
                    "parameters": {"grid_size": 5, "num_items": 2},
                    "target_skills": ["navigation"],
                },
                {
                    "name": "invalid_grid",
                    "description": "An invalid generated environment",
                    "parameters": {"grid_size": 1},
                },
                None,
            ]
        }

        configs = self.generator._parse_response(response)

        self.assertEqual(len(configs), 1)
        self.assertEqual(configs[0].name, "valid_env")
        self.assertEqual(configs[0].difficulty, DifficultyLevel.MEDIUM)

    def test_parse_response_rejects_malformed_response(self):
        self.assertEqual(self.generator._parse_response(["not", "an", "object"]), [])

    def test_mock_generates_valid_configs_for_many_skills(self):
        skill_keywords = [
            "navigation",
            "planning",
            "reasoning",
            "memory",
            "tool",
            "search",
            "solve",
            "pattern",
            "logic",
            "math",
        ]
        response = MockLLMClient().generate_json(f"Skills to train: {', '.join(skill_keywords)}")

        configs = self.generator._parse_response(response)

        self.assertEqual(len(configs), len(skill_keywords))

    def test_initial_generation_uses_fallback_when_all_configs_are_invalid(self):
        class InvalidResponseClient(MockLLMClient):
            def generate_json(self, prompt, system_prompt=None):
                return {"environments": [{"name": "", "description": "Missing name"}]}

        generator = EnvironmentGenerator(InvalidResponseClient())

        configs = generator.generate_initial(
            task_description="Navigate to a goal",
            skills=["navigation", "planning"],
            difficulty=DifficultyLevel.EASY,
            num_environments=2,
        )

        self.assertEqual(len(configs), 2)
        self.assertEqual(configs[0].target_skills, ["navigation"])
        self.assertEqual(configs[1].target_skills, ["planning"])
        self.assertTrue(generator.generation_history[-1]["used_fallback"])

    def test_adaptation_keeps_current_configs_when_all_configs_are_invalid(self):
        class InvalidResponseClient(MockLLMClient):
            def generate_json(self, prompt, system_prompt=None):
                return {"environments": [{"name": "", "description": "Missing name"}]}

        generator = EnvironmentGenerator(InvalidResponseClient())
        current_configs = [
            EnvironmentConfig(
                name="current_env",
                description="Existing training environment",
                difficulty=DifficultyLevel.EASY,
                parameters={"grid_size": 5},
                target_skills=["navigation"],
            )
        ]
        evaluation_result = EvaluationResult(agent_id="test_agent", overall_score=0.2)

        configs = generator.adapt_environments(evaluation_result, current_configs, "Navigate to a goal")

        self.assertEqual(configs, current_configs)
        self.assertTrue(generator.generation_history[-1]["used_fallback"])

    def test_mock_adaptation_targets_weak_outcome_metrics(self):
        metric = "collection_success_rate"
        current_config = EnvironmentConfig(
            name="existing_task",
            description="Existing environment for the navigation task",
            target_skills=["navigation"],
        )
        result = EvaluationResult(
            agent_id="test_agent",
            skill_scores=[SkillScore(metric, 0.2, 1.0)],
            overall_score=0.2,
        )

        configs = self.generator.adapt_environments(
            result, [current_config], "Collect items and reach the goal"
        )

        self.assertIn(current_config, configs)
        self.assertTrue(any(config.target_skills == [metric] for config in configs))
        self.assertEqual(
            self.generator.generation_history[-1]["evaluation_summary"][
                "weak_metrics"
            ],
            [f"{metric}:0.20"],
        )


class TestCurriculumManager(unittest.TestCase):
    """Test the curriculum manager."""

    def setUp(self):
        self.curriculum = CurriculumManager()
        self.curriculum.add_stage("easy", DifficultyLevel.EASY, skill_targets=["navigation"])
        self.curriculum.add_stage("medium", DifficultyLevel.MEDIUM, skill_targets=["navigation", "planning"])

    def test_initial_stage(self):
        self.assertEqual(self.curriculum.current_stage, 0)
        stage = self.curriculum.get_current_stage()
        self.assertEqual(stage.name, "easy")

    def test_update(self):
        result = EvaluationResult(
            agent_id="test",
            skill_scores=[
                SkillScore("navigation", 0.8, 8.0),
                SkillScore("planning", 0.7, 7.0),
            ],
            overall_score=0.75,
        )
        record = self.curriculum.update(result)
        self.assertIn("action", record)
        self.assertIn("stage", record)

    def test_progress_report(self):
        result = EvaluationResult(
            agent_id="test",
            skill_scores=[SkillScore("navigation", 0.5, 5.0)],
            overall_score=0.5,
        )
        self.curriculum.update(result)
        report = self.curriculum.get_progress_report()
        self.assertIn("current_stage", report)
        self.assertIn("skill_progress", report)


class TestRewardEngine(unittest.TestCase):
    """Test the reward engine."""

    def test_add_component(self):
        engine = RewardEngine()
        engine.add_component(
            "test",
            1.0,
            lambda t: 1.0 if t.info.get("success") else 0.0,
        )
        self.assertEqual(len(engine.components), 1)

    def test_compute(self):
        engine = RewardEngine()
        engine.add_component(
            "success",
            1.0,
            RewardEngine.sparse_reward("success", 1.0, 0.0),
        )
        engine.add_component(
            "step",
            0.5,
            RewardEngine.step_penalty(-0.01),
        )

        obs = Observation(state={"step": 0})
        t = Transition(
            observation=obs,
            action=Action(action_type="test"),
            reward=0.0,
            next_observation=obs,
            done=False,
            info={"success": True},
        )
        reward = engine.compute(t)
        # success=1.0*1.0 + step=0.5*(-0.01) = 0.995
        self.assertAlmostEqual(reward, 0.995, places=3)

    def test_get_weights(self):
        engine = RewardEngine()
        engine.add_component("a", 1.0, lambda t: 0.0)
        engine.add_component("b", 2.0, lambda t: 0.0)
        weights = engine.get_weights()
        self.assertEqual(weights["a"], 1.0)
        self.assertEqual(weights["b"], 2.0)


class TestMockLLM(unittest.TestCase):
    """Test the mock LLM client."""

    def test_generate(self):
        client = MockLLMClient()
        response = client.generate("Generate environments for navigation and planning")
        self.assertIsInstance(response, str)

    def test_generate_json(self):
        client = MockLLMClient()
        response = client.generate_json("Generate environments for navigation and planning tasks")
        self.assertIn("environments", response)
        self.assertIsInstance(response["environments"], list)

    def test_call_count(self):
        client = MockLLMClient()
        self.assertEqual(client.call_count, 0)
        client.generate("test")
        self.assertEqual(client.call_count, 1)


class TestEnvironmentGenerator(unittest.TestCase):
    """Test the environment generator."""

    def setUp(self):
        self.client = MockLLMClient()
        self.generator = EnvironmentGenerator(self.client)

    def test_generate_initial(self):
        configs = self.generator.generate_initial(
            task_description="Navigate and collect items",
            skills=["navigation", "planning"],
            difficulty=DifficultyLevel.EASY,
            num_environments=3,
        )
        self.assertTrue(len(configs) > 0)
        self.assertIsInstance(configs[0], EnvironmentConfig)

    def test_adapt_environments(self):
        # Generate initial
        configs = self.generator.generate_initial(
            task_description="Navigate and collect items",
            skills=["navigation", "planning"],
            difficulty=DifficultyLevel.EASY,
        )

        # Create evaluation result
        result = EvaluationResult(
            agent_id="test",
            skill_scores=[
                SkillScore("navigation", 0.8, 8.0),
                SkillScore("planning", 0.2, 2.0),
            ],
            overall_score=0.5,
        )

        adapted = self.generator.adapt_environments(
            evaluation_result=result,
            current_configs=configs,
            task_description="Navigate and collect items",
        )
        self.assertTrue(len(adapted) > 0)


if __name__ == "__main__":
    unittest.main()
