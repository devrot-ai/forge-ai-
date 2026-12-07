import argparse
import os
import random
import subprocess
import sys
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock, patch

from envgen.config.loader import ConfigLoader
from envgen.environments.base import EnvironmentConfig
from envgen.environments.gymnasium_wrapper import GymnasiumEnvironment
from envgen.environments.maze_env import MazeEnvironment
from envgen.environments.puzzle_env import PuzzleEnvironment
from envgen.environments.resource_env import ResourceEnvironment
from envgen.pipeline.multi_agent_trainer import MultiAgentPipeline
from envgen.pipeline.trainer import PipelineConfig, TrainingPipeline
from envgen.utils.types import Action, Observation

try:
    from envgen.agents.transformer_agent import TransformerAgent
except ImportError:
    TransformerAgent = None

train_module = import_module("envgen.cli.train")


class TestTrainingSeeding(unittest.TestCase):
    @unittest.skipIf(TransformerAgent is None, "torch and numpy are required")
    def test_transformer_string_features_are_stable_across_hash_seeds(self):
        script = (
            "from envgen.agents.transformer_agent import TransformerAgent\n"
            "from envgen.utils.types import Observation\n"
            "observation = Observation(state={'label': 'navigation-goal', "
            "'status': 'completed'})\n"
            "print(TransformerAgent()._flatten_observation(observation).tolist())"
        )
        encoded_features = []
        for hash_seed in ("1", "2"):
            environment = os.environ.copy()
            environment["PYTHONHASHSEED"] = hash_seed
            encoded_features.append(
                subprocess.check_output(
                    [sys.executable, "-c", script],
                    cwd=Path(__file__).resolve().parent.parent,
                    env=environment,
                    text=True,
                ).strip()
            )

        self.assertEqual(encoded_features[0], encoded_features[1])

    def test_seed_everything_repeats_python_random_sequence(self):
        from envgen.utils.seeding import seed_everything

        seed_everything(42)
        first_value = random.random()

        seed_everything(42)

        self.assertEqual(random.random(), first_value)

    def test_gymnasium_seed_does_not_change_global_python_random_state(self):
        config = EnvironmentConfig(name="seeded_puzzle", description="seed test")
        env = GymnasiumEnvironment(PuzzleEnvironment(config))
        previous_random_state = random.getstate()
        try:
            random.seed(123)
            expected_value = random.random()

            random.seed(123)
            env.seed(7)
            actual_value = random.random()
        finally:
            random.setstate(previous_random_state)

        self.assertEqual(actual_value, expected_value)

    def test_maze_generation_uses_environment_seed(self):
        config = EnvironmentConfig(
            name="seeded_maze",
            description="Test seeded maze generation",
            parameters={"maze_width": 11, "maze_height": 11},
        )
        first_env = MazeEnvironment(config)
        second_env = MazeEnvironment(config)
        first_env.seed(42)
        second_env.seed(42)

        previous_random_state = random.getstate()
        try:
            random.seed(1)
            first_env.reset()
            first_maze = [row.copy() for row in first_env.maze]

            random.seed(2)
            second_env.reset()
            second_maze = [row.copy() for row in second_env.maze]
        finally:
            random.setstate(previous_random_state)

        self.assertEqual(first_maze, second_maze)

    def test_resource_environment_uses_environment_seed(self):
        config = EnvironmentConfig(
            name="seeded_resources",
            description="Test seeded resource generation and collection",
            seed=42,
        )
        first_env = ResourceEnvironment(config)
        second_env = ResourceEnvironment(config)

        previous_random_state = random.getstate()
        try:
            random.seed(1)
            first_env.reset()
            _, first_reward, _, _ = first_env.step(Action("collect", {}))
            first_tasks = first_env.tasks
            first_resources = first_env.resources.copy()

            random.seed(2)
            second_env.reset()
            _, second_reward, _, _ = second_env.step(Action("collect", {}))
            second_tasks = second_env.tasks
            second_resources = second_env.resources.copy()
        finally:
            random.setstate(previous_random_state)

        self.assertEqual(first_tasks, second_tasks)
        self.assertEqual(first_resources, second_resources)
        self.assertEqual(first_reward, second_reward)

    def test_resource_collection_total_tracks_actual_resource_increase(self):
        config = EnvironmentConfig(
            name="resource_accounting_test",
            description="Test collection accounting at the resource cap",
            parameters={
                "num_resource_types": 1,
                "num_tasks": 1,
                "initial_resources": 9.9,
                "max_resources": 10.0,
                "collection_rate": 100.0,
                "scarcity": 0.0,
                "noise_level": 0.0,
            },
            seed=42,
        )
        env = ResourceEnvironment(config)
        env.reset()
        initial_resources = dict(env.resources)

        env.step(Action("collect", {}))

        actual_collected = sum(
            env.resources[name] - initial_resources[name] for name in env.resource_names
        )
        self.assertAlmostEqual(env.total_collected, actual_collected)

    def test_training_config_reads_optional_seed(self):
        config = ConfigLoader().get_training_config({"training": {"seed": 42}})

        self.assertEqual(config["seed"], 42)

    def test_seed_field_preserves_pipeline_positional_arguments(self):
        config = PipelineConfig("seed test", [], 10, 50, 20, 3)

        self.assertEqual(config.episodes_per_env, 3)
        self.assertIsNone(config.seed)

    def test_train_help_lists_seed_option(self):
        result = subprocess.run(
            [sys.executable, "-m", "envgen", "train", "--help"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=True,
        )

        self.assertIn("--config", result.stdout)
        self.assertIn("--seed", result.stdout)

    def test_multi_agent_cli_passes_configured_seed_to_pipeline(self):
        loader = Mock()
        loader.load.return_value = {}
        loader.get_task_config.return_value = {"description": "test", "skills": []}
        loader.get_training_config.return_value = {
            "max_cycles": 1,
            "episodes_per_cycle": 1,
            "eval_episodes": 1,
            "initial_difficulty": "easy",
            "num_initial_envs": 1,
            "save_interval": 1,
            "seed": 73,
        }
        loader.get_curriculum_config.return_value = {}
        loader.get_reward_config.return_value = {"components": []}
        loader.get_agent_config.return_value = {"type": "test"}
        loader.get_environment_config.return_value = {"type": "test"}
        loader.get_llm_config.return_value = {"client": "test"}
        loader.create_agent.return_value = Mock(name="test-agent")

        args = argparse.Namespace(
            verbose=False,
            config="test.yaml",
            cycles=None,
            episodes=None,
            agent=None,
            env_type=None,
            llm=None,
            log_dir=None,
            mlflow=False,
            mlflow_tracking_uri=None,
            early_stopping=False,
            patience=None,
            early_stopping_metric=None,
            wandb=False,
            wandb_project=None,
            seed=None,
            multi_agent=True,
            num_agents=2,
            agent_mode="competitive",
        )

        with (
            patch.object(train_module, "ConfigLoader", return_value=loader),
            patch.object(train_module, "EnvironmentGenerator"),
            patch.object(train_module, "SkillEvaluator"),
            patch.object(train_module, "CurriculumManager"),
            patch.object(train_module, "RewardEngine"),
            patch.object(train_module, "MultiAgentPipeline") as pipeline_class,
        ):
            train_module.train(args)

        self.assertEqual(pipeline_class.call_args.kwargs["config"]["seed"], 73)

    def test_pipeline_assigns_distinct_repeatable_environment_seeds(self):
        pipeline = TrainingPipeline(
            config=PipelineConfig(task_description="seed test", seed=42),
            env_generator=None,
            agent=None,
            evaluator=None,
            curriculum_manager=None,
            reward_engine=None,
            env_factory=None,
        )
        configs = [
            EnvironmentConfig(name="first", description="first"),
            EnvironmentConfig(name="second", description="second"),
        ]

        pipeline._assign_environment_seeds(configs, cycle_index=1)

        self.assertEqual([config.seed for config in configs], [10042, 10043])

    def test_multi_agent_pipeline_seeds_agents_and_cycle_environments(self):
        agents = [Mock(), Mock()]
        environments = [Mock(), Mock()]
        env_factory = Mock(side_effect=environments)
        pipeline = MultiAgentPipeline(
            num_agents=2,
            mode="cooperative",
            config={"seed": 42},
            agents=agents,
            env_factory=env_factory,
            evaluator=Mock(),
            curriculum_manager=None,
            reward_engine=None,
        )

        pipeline._create_environment()
        pipeline.history.append({})
        pipeline._create_environment()

        agents[0].set_seed.assert_called_once_with(42)
        agents[1].set_seed.assert_called_once_with(43)
        environments[0].seed.assert_called_once_with(42)
        environments[1].seed.assert_called_once_with(10_042)


class TestPuzzleGridConfiguration(unittest.TestCase):
    def test_invalid_grid_capacity_is_rejected(self):
        invalid_parameters = (
            {"grid_size": 1},
            {"grid_size": 2.5},
            {"grid_size": True},
            {"grid_size": 3, "num_items": -1},
            {"grid_size": 3, "num_items": 1.5},
            {"grid_size": 3, "num_obstacles": True},
            {"grid_size": 2, "num_items": 2, "num_obstacles": 1},
            {"grid_size": 3, "num_items": 7, "num_obstacles": 1},
        )

        for parameters in invalid_parameters:
            with self.subTest(parameters=parameters):
                config = EnvironmentConfig(
                    name="invalid_puzzle_capacity",
                    description="Reject puzzle configurations with insufficient cells",
                    parameters=parameters,
                )

                with self.assertRaises(ValueError):
                    PuzzleEnvironment(config)

    def test_reset_places_all_items_and_obstacles_at_capacity(self):
        config = EnvironmentConfig(
            name="full_puzzle_grid",
            description="Place all requested items and obstacles",
            parameters={
                "grid_size": 3,
                "num_items": 4,
                "num_obstacles": 3,
            },
            seed=42,
        )
        env = PuzzleEnvironment(config)

        env.reset()

        self.assertEqual(len(env.items), env.num_items)
        self.assertEqual(len(env.obstacles), env.num_obstacles)


class TestGymnasiumObservationFeatures(unittest.TestCase):
    def setUp(self):
        try:
            from envgen.environments.gymnasium_wrapper import GymnasiumEnvironment
        except ImportError:
            self.skipTest("gymnasium and numpy are required")

        environment = MazeEnvironment(
            EnvironmentConfig(
                name="gymnasium_maze",
                description="Test normalized maze observations",
                parameters={"maze_width": 15, "maze_height": 15},
                seed=1,
            )
        )
        self.wrapper = GymnasiumEnvironment(environment)

    def test_large_grid_features_fit_observation_space(self):
        observation = Observation(
            state={
                "agent_pos": [1, 1],
                "goal_pos": [13, 13],
                "grid_size": 15,
                "maze_width": 15,
                "maze_height": 15,
                "visited": 10,
                "current_step": 5,
                "max_steps": 100,
            }
        )

        features = self.wrapper._extract_features(observation)

        self.assertTrue(self.wrapper.observation_space.contains(features))

    def test_maze_exit_and_area_drive_normalized_features(self):
        observation = Observation(
            state={
                "agent_pos": [1, 1],
                "exit_pos": [13, 7],
                "maze_width": 15,
                "maze_height": 9,
                "visited": 10,
                "current_step": 5,
                "max_steps": 100,
            }
        )

        features = self.wrapper._extract_features(observation)

        self.assertAlmostEqual(float(features[2]), 13 / 15)
        self.assertAlmostEqual(float(features[3]), 7 / 9)
        self.assertAlmostEqual(float(features[7]), 10 / 135)
        self.assertTrue(self.wrapper.observation_space.contains(features))

    def test_ppo_and_gymnasium_features_match(self):
        try:
            from envgen.agents.ppo_torch import PPOAgentTorch
        except ImportError:
            self.skipTest("torch is required")

        observation = Observation(
            state={
                "agent_pos": [1, 1],
                "exit_pos": [13, 7],
                "maze_width": 15,
                "maze_height": 9,
                "visited": 10,
                "current_step": 5,
                "max_steps": 100,
            }
        )
        agent = PPOAgentTorch()

        agent_features = agent._flatten_observation(observation)
        wrapper_features = self.wrapper._extract_features(observation)

        self.assertEqual(agent_features.tolist(), wrapper_features.tolist())

    def test_reset_observation_fits_declared_space(self):
        features, _ = self.wrapper.reset()

        self.assertTrue(self.wrapper.observation_space.contains(features))


if __name__ == "__main__":
    unittest.main()
