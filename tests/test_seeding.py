import random
import subprocess
import sys
import unittest
from pathlib import Path

from envgen.config.loader import ConfigLoader
from envgen.environments.base import EnvironmentConfig
from envgen.pipeline.trainer import PipelineConfig, TrainingPipeline


class TestTrainingSeeding(unittest.TestCase):
    def test_seed_everything_repeats_python_random_sequence(self):
        from envgen.utils.seeding import seed_everything

        seed_everything(42)
        first_value = random.random()

        seed_everything(42)

        self.assertEqual(random.random(), first_value)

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


if __name__ == "__main__":
    unittest.main()
