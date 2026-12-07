import unittest

from envgen.environments.base import EnvironmentConfig
from envgen.environments.resource_env import ResourceEnvironment
from envgen.utils.types import Action


class TestResourceEnvironment(unittest.TestCase):
    def test_invalid_resource_parameters_are_rejected(self):
        invalid_parameters = (
            {"num_resource_types": 0},
            {"num_resource_types": 1.5},
            {"num_resource_types": True},
            {"num_tasks": 0},
            {"num_tasks": -1},
            {"num_tasks": 1.5},
            {"initial_resources": -0.1},
            {"initial_resources": 5.1, "max_resources": 5.0},
            {"max_resources": 0},
            {"max_resources": float("inf")},
            {"collection_rate": -0.1},
            {"scarcity": -0.1},
            {"scarcity": 1.1},
            {"scarcity": float("nan")},
            {"noise_level": -0.1},
            {"noise_level": 1.1},
            {"noise_level": float("nan")},
        )

        for parameters in invalid_parameters:
            with self.subTest(parameters=parameters):
                config = EnvironmentConfig(
                    name="invalid_resource_config",
                    description="Reject invalid resource environment parameters",
                    parameters=parameters,
                )

                with self.assertRaises(ValueError):
                    ResourceEnvironment(config)

    def test_valid_boundary_resource_parameters_are_accepted(self):
        config = EnvironmentConfig(
            name="boundary_resource_config",
            description="Accept supported resource parameter boundaries",
            parameters={
                "num_resource_types": 1,
                "num_tasks": 1,
                "initial_resources": 0,
                "max_resources": 1,
                "collection_rate": 0,
                "scarcity": 0,
                "noise_level": 1,
            },
        )

        env = ResourceEnvironment(config)

        self.assertEqual(env.num_resource_types, 1)
        self.assertEqual(env.num_tasks, 1)

    def test_step_after_completion_does_not_award_bonus_again(self):
        config = EnvironmentConfig(
            name="completed_resource_episode",
            description="Do not repeat terminal rewards after completion",
            parameters={"num_resource_types": 1, "num_tasks": 1, "noise_level": 0},
            seed=7,
        )
        env = ResourceEnvironment(config)
        env.reset()
        task = env.tasks[0]
        env.resources.update(task["requirements"])

        _, _, done, _ = env.step(Action("execute_task", {"task_index": 0}))
        self.assertTrue(done)
        step_count = env.current_step
        completed_count = len(env.completed_tasks)
        total_consumed = env.total_consumed

        _, reward, done, _ = env.step(Action("wait", {}))

        self.assertTrue(done)
        self.assertEqual(reward, 0.0)
        self.assertEqual(env.current_step, step_count)
        self.assertEqual(len(env.completed_tasks), completed_count)
        self.assertEqual(env.total_consumed, total_consumed)


if __name__ == "__main__":
    unittest.main()
