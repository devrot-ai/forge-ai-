import unittest

from envgen.environments.base import EnvironmentConfig
from envgen.environments.resource_env import ResourceEnvironment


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


if __name__ == "__main__":
    unittest.main()
