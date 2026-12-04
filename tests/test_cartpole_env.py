import unittest

from envgen.environments.base import EnvironmentConfig
from envgen.environments.cartpole_env import CartPoleEnvironment
from envgen.utils.types import Action


class TestCartPoleEnvironment(unittest.TestCase):
    def test_episode_stops_at_configured_step_limit(self):
        env = CartPoleEnvironment(
            EnvironmentConfig(
                name="one_step_cartpole",
                description="Test the CartPole step limit",
                max_steps=1,
            )
        )
        env.reset()
        env.cart_position = 0.0
        env.cart_velocity = 0.0
        env.pole_angle = 0.0
        env.pole_angular_velocity = 0.0

        _, _, done, _ = env.step(Action("noop"))

        self.assertTrue(done)
        self.assertEqual(env.step_count, 1)

    def test_physical_failure_reason_is_preserved_at_step_limit(self):
        env = CartPoleEnvironment(
            EnvironmentConfig(
                name="one_step_cartpole_failure",
                description="Test termination reason priority at the step limit",
                max_steps=1,
            )
        )
        env.reset()
        env.cart_position = 0.0
        env.cart_velocity = 0.0
        env.pole_angle = env.angle_threshold + 0.1
        env.pole_angular_velocity = 0.0

        _, _, done, info = env.step(Action("noop"))

        self.assertTrue(done)
        self.assertEqual(info["termination_reason"], "pole_fallen")


if __name__ == "__main__":
    unittest.main()
