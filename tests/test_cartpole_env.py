import unittest

from envgen.environments.base import EnvironmentConfig
from envgen.environments.cartpole_env import CartPoleEnvironment
from envgen.environments.gymnasium_wrapper import GymnasiumEnvironment, gym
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

        _, _, done, info = env.step(Action("noop"))

        self.assertTrue(done)
        self.assertTrue(info["truncated"])
        self.assertEqual(env.step_count, 1)

    @unittest.skipIf(gym is None, "gymnasium is not installed")
    def test_gymnasium_wrapper_reports_time_limit_as_truncation(self):
        env = CartPoleEnvironment(
            EnvironmentConfig(
                name="one_step_cartpole_gymnasium",
                description="Test Gymnasium time-limit semantics",
                max_steps=1,
                seed=1,
            )
        )
        wrapped_env = GymnasiumEnvironment(env)
        wrapped_env.reset(seed=1)

        _, _, terminated, truncated, _ = wrapped_env.step(6)

        self.assertFalse(terminated)
        self.assertTrue(truncated)

    def test_step_after_termination_does_not_change_state_or_award_reward(self):
        env = CartPoleEnvironment(
            EnvironmentConfig(
                name="one_step_cartpole_terminal_guard",
                description="Test that terminated CartPole episodes remain unchanged",
                max_steps=1,
                seed=3,
            )
        )
        env.reset()

        _, _, done, _ = env.step(Action("noop"))
        self.assertTrue(done)
        terminal_state = (
            env.current_step,
            env.steps_survived,
            env.cart_position,
            env.cart_velocity,
            env.pole_angle,
            env.pole_angular_velocity,
        )

        _, reward, done, info = env.step(Action("move", {"direction": "right"}))

        self.assertTrue(done)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info, {})
        self.assertEqual(
            (
                env.current_step,
                env.steps_survived,
                env.cart_position,
                env.cart_velocity,
                env.pole_angle,
                env.pole_angular_velocity,
            ),
            terminal_state,
        )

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
        self.assertNotIn("truncated", info)


if __name__ == "__main__":
    unittest.main()
