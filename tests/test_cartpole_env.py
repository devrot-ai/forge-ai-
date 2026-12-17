import unittest
from unittest.mock import Mock

from envgen.environments.base import EnvironmentConfig
from envgen.environments.cartpole_env import CartPoleEnvironment
from envgen.environments.gymnasium_wrapper import GymnasiumEnvironment, gym
from envgen.environments.maze_env import MazeEnvironment
from envgen.environments.multi_agent_env import MultiAgentEnvironment
from envgen.environments.puzzle_env import PuzzleEnvironment
from envgen.environments.resource_env import ResourceEnvironment
from envgen.environments.text_env import TextTaskEnvironment
from envgen.utils.types import Action


class TestCartPoleEnvironment(unittest.TestCase):
    def test_reward_scale_must_be_a_finite_real_number(self):
        invalid_scales = (
            True,
            "1.0",
            None,
            float("nan"),
            float("inf"),
            float("-inf"),
        )

        for reward_scale in invalid_scales:
            with self.subTest(reward_scale=reward_scale):
                config = EnvironmentConfig(
                    name="invalid_reward_scale",
                    description="Reject invalid reward scales",
                    reward_scale=reward_scale,
                )

                with self.assertRaisesRegex(
                    ValueError, "reward_scale must be a finite real number"
                ):
                    CartPoleEnvironment(config)

    def test_finite_reward_scales_are_accepted(self):
        for reward_scale in (-2.0, 0.0, 1.5):
            with self.subTest(reward_scale=reward_scale):
                config = EnvironmentConfig(
                    name="valid_reward_scale",
                    description="Accept finite reward scales",
                    reward_scale=reward_scale,
                )

                CartPoleEnvironment(config)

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

    @unittest.skipIf(gym is None, "gymnasium is not installed")
    def test_gymnasium_wrapper_closes_underlying_environment(self):
        env = CartPoleEnvironment(
            EnvironmentConfig(
                name="closable_cartpole",
                description="Test Gymnasium close delegation",
            )
        )
        env.close = Mock()
        wrapped_env = GymnasiumEnvironment(env)

        wrapped_env.close()

        env.close.assert_called_once_with()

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


class TestEnvironmentRewardScale(unittest.TestCase):
    def _create_environment(self, environment_type, reward_scale):
        return environment_type(
            EnvironmentConfig(
                name="reward_scale_test",
                description="Test reward scaling",
                reward_scale=reward_scale,
                seed=42,
            )
        )

    def test_reward_scale_applies_to_single_agent_step_rewards(self):
        cases = (
            (CartPoleEnvironment, Action("noop")),
            (MazeEnvironment, Action("noop")),
            (PuzzleEnvironment, Action("noop")),
            (ResourceEnvironment, Action("wait")),
            (TextTaskEnvironment, Action("noop")),
            (MultiAgentEnvironment, Action("noop")),
        )

        for environment_type, action in cases:
            with self.subTest(environment=environment_type.__name__):
                base_env = self._create_environment(environment_type, 1.0)
                scaled_env = self._create_environment(environment_type, 2.5)
                base_env.reset()
                scaled_env.reset()

                base_reward = base_env.step(action)[1]
                scaled_reward = scaled_env.step(action)[1]

                self.assertAlmostEqual(scaled_reward, base_reward * 2.5)

    def test_reward_scale_applies_to_each_joint_action_reward(self):
        base_env = self._create_environment(MultiAgentEnvironment, 1.0)
        scaled_env = self._create_environment(MultiAgentEnvironment, 2.5)
        base_env.reset()
        scaled_env.reset()
        actions = [Action("noop"), Action("noop")]

        base_rewards = base_env.step_agents(actions)[1]
        scaled_rewards = scaled_env.step_agents(actions)[1]

        self.assertEqual(len(scaled_rewards), 2)
        for base_reward, scaled_reward in zip(base_rewards, scaled_rewards):
            self.assertAlmostEqual(scaled_reward, base_reward * 2.5)


if __name__ == "__main__":
    unittest.main()
