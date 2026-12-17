import unittest

from envgen.environments.base import EnvironmentConfig
from envgen.environments.text_env import TextTaskEnvironment
from envgen.utils.types import Action


class TestTextTaskEnvironment(unittest.TestCase):
    def test_explicit_complexity_controls_arithmetic_puzzle_tier(self):
        def create_env(complexity):
            return TextTaskEnvironment(
                EnvironmentConfig(
                    name=f"text_complexity_{complexity}",
                    description="Test configured text puzzle complexity",
                    parameters={
                        "task_type": "arithmetic",
                        "complexity": complexity,
                    },
                    seed=42,
                )
            )

        easy_env = create_env(0.1)
        hard_env = create_env(0.9)

        easy_env.reset()
        hard_env.reset()

        self.assertRegex(easy_env.current_question, r"\d+ [+-] \d+\?")
        self.assertTrue(
            "×" in hard_env.current_question or "(" in hard_env.current_question
        )

    def test_invalid_complexity_is_rejected(self):
        for complexity in (-0.1, 1.1, float("nan"), float("inf"), True, "0.5"):
            with self.subTest(complexity=complexity):
                config = EnvironmentConfig(
                    name="invalid_text_complexity",
                    description="Reject unsupported text puzzle complexity",
                    parameters={"complexity": complexity},
                )

                with self.assertRaises(ValueError):
                    TextTaskEnvironment(config)

    def test_num_choices_must_be_between_two_and_five(self):
        for num_choices in (0, 1, 6, -1, 1.5, True, "4"):
            with self.subTest(num_choices=num_choices):
                config = EnvironmentConfig(
                    name="invalid_text_choices",
                    description="Reject unsupported text puzzle choice counts",
                    parameters={"num_choices": num_choices},
                )

                with self.assertRaisesRegex(
                    ValueError, "num_choices must be an integer between 2 and 5"
                ):
                    TextTaskEnvironment(config)

        for num_choices in (2, 5):
            with self.subTest(num_choices=num_choices):
                env = TextTaskEnvironment(
                    EnvironmentConfig(
                        name="valid_text_choices",
                        description="Accept supported text puzzle choice counts",
                        parameters={"num_choices": num_choices},
                        seed=42,
                    )
                )
                env.reset()
                self.assertEqual(len(env.current_choices), num_choices)

    def test_ignores_actions_after_step_limit(self):
        env = TextTaskEnvironment(
            EnvironmentConfig(
                name="terminal_text",
                description="Test terminal text-task steps",
                max_steps=1,
                parameters={"task_type": "pattern", "allow_hints": True},
                seed=1,
            )
        )
        env.reset()
        _, _, done, _ = env.step(Action("noop"))
        self.assertTrue(done)
        terminal_state = (env.current_step, env.hints_used, env.submitted)

        _, reward, done, info = env.step(Action("request_hint"))

        self.assertTrue(done)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info, {})
        self.assertEqual(
            (env.current_step, env.hints_used, env.submitted), terminal_state
        )


if __name__ == "__main__":
    unittest.main()
