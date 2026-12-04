import unittest

from envgen.environments.base import EnvironmentConfig
from envgen.environments.text_env import TextTaskEnvironment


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


if __name__ == "__main__":
    unittest.main()
