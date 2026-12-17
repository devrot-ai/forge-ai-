"""Integration tests for EnvGen-LLM.

These tests verify end-to-end pipeline flows including full training cycles,
checkpoint save/resume, parallel environments, early stopping, and
hyperparameter search. They use longer timeouts and fixed seeds for reproducibility.
"""

import json
import os
import shutil
import statistics
import tempfile
import time
import unittest
from functools import partial
from pathlib import Path

from envgen.agents.ppo_agent import PPOAgent
from envgen.curriculum.manager import CurriculumManager
from envgen.environments.base import EnvironmentConfig
from envgen.environments.puzzle_env import PuzzleEnvironment
from envgen.evaluators.skill_evaluator import SkillEvaluator
from envgen.llm.generator import EnvironmentGenerator, MockLLMClient
from envgen.pipeline.trainer import PipelineConfig, TrainingPipeline
from envgen.rewards.engine import RewardEngine
from envgen.utils.types import Action, DifficultyLevel, Episode, Observation, Transition


def _env_factory(config):
    """Top-level factory for ParallelEnvironment (can't pickle local functions)."""
    return PuzzleEnvironment(config)


def _failing_env_factory():
    raise ValueError("environment setup failed")


class _FailingStepPuzzleEnvironment(PuzzleEnvironment):
    def step(self, action):
        raise ValueError("environment step failed")


class _DoneOncePuzzleEnvironment(PuzzleEnvironment):
    def __init__(self, config):
        super().__init__(config)
        self._step_calls = 0
        self._worker_seed = None

    def seed(self, seed):
        super().seed(seed)
        self._worker_seed = seed

    def reset(self):
        self._step_calls = 0
        return super().reset()

    def step(self, action):
        self._step_calls += 1
        observation, reward, done, info = super().step(action)
        info["step_calls"] = self._step_calls
        info["nested"] = {"step_numbers": [self._step_calls]}
        return observation, reward, self._worker_seed == 0 or done, info


class _FailOnSeededStepPuzzleEnvironment(PuzzleEnvironment):
    def seed(self, seed):
        super().seed(seed)
        self._worker_seed = seed

    def step(self, action):
        if self._worker_seed == 1:
            raise ValueError("seeded environment step failed")
        return super().step(action)


class _MalformedOnSeededStepPuzzleEnvironment(PuzzleEnvironment):
    def seed(self, seed):
        super().seed(seed)
        self._worker_seed = seed

    def step(self, action):
        result = super().step(action)
        if self._worker_seed == 1:
            return result[:3]
        return result


class _MalformedFieldOnSeededStepPuzzleEnvironment(PuzzleEnvironment):
    def seed(self, seed):
        super().seed(seed)
        self._worker_seed = seed

    def step(self, action):
        result = super().step(action)
        if self._worker_seed == 1:
            return result[0], result[1], "not-a-bool", result[3]
        return result


class _NonFiniteRewardOnSeededStepPuzzleEnvironment(PuzzleEnvironment):
    def seed(self, seed):
        super().seed(seed)
        self._worker_seed = seed

    def step(self, action):
        result = super().step(action)
        if self._worker_seed == 1:
            return result[0], float("nan"), result[2], result[3]
        return result


class _NonCopyableObservationValue:
    def __deepcopy__(self, memo):
        raise TypeError("test observation cannot be copied")


class _NonCopyableObservationOnSeededStepPuzzleEnvironment(PuzzleEnvironment):
    def seed(self, seed):
        super().seed(seed)
        self._worker_seed = seed

    def step(self, action):
        result = super().step(action)
        if self._worker_seed == 1:
            observation = Observation(state={"value": _NonCopyableObservationValue()})
            return observation, result[1], result[2], result[3]
        return result


class _NonCopyableObservationOnSeededResetPuzzleEnvironment(PuzzleEnvironment):
    def seed(self, seed):
        super().seed(seed)
        self._worker_seed = seed

    def reset(self):
        observation = super().reset()
        if self._worker_seed == 1:
            return Observation(state={"value": _NonCopyableObservationValue()})
        return observation


class _NonCopyableInfoOnSeededStepPuzzleEnvironment(PuzzleEnvironment):
    def seed(self, seed):
        super().seed(seed)
        self._worker_seed = seed

    def step(self, action):
        result = super().step(action)
        if self._worker_seed == 1:
            return result[0], result[1], result[2], {
                "value": _NonCopyableObservationValue()
            }
        return result


class _MalformedOnSeededResetPuzzleEnvironment(PuzzleEnvironment):
    def seed(self, seed):
        super().seed(seed)
        self._worker_seed = seed

    def reset(self):
        observation = super().reset()
        if self._worker_seed == 1:
            return "not-an-observation"
        return observation


class _MalformedAvailableActionsOnSeededPuzzleEnvironment(PuzzleEnvironment):
    def seed(self, seed):
        super().seed(seed)
        self._worker_seed = seed

    def get_available_actions(self):
        if self._worker_seed == 1:
            return ["not-an-action"]
        return super().get_available_actions()


class _MalformedRenderOnSeededPuzzleEnvironment(PuzzleEnvironment):
    def seed(self, seed):
        super().seed(seed)
        self._worker_seed = seed

    def render(self):
        if self._worker_seed == 1:
            return {"not": "text"}
        return super().render()


class _DelayedStepPuzzleEnvironment(PuzzleEnvironment):
    def step(self, action):
        time.sleep(0.25)
        return super().step(action)


class _DelayedSeededStepPuzzleEnvironment(PuzzleEnvironment):
    def seed(self, seed):
        super().seed(seed)
        self._worker_seed = seed

    def step(self, action):
        if self._worker_seed == 1:
            time.sleep(1)
        return super().step(action)


def _failing_step_env_factory(config):
    return _FailingStepPuzzleEnvironment(config)


def _done_once_env_factory(config):
    return _DoneOncePuzzleEnvironment(config)


def _fail_on_seeded_step_env_factory(config):
    return _FailOnSeededStepPuzzleEnvironment(config)


def _malformed_on_seeded_step_env_factory(config):
    return _MalformedOnSeededStepPuzzleEnvironment(config)


def _malformed_field_on_seeded_step_env_factory(config):
    return _MalformedFieldOnSeededStepPuzzleEnvironment(config)


def _non_finite_reward_on_seeded_step_env_factory(config):
    return _NonFiniteRewardOnSeededStepPuzzleEnvironment(config)


def _non_copyable_observation_on_seeded_step_env_factory(config):
    return _NonCopyableObservationOnSeededStepPuzzleEnvironment(config)


def _non_copyable_observation_on_seeded_reset_env_factory(config):
    return _NonCopyableObservationOnSeededResetPuzzleEnvironment(config)


def _non_copyable_info_on_seeded_step_env_factory(config):
    return _NonCopyableInfoOnSeededStepPuzzleEnvironment(config)


def _malformed_on_seeded_reset_env_factory(config):
    return _MalformedOnSeededResetPuzzleEnvironment(config)


def _malformed_available_actions_on_seeded_env_factory(config):
    return _MalformedAvailableActionsOnSeededPuzzleEnvironment(config)


def _malformed_render_on_seeded_env_factory(config):
    return _MalformedRenderOnSeededPuzzleEnvironment(config)


def _delayed_step_env_factory(config):
    return _DelayedStepPuzzleEnvironment(config)


def _delayed_seeded_step_env_factory(config):
    return _DelayedSeededStepPuzzleEnvironment(config)


class _ExitOnSeededStepPuzzleEnvironment(PuzzleEnvironment):
    def seed(self, seed):
        super().seed(seed)
        self._worker_seed = seed

    def step(self, action):
        if self._worker_seed == 1:
            os._exit(1)
        return super().step(action)


def _exit_on_seeded_step_env_factory(config):
    return _ExitOnSeededStepPuzzleEnvironment(config)


class _CloseTrackingPuzzleEnvironment(PuzzleEnvironment):
    def __init__(self, config, close_marker):
        super().__init__(config)
        self._close_marker = close_marker

    def close(self):
        Path(self._close_marker).write_text("closed", encoding="utf-8")


def _close_tracking_env_factory(config, close_marker):
    return _CloseTrackingPuzzleEnvironment(config, close_marker)


class TestFullPipeline(unittest.TestCase):
    """Integration tests for the full training pipeline."""

    def _create_pipeline(self, max_cycles=2, episodes_per_cycle=5):
        """Helper to create a fully configured TrainingPipeline."""
        config = PipelineConfig(
            task_description="Test navigation task",
            skills=["navigation", "planning"],
            max_cycles=max_cycles,
            episodes_per_cycle=episodes_per_cycle,
            eval_episodes=3,
            episodes_per_env=3,
            initial_difficulty=DifficultyLevel.EASY,
            num_initial_envs=2,
        )
        llm_client = MockLLMClient()
        env_generator = EnvironmentGenerator(llm_client)
        agent = PPOAgent(name="integration_test")
        evaluator = SkillEvaluator()
        curriculum = CurriculumManager()
        reward_engine = RewardEngine()

        return TrainingPipeline(
            config=config,
            env_generator=env_generator,
            agent=agent,
            evaluator=evaluator,
            curriculum_manager=curriculum,
            reward_engine=reward_engine,
            env_factory=_env_factory,
        )

    def test_curriculum_thresholds_match_evaluator_metrics(self):
        pipeline = self._create_pipeline()

        pipeline._setup_curriculum()

        current_stage = pipeline.curriculum.get_current_stage()
        self.assertEqual(
            set(current_stage.min_scores),
            set(pipeline.evaluator.get_metric_names()),
        )
        self.assertEqual(
            set(current_stage.skill_targets),
            set(pipeline.evaluator.get_metric_names()),
        )

    def test_pipeline_with_mock_llm(self):
        """Test full training pipeline with mock LLM."""
        pipeline = self._create_pipeline()
        results = pipeline.run()
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
        from envgen.utils.types import EvaluationResult

        self.assertIsInstance(results[0], EvaluationResult)

    def test_pipeline_checkpoint_save_resume(self):
        """Test checkpoint save and resume preserves state."""
        tmp_dir = tempfile.mkdtemp()
        try:
            # _save_checkpoint takes a directory, not a file path
            pipeline1 = self._create_pipeline(max_cycles=1, episodes_per_cycle=3)
            pipeline1.run()
            checkpoint_dir = pipeline1._save_checkpoint(tmp_dir)

            # The checkpoint file is created inside the directory
            checkpoint_files = [
                f for f in os.listdir(tmp_dir) if f.startswith("checkpoint_cycle")
            ]
            self.assertGreater(len(checkpoint_files), 0)

            checkpoint_path = os.path.join(tmp_dir, checkpoint_files[0])
            with open(checkpoint_path, "r") as f:
                checkpoint = json.load(f)

            self.assertIn("cycle", checkpoint)
            self.assertIn("agent_stats", checkpoint)

        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


class TestParallelEnvironmentIntegration(unittest.TestCase):
    """Integration tests for parallel environments."""

    def test_parallel_env_basic(self):
        """Test parallel environment reset and step."""
        try:
            from envgen.environments.parallel_env import ParallelEnvironment
        except ImportError:
            self.skipTest("ParallelEnvironment not available")

        cfg = EnvironmentConfig(
            name="parallel_test",
            description="Test",
            difficulty=DifficultyLevel.EASY,
            parameters={"grid_size": 5, "num_items": 1},
            target_skills=["navigation"],
            max_steps=10,
            seed=42,
        )

        with ParallelEnvironment(
            env_factory=partial(_env_factory, cfg), num_workers=2, seed=42
        ) as env:
            obs_list = env.reset()
            self.assertEqual(len(obs_list), 2)
            self.assertTrue(all(isinstance(obs, Observation) for obs in obs_list))

            action_list = [Action("move", {"direction": "right"}) for _ in range(2)]
            next_obs, rewards, dones, infos = env.step(action_list)
            self.assertEqual(len(next_obs), 2)
            self.assertEqual(len(rewards), 2)
            self.assertEqual(len(dones), 2)

    def test_step_requires_reset_and_leaves_workers_available(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(
            name="parallel_step_before_reset",
            description="Test",
            parameters={"noise_level": 0},
        )
        env = ParallelEnvironment(
            env_factory=partial(_env_factory, config), num_workers=1
        )
        try:
            with self.assertRaisesRegex(RuntimeError, "must be reset before stepping"):
                env.step([Action("noop")])

            self.assertFalse(env._closed)
            self.assertEqual(len(env.reset()), 1)
            self.assertEqual(env.step([Action("noop")])[1], [-0.01])
        finally:
            env.close()

    def test_num_workers_must_be_positive_integer(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        for num_workers in (0, -1, 1.5, True):
            with self.subTest(num_workers=num_workers):
                with self.assertRaisesRegex(
                    ValueError, "num_workers must be a positive integer"
                ):
                    ParallelEnvironment(
                        env_factory=lambda: None, num_workers=num_workers
                    )

    def test_worker_timeout_must_be_positive_finite_number(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        for worker_timeout in (0, -1, float("inf"), float("nan"), True, "1"):
            with self.subTest(worker_timeout=worker_timeout):
                with self.assertRaisesRegex(
                    ValueError,
                    "worker_timeout must be a positive finite number or None",
                ):
                    ParallelEnvironment(
                        env_factory=lambda: None, worker_timeout=worker_timeout
                    )

    def test_close_handles_partial_initialization(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        env = ParallelEnvironment.__new__(ParallelEnvironment)
        env.close()

    def test_close_continues_after_eof_on_worker_connection(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        class FakeConnection:
            def __init__(self, fail_on_send=False):
                self.fail_on_send = fail_on_send
                self.closed = False

            def send(self, message):
                if self.fail_on_send:
                    raise EOFError

            def close(self):
                self.closed = True

        class FakeProcess:
            def __init__(self):
                self.joined = False

            def join(self, timeout=None):
                self.joined = True

            def is_alive(self):
                return False

            def terminate(self):
                raise AssertionError("a stopped process should not be terminated")

        env = ParallelEnvironment.__new__(ParallelEnvironment)
        env._closed = False
        env._parent_conns = [FakeConnection(fail_on_send=True), FakeConnection()]
        env._processes = [FakeProcess(), FakeProcess()]

        env.close()

        self.assertTrue(all(process.joined for process in env._processes))
        self.assertTrue(all(conn.closed for conn in env._parent_conns))

    def test_close_continues_after_worker_join_error(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        class FakeConnection:
            def __init__(self):
                self.closed = False

            def send(self, message):
                pass

            def close(self):
                self.closed = True

        class FakeProcess:
            def __init__(self, fail_first_join=False):
                self.fail_first_join = fail_first_join
                self.joined = False
                self.alive = True

            def join(self, timeout=None):
                if self.fail_first_join:
                    self.fail_first_join = False
                    raise OSError("worker process handle failed")
                self.joined = True

            def is_alive(self):
                return self.alive

            def terminate(self):
                self.alive = False

        env = ParallelEnvironment.__new__(ParallelEnvironment)
        env._closed = False
        env._parent_conns = [FakeConnection(), FakeConnection()]
        env._processes = [FakeProcess(fail_first_join=True), FakeProcess()]

        with self.assertLogs(
            "envgen.environments.parallel_env", level="WARNING"
        ) as logs:
            env.close()

        self.assertTrue(env._processes[0].joined)
        self.assertTrue(env._processes[1].joined)
        self.assertTrue(all(not process.is_alive() for process in env._processes))
        self.assertTrue(all(conn.closed for conn in env._parent_conns))
        self.assertIn("worker 0 during graceful shutdown", logs.output[0])

    def test_close_continues_after_worker_terminate_error(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        class FakeConnection:
            def send(self, message):
                pass

            def close(self):
                pass

        class FakeProcess:
            def __init__(self, fail_terminate=False):
                self.fail_terminate = fail_terminate
                self.joined = False
                self.alive = True

            def join(self, timeout=None):
                self.joined = True

            def is_alive(self):
                return self.alive

            def terminate(self):
                if self.fail_terminate:
                    raise OSError("worker process handle failed")
                self.alive = False

        env = ParallelEnvironment.__new__(ParallelEnvironment)
        env._closed = False
        env._parent_conns = [FakeConnection(), FakeConnection()]
        env._processes = [FakeProcess(fail_terminate=True), FakeProcess()]

        with self.assertLogs(
            "envgen.environments.parallel_env", level="WARNING"
        ) as logs:
            env.close()

        self.assertTrue(env._processes[0].joined)
        self.assertTrue(env._processes[0].is_alive())
        self.assertTrue(env._processes[1].joined)
        self.assertFalse(env._processes[1].is_alive())
        self.assertIn(
            "Failed to terminate parallel environment worker 0", logs.output[0]
        )

    def test_close_uses_shared_worker_shutdown_timeout(self):
        from unittest.mock import patch

        from envgen.environments import parallel_env

        clock = [0.0]

        class FakeProcess:
            def __init__(self):
                self.join_timeouts = []
                self.alive = True

            def join(self, timeout=None):
                self.join_timeouts.append(timeout)
                if self.alive:
                    clock[0] += timeout or 0

            def is_alive(self):
                return self.alive

            def terminate(self):
                self.alive = False

        env = parallel_env.ParallelEnvironment.__new__(parallel_env.ParallelEnvironment)
        env._closed = False
        env._parent_conns = []
        env._processes = [FakeProcess(), FakeProcess()]

        with patch.object(parallel_env.time, "monotonic", side_effect=lambda: clock[0]):
            env.close()

        self.assertEqual(
            [process.join_timeouts[0] for process in env._processes], [5, 0]
        )
        self.assertTrue(all(not process.is_alive() for process in env._processes))

    def test_worker_timeout_stops_unresponsive_worker(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_timeout_test", description="Test")
        env = ParallelEnvironment(
            env_factory=partial(_delayed_step_env_factory, config),
            num_workers=1,
        )
        try:
            env.reset()
            # Exclude process startup time from this operation-timeout assertion.
            env._worker_timeout = 0.05

            with self.assertRaisesRegex(RuntimeError, "worker 0 timed out during step"):
                env.step([Action("noop")])

            self.assertTrue(env._closed)
            self.assertFalse(env._processes[0].is_alive())
        finally:
            env.close()

    def test_worker_timeout_stops_all_workers(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(
            name="parallel_timeout_peers_test", description="Test"
        )
        env = ParallelEnvironment(
            env_factory=partial(_delayed_seeded_step_env_factory, config),
            num_workers=2,
        )
        try:
            env.reset(seeds=[0, 1])
            # Exclude process startup and reset time from the operation timeout.
            env._worker_timeout = 0.25

            with self.assertRaisesRegex(RuntimeError, "worker 1 timed out during step"):
                env.step([Action("noop"), Action("noop")])

            self.assertTrue(env._closed)
            self.assertTrue(all(not process.is_alive() for process in env._processes))
        finally:
            env.close()

    def test_reset_requires_one_seed_per_worker(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_seed_test", description="Test")
        with ParallelEnvironment(
            env_factory=partial(_env_factory, config), num_workers=2
        ) as env:
            for seeds in ([42], [42, 43, 44]):
                with self.subTest(seeds=seeds):
                    with self.assertRaisesRegex(ValueError, "Expected 2 seeds, got"):
                        env.reset(seeds=seeds)

    def test_worker_initialization_errors_are_reported(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        with ParallelEnvironment(
            env_factory=_failing_env_factory, num_workers=1
        ) as env:
            with self.assertRaisesRegex(RuntimeError, "environment setup failed"):
                env.reset()

    def test_worker_command_errors_are_reported(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_step_error", description="Test")
        with ParallelEnvironment(
            env_factory=partial(_failing_step_env_factory, config), num_workers=1
        ) as env:
            env.reset()
            with self.assertRaisesRegex(RuntimeError, "environment step failed"):
                env.step([Action("noop")])

    def test_completed_workers_are_not_stepped_again(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_done_once", description="Test")
        with ParallelEnvironment(
            env_factory=partial(_done_once_env_factory, config), num_workers=1
        ) as env:
            env.reset(seeds=[0])
            first_result = env.step([Action("noop")])
            self.assertEqual(first_result[2], [True])

            terminal_observation = first_result[0][0]
            first_result[3][0]["step_calls"] = 99
            first_result[3][0]["nested"]["step_numbers"][0] = 99
            next_observations, rewards, dones, infos = env.step(
                [Action("move", {"direction": "right"})]
            )

            self.assertEqual(next_observations, [terminal_observation])
            self.assertEqual(rewards, [0.0])
            self.assertEqual(dones, [True])
            self.assertEqual(infos[0]["step_calls"], 1)
            self.assertEqual(infos[0]["nested"]["step_numbers"], [1])

            infos[0]["nested"]["step_numbers"][0] = 88
            repeated_infos = env.step([Action("noop")])[3]
            self.assertEqual(repeated_infos[0]["nested"]["step_numbers"], [1])

    def test_completed_worker_terminal_observation_is_isolated(self):
        from copy import deepcopy

        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_done_observation", description="Test")
        with ParallelEnvironment(
            env_factory=partial(_done_once_env_factory, config), num_workers=1
        ) as env:
            initial_observations = env.reset(seeds=[0])
            expected_initial_observation = deepcopy(initial_observations[0])
            initial_observations[0].state["position"][0] = 99
            self.assertEqual(env.observations[0], expected_initial_observation)

            first_result = env.step([Action("noop")])
            expected_observation = deepcopy(first_result[0][0])

            first_result[0][0].state["position"][0] = 99
            next_observations = env.step([Action("noop")])[0]
            self.assertEqual(next_observations[0], expected_observation)

            next_observations[0].state["position"][1] = 99
            repeated_observations = env.step([Action("noop")])[0]
            self.assertEqual(repeated_observations[0], expected_observation)

    def test_completed_worker_does_not_block_active_peers(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_done_peer", description="Test")
        with ParallelEnvironment(
            env_factory=partial(_done_once_env_factory, config), num_workers=2
        ) as env:
            env.reset(seeds=[0, 1])
            first_result = env.step([Action("noop"), Action("noop")])
            self.assertEqual(first_result[2], [True, False])

            terminal_observation = first_result[0][0]
            next_observations, rewards, dones, infos = env.step(
                [Action("move", {"direction": "right"}), Action("noop")]
            )

            self.assertEqual(next_observations[0], terminal_observation)
            self.assertEqual(rewards[0], 0.0)
            self.assertEqual(dones, [True, False])
            self.assertEqual(infos[0]["step_calls"], 1)
            self.assertEqual(infos[1]["step_calls"], 2)

    def test_worker_command_error_closes_unsynchronized_workers(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_command_error", description="Test")
        env = ParallelEnvironment(
            env_factory=partial(_fail_on_seeded_step_env_factory, config),
            num_workers=2,
        )
        try:
            env.reset(seeds=[0, 1])

            with self.assertRaisesRegex(RuntimeError, "seeded environment step failed"):
                env.step([Action("noop"), Action("noop")])

            self.assertTrue(env._closed)
            self.assertTrue(all(not process.is_alive() for process in env._processes))
        finally:
            env.close()

    def test_invalid_available_actions_close_workers(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_invalid_actions", description="Test")
        env = ParallelEnvironment(
            env_factory=partial(
                _malformed_available_actions_on_seeded_env_factory, config
            ),
            num_workers=2,
        )
        try:
            env.reset(seeds=[0, 1])

            with self.assertRaisesRegex(
                RuntimeError, "worker 1.*invalid get_available_actions result"
            ):
                env.get_available_actions()

            self.assertTrue(env._closed)
            self.assertTrue(all(not process.is_alive() for process in env._processes))
        finally:
            env.close()

    def test_invalid_render_result_closes_workers(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_invalid_render", description="Test")
        env = ParallelEnvironment(
            env_factory=partial(_malformed_render_on_seeded_env_factory, config),
            num_workers=2,
        )
        try:
            env.reset(seeds=[0, 1])

            with self.assertRaisesRegex(
                RuntimeError, "worker 1.*invalid render result"
            ):
                env.render()

            self.assertTrue(env._closed)
            self.assertTrue(all(not process.is_alive() for process in env._processes))
        finally:
            env.close()

    def test_malformed_step_result_closes_workers_without_updating_cache(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_malformed_step", description="Test")
        env = ParallelEnvironment(
            env_factory=partial(_malformed_on_seeded_step_env_factory, config),
            num_workers=2,
        )
        try:
            env.reset(seeds=[0, 1])
            previous_observations = env.observations

            with self.assertRaisesRegex(
                RuntimeError, "worker 1.*invalid step result"
            ):
                env.step([Action("noop"), Action("noop")])

            self.assertTrue(env._closed)
            self.assertTrue(all(not process.is_alive() for process in env._processes))
            self.assertEqual(env.observations, previous_observations)
        finally:
            env.close()

    def test_malformed_step_field_closes_workers_without_updating_cache(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_malformed_field", description="Test")
        env = ParallelEnvironment(
            env_factory=partial(_malformed_field_on_seeded_step_env_factory, config),
            num_workers=2,
        )
        try:
            env.reset(seeds=[0, 1])
            previous_observations = env.observations

            with self.assertRaisesRegex(
                RuntimeError, "worker 1.*invalid step result"
            ):
                env.step([Action("noop"), Action("noop")])

            self.assertTrue(env._closed)
            self.assertTrue(all(not process.is_alive() for process in env._processes))
            self.assertEqual(env.observations, previous_observations)
        finally:
            env.close()

    def test_non_finite_reward_closes_workers_without_updating_cache(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_non_finite_reward", description="Test")
        env = ParallelEnvironment(
            env_factory=partial(_non_finite_reward_on_seeded_step_env_factory, config),
            num_workers=2,
        )
        try:
            env.reset(seeds=[0, 1])
            previous_observations = env.observations

            with self.assertRaisesRegex(
                RuntimeError, "worker 1.*invalid step result"
            ):
                env.step([Action("noop"), Action("noop")])

            self.assertTrue(env._closed)
            self.assertTrue(all(not process.is_alive() for process in env._processes))
            self.assertEqual(env.observations, previous_observations)
        finally:
            env.close()

    def test_non_copyable_step_observation_closes_workers_without_updating_cache(
        self,
    ):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(
            name="parallel_non_copyable_observation", description="Test"
        )
        env = ParallelEnvironment(
            env_factory=partial(
                _non_copyable_observation_on_seeded_step_env_factory, config
            ),
            num_workers=2,
        )
        try:
            env.reset(seeds=[0, 1])
            previous_observations = env.observations

            with self.assertRaisesRegex(
                RuntimeError, "worker 1.*step result that could not be isolated"
            ):
                env.step([Action("noop"), Action("noop")])

            self.assertTrue(env._closed)
            self.assertTrue(all(not process.is_alive() for process in env._processes))
            self.assertEqual(env.observations, previous_observations)
        finally:
            env.close()

    def test_non_copyable_step_info_closes_workers_without_updating_cache(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(
            name="parallel_non_copyable_info", description="Test"
        )
        env = ParallelEnvironment(
            env_factory=partial(
                _non_copyable_info_on_seeded_step_env_factory, config
            ),
            num_workers=2,
        )
        try:
            env.reset(seeds=[0, 1])
            previous_observations = env.observations

            with self.assertRaisesRegex(
                RuntimeError, "worker 1.*step result that could not be isolated"
            ):
                env.step([Action("noop"), Action("noop")])

            self.assertTrue(env._closed)
            self.assertTrue(all(not process.is_alive() for process in env._processes))
            self.assertEqual(env.observations, previous_observations)
        finally:
            env.close()

    def test_malformed_reset_result_closes_workers_without_updating_cache(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_malformed_reset", description="Test")
        env = ParallelEnvironment(
            env_factory=partial(_malformed_on_seeded_reset_env_factory, config),
            num_workers=2,
        )
        try:
            env.reset(seeds=[0, 0])
            previous_observations = env.observations

            with self.assertRaisesRegex(
                RuntimeError, "worker 1.*invalid reset result"
            ):
                env.reset(seeds=[0, 1])

            self.assertTrue(env._closed)
            self.assertTrue(all(not process.is_alive() for process in env._processes))
            self.assertEqual(env.observations, previous_observations)
        finally:
            env.close()

    def test_non_copyable_reset_observation_closes_workers_without_updating_cache(
        self,
    ):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(
            name="parallel_non_copyable_reset_observation", description="Test"
        )
        env = ParallelEnvironment(
            env_factory=partial(
                _non_copyable_observation_on_seeded_reset_env_factory, config
            ),
            num_workers=2,
        )
        try:
            env.reset(seeds=[0, 0])
            previous_observations = env.observations

            with self.assertRaisesRegex(
                RuntimeError, "worker 1.*reset result that could not be isolated"
            ):
                env.reset(seeds=[0, 1])

            self.assertTrue(env._closed)
            self.assertTrue(all(not process.is_alive() for process in env._processes))
            self.assertEqual(env.observations, previous_observations)
        finally:
            env.close()

    def test_worker_closes_environment_on_shutdown(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_close_test", description="Test")
        with tempfile.TemporaryDirectory() as tmp_dir:
            close_marker = Path(tmp_dir) / "environment-closed"
            with ParallelEnvironment(
                env_factory=partial(_close_tracking_env_factory, config, close_marker),
                num_workers=1,
            ) as env:
                env.reset()

            self.assertTrue(close_marker.exists())
            self.assertEqual(close_marker.read_text(encoding="utf-8"), "closed")

    def test_worker_closes_environment_when_parent_disconnects(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_disconnect_test", description="Test")
        with tempfile.TemporaryDirectory() as tmp_dir:
            close_marker = Path(tmp_dir) / "environment-closed"
            env = ParallelEnvironment(
                env_factory=partial(_close_tracking_env_factory, config, close_marker),
                num_workers=1,
            )
            env.reset()
            process = env._processes[0]
            env._parent_conns[0].close()

            process.join(timeout=5)
            try:
                self.assertFalse(process.is_alive())
                self.assertTrue(close_marker.exists())
                self.assertEqual(close_marker.read_text(encoding="utf-8"), "closed")
            finally:
                env.close()

    def test_environment_initialization_failure_closes_workers(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        env = ParallelEnvironment(env_factory=_failing_env_factory, num_workers=2)
        try:
            with self.assertRaisesRegex(
                RuntimeError, "environment initialization failed: ValueError"
            ):
                env.reset()

            self.assertTrue(env._closed)
            self.assertTrue(all(not process.is_alive() for process in env._processes))
        finally:
            env.close()

    def test_unexpected_worker_exit_closes_parent_pipe(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_exit_test", description="Test")
        with ParallelEnvironment(
            env_factory=partial(_env_factory, config), num_workers=1
        ) as env:
            env.reset()
            process = env._processes[0]
            process.terminate()
            process.join(timeout=5)

            self.assertFalse(process.is_alive())
            try:
                pipe_readable = env._parent_conns[0].poll(1)
            except OSError:
                pipe_readable = True
            self.assertTrue(pipe_readable)
            with self.assertRaisesRegex(
                RuntimeError, "worker 0 exited unexpectedly during reset"
            ):
                env._receive_worker_results("reset")

    def test_reset_after_worker_exit_closes_other_workers(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_reset_exit_test", description="Test")
        with ParallelEnvironment(
            env_factory=partial(_env_factory, config), num_workers=2
        ) as env:
            env.reset()
            process = env._processes[1]
            process.terminate()
            process.join(timeout=5)

            with self.assertRaisesRegex(
                RuntimeError, "worker 1 exited unexpectedly during reset"
            ):
                env.reset()

            self.assertTrue(env._closed)
            self.assertFalse(env._processes[0].is_alive())

    def test_worker_exit_during_result_collection_closes_other_workers(self):
        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_step_exit_test", description="Test")
        with ParallelEnvironment(
            env_factory=partial(_exit_on_seeded_step_env_factory, config),
            num_workers=2,
        ) as env:
            env.reset(seeds=[0, 1])

            with self.assertRaisesRegex(
                RuntimeError, "worker 1 exited unexpectedly during step"
            ):
                env.step([Action("noop"), Action("noop")])

            self.assertTrue(env._closed)
            self.assertFalse(env._processes[0].is_alive())

    def test_partial_worker_startup_failure_cleans_up_started_workers(self):
        from multiprocessing.context import SpawnProcess
        from unittest.mock import patch

        from envgen.environments.parallel_env import ParallelEnvironment

        config = EnvironmentConfig(name="parallel_startup_test", description="Test")
        env = ParallelEnvironment.__new__(ParallelEnvironment)
        env.num_workers = 2
        env._env_factory = partial(_env_factory, config)
        env._closed = False
        env._parent_conns = []
        env._processes = []
        original_start = SpawnProcess.start
        started_processes = []
        start_count = 0

        def fail_second_start(process):
            nonlocal start_count
            start_count += 1
            if start_count == 2:
                raise RuntimeError("simulated worker startup failure")
            original_start(process)
            started_processes.append(process)

        try:
            with patch.object(SpawnProcess, "start", new=fail_second_start):
                with self.assertRaisesRegex(
                    RuntimeError, "simulated worker startup failure"
                ):
                    env._start_workers()

            self.assertEqual(len(started_processes), 1)
            self.assertFalse(started_processes[0].is_alive())
        finally:
            env.close()
            for process in started_processes:
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)


class TestEarlyStoppingIntegration(unittest.TestCase):
    """Integration tests for early stopping."""

    def test_early_stopping_triggers(self):
        """Test that early stopping triggers when performance plateaus."""
        from envgen.utils.early_stopping import EarlyStoppingMonitor

        monitor = EarlyStoppingMonitor(patience=3, metric="reward", mode="max")

        # Simulate plateauing rewards
        for reward in [10.0, 10.0, 10.0, 10.0]:
            should_stop = monitor.step(reward=reward)

        # Should stop after patience cycles without improvement
        self.assertTrue(should_stop)
        self.assertEqual(monitor.no_improve_count, 3)
        self.assertEqual(monitor.best_value, 10.0)

    def test_early_stopping_resets(self):
        """Test that improvement resets the counter."""
        from envgen.utils.early_stopping import EarlyStoppingMonitor

        monitor = EarlyStoppingMonitor(patience=3, metric="reward", mode="max")

        monitor.step(reward=10.0)
        monitor.step(reward=10.0)
        monitor.step(reward=10.0)
        # Not stopped yet (2 without improvement, patience=3)
        self.assertEqual(monitor.no_improve_count, 2)

        # Improvement resets counter
        should_stop = monitor.step(reward=15.0)
        self.assertFalse(should_stop)
        self.assertEqual(monitor.no_improve_count, 0)


class TestHyperparameterSearchIntegration(unittest.TestCase):
    """Integration tests for hyperparameter search."""

    def test_hyperparam_search_runs(self):
        """Test that hyperparameter search completes and returns results."""
        from envgen.benchmark.hyperparam_search import HyperparameterSearch

        param_grid = {
            "learning_rate": [0.05, 0.1],
            "initial_epsilon": [0.3, 0.5],
        }

        search = HyperparameterSearch(
            agent_type="ppo",
            env_type="puzzle",
            param_grid=param_grid,
            episodes=3,
            seed=42,
        )
        results = search.run()
        self.assertGreater(len(results), 0)
        # Should have 2 x 2 = 4 configurations
        self.assertEqual(len(results), 4)


class TestReplayBufferIntegration(unittest.TestCase):
    """Integration tests for replay buffer."""

    def test_replay_buffer_with_training(self):
        """Test replay buffer stores and samples transitions correctly."""
        from envgen.agents.replay_buffer import ReplayBuffer

        buffer = ReplayBuffer(capacity=100)

        # Add transitions
        obs1 = Observation(state={"pos": [0, 0]})
        obs2 = Observation(state={"pos": [0, 1]})
        action = Action("move", {"direction": "right"})

        for i in range(10):
            transition = Transition(
                observation=obs1,
                action=action,
                reward=float(i),
                next_observation=obs2,
                done=False,
            )
            buffer.add(transition)

        self.assertEqual(buffer.size, 10)

        # Sample batch (returns tuple of transitions, indices, weights)
        batch = buffer.sample(batch_size=5)
        transitions, indices, weights = batch
        self.assertEqual(len(transitions), 5)


class TestConfigLoaderIntegration(unittest.TestCase):
    """Integration tests for YAML config loader."""

    def test_config_loader_creates_pipeline(self):
        """Test that config loader creates all pipeline components."""
        from envgen.config.loader import ConfigLoader

        config_path = str(Path(__file__).parent.parent / "configs" / "default.yaml")
        if not os.path.exists(config_path):
            self.skipTest("default.yaml not found")

        loader = ConfigLoader()
        config = loader.load(config_path)

        self.assertIn("task", config)
        self.assertIn("training", config)

        # Test agent creation
        agent = loader.create_agent(config.get("agent", {}))
        self.assertIsNotNone(agent)

        # Test LLM client creation
        llm_client = loader.create_llm_client(config.get("llm", {}))
        self.assertIsNotNone(llm_client)


class TestBenchmarkRunnerIntegration(unittest.TestCase):
    """Integration tests for benchmark runner."""

    def test_multiseed_benchmark_compares_baseline_and_saves_json(self):
        from envgen.benchmark.runner import BenchmarkRunner, RandomBaselineAgent

        runner = BenchmarkRunner(
            agent=PPOAgent(name="benchmark_target"),
            episodes_per_env=1,
            env_types=["puzzle"],
            difficulties=[DifficultyLevel.EASY],
            seed=17,
            num_seeds=2,
            baseline_agent=RandomBaselineAgent(),
        )

        results = runner.run()

        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertEqual(len(result.seeds), 2)
        self.assertEqual(len(result.seed_results), 2)
        self.assertEqual(len(result.baseline_seed_results), 2)
        self.assertEqual(
            result.seeds,
            [seed_result["seed"] for seed_result in result.baseline_seed_results],
        )
        self.assertIsNotNone(result.baseline_metrics)
        self.assertAlmostEqual(
            result.seed_score_std,
            statistics.stdev(
                seed_result["overall_score"] for seed_result in result.seed_results
            ),
        )
        self.assertAlmostEqual(
            result.seed_success_std,
            statistics.stdev(
                seed_result["success_rate"] for seed_result in result.seed_results
            ),
        )
        self.assertIn("overall_score_delta", result.to_dict())

        with tempfile.TemporaryDirectory() as output_dir:
            output_path = Path(output_dir) / "benchmark.json"
            runner.save_results(str(output_path))
            report = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(report["settings"]["num_seeds"], 2)
        self.assertEqual(report["results"][0]["seeds"], result.seeds)
        self.assertEqual(report["results"][0]["seed_score_std"], result.seed_score_std)
        self.assertEqual(report["baseline_agent"]["name"], "random_baseline")

    def test_seeded_benchmark_repeats_identically(self):
        from envgen.benchmark.runner import BenchmarkRunner

        def run_benchmark():
            runner = BenchmarkRunner(
                agent=PPOAgent(name="repeatability_target"),
                episodes_per_env=2,
                env_types=["puzzle"],
                difficulties=[DifficultyLevel.EASY],
                seed=29,
                num_seeds=3,
            )
            result = runner.run()[0]
            return result.seed_results, result.seed_score_std, result.overall_score

        self.assertEqual(run_benchmark(), run_benchmark())

    def test_benchmark_seeds_and_restores_loaded_numpy_and_torch(self):
        try:
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("NumPy and PyTorch are optional benchmark dependencies")

        from envgen.benchmark.runner import BenchmarkRunner

        class RandomSamplingAgent(PPOAgent):
            def __init__(self):
                super().__init__(name="random_sampling")
                self.samples = []

            def run_episode(self, env):
                self.samples.append(
                    (float(np.random.random()), float(torch.rand(1).item()))
                )
                return Episode()

        agent = RandomSamplingAgent()
        runner = BenchmarkRunner(
            agent=agent,
            episodes_per_env=1,
            env_types=["puzzle"],
            difficulties=[DifficultyLevel.EASY],
        )
        np.random.seed(123)
        torch.manual_seed(123)
        expected_next = (float(np.random.random()), float(torch.rand(1).item()))
        np.random.seed(123)
        torch.manual_seed(123)

        runner._run_agent_episodes(agent, "puzzle", DifficultyLevel.EASY, seed=29)
        first_sample = agent.samples[-1]
        self.assertEqual(
            (float(np.random.random()), float(torch.rand(1).item())), expected_next
        )
        runner._run_agent_episodes(agent, "puzzle", DifficultyLevel.EASY, seed=29)

        self.assertEqual(agent.samples[-1], first_sample)

    def test_held_out_suite_excludes_default_puzzle_environment(self):
        from envgen.benchmark.runner import HELD_OUT_ENV_TYPES, BenchmarkRunner

        runner = BenchmarkRunner(agent=PPOAgent(name="held_out_target"), held_out=True)

        self.assertEqual(runner.env_types, HELD_OUT_ENV_TYPES)
        self.assertNotIn("puzzle", runner.env_types)
        with self.assertRaises(ValueError):
            BenchmarkRunner(agent=PPOAgent(name="invalid_seed_target"), num_seeds=0)

    def test_benchmark_result_reports_objective_success_and_variability(self):
        from envgen.benchmark.runner import BenchmarkResult

        observation = Observation(state={"position": [0, 0]})
        successful_episode = Episode()
        successful_episode.add_transition(
            Transition(
                observation=observation,
                action=Action("check_goal"),
                reward=5.0,
                next_observation=observation,
                done=True,
                info={"goal_reached": True},
            )
        )
        failed_episode = Episode()
        failed_episode.add_transition(
            Transition(
                observation=observation,
                action=Action("check_goal"),
                reward=-0.1,
                next_observation=observation,
                done=False,
            )
        )

        result = BenchmarkResult(
            env_type="puzzle",
            difficulty="easy",
            episodes=[successful_episode, failed_episode],
            skill_scores={},
            overall_score=0.5,
        )

        self.assertEqual(result.success_rate, 0.5)
        self.assertGreater(result.std_reward, 0.0)

    def test_benchmark_single_env(self):
        """Test benchmark runner on a single environment."""
        from envgen.benchmark.runner import BenchmarkRunner

        agent = PPOAgent(name="benchmark_integration")
        runner = BenchmarkRunner(
            agent=agent,
            episodes_per_env=3,
            env_types=["puzzle"],
            difficulties=[DifficultyLevel.EASY],
        )
        results = runner.run()
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].env_type, "puzzle")


if __name__ == "__main__":
    unittest.main()
