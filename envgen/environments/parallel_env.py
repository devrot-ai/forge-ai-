"""Parallel environment execution using multiprocessing.

This module provides a wrapper that runs multiple environment instances in
parallel worker processes, similar to Gymnasium's SubprocVecEnv. It collects
observations, actions, and rewards from multiple workers simultaneously,
enabling faster training by parallelizing episode collection.

Usage:
    from envgen.environments.parallel_env import ParallelEnvironment

    # Define make_env at module scope in your application. Because workers use
    # the "spawn" start method, the factory must be picklable; avoid lambdas
    # and nested functions.
    env = ParallelEnvironment(
        env_factory=make_env,
        num_workers=4,
    )
    obs_list = env.reset()
    action_list = [agent.select_action(obs) for obs in obs_list]
    next_obs, rewards, dones, infos = env.step(action_list)
"""

from __future__ import annotations

import logging
import math
import multiprocessing as mp
import random
import sys
import time
from copy import deepcopy
from numbers import Real
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

from envgen.environments.base import Environment, EnvironmentConfig
from envgen.utils.types import Action, Observation

logger = logging.getLogger(__name__)


def _is_finite_real(value: Real) -> bool:
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _worker_pipe(
    parent_conn,
    worker_conn,
    env_factory: Callable[[], Environment],
):
    """Worker process that runs a single environment instance.

    Args:
        parent_conn: Connection to parent process (closed in worker).
        worker_conn: Connection to parent for receiving commands.
        env_factory: Callable that creates a fresh environment instance.
    """
    # Close the parent end in the worker
    parent_conn.close()

    env = None
    initialization_error = None
    try:
        env = env_factory()
    except Exception as exc:
        initialization_error = (
            f"environment initialization failed: {type(exc).__name__}: {exc}"
        )

    try:
        while True:
            try:
                command, data = worker_conn.recv()
            except (EOFError, OSError):
                return

            if command == "close":
                return

            if initialization_error is not None:
                worker_conn.send((False, initialization_error))
                continue

            try:
                if command == "reset":
                    seed = data
                    if seed is not None:
                        env.seed(seed)
                    result = env.reset()
                elif command == "step":
                    result = env.step(data)
                elif command == "get_actions":
                    result = env.get_available_actions()
                elif command == "render":
                    result = env.render()
                else:
                    result = None
                worker_conn.send((True, result))
            except Exception as exc:
                error = f"{command} failed: {type(exc).__name__}: {exc}"
                worker_conn.send((False, error))
    finally:
        try:
            close_env = getattr(env, "close", None)
            if callable(close_env):
                close_env()
        finally:
            worker_conn.close()


class ParallelEnvironment:
    """Runs multiple environment instances in parallel worker processes.

    This wrapper spawns multiple worker processes, each running its own
    environment instance. Actions can be sent to all workers simultaneously,
    and results are collected from all workers. The environment factory must
    be picklable because workers use the ``spawn`` start method.

    Attributes:
        num_workers: Number of parallel environment workers.
        env_configs: List of environment configs (one per worker).
    """

    def __init__(
        self,
        env_factory: Callable[[], Environment],
        num_workers: int = 4,
        seed: Optional[int] = None,
        worker_timeout: Optional[float] = None,
    ):
        """Initialize parallel environment workers.

        Args:
            env_factory: Callable that creates a fresh environment instance.
                The same factory is used for all workers.
            num_workers: Number of parallel worker processes.
            seed: Optional base seed for reproducibility.
            worker_timeout: Optional maximum time in seconds to wait for all
                workers to respond to one operation. Defaults to no timeout.
        """
        self._closed = True
        if (
            isinstance(num_workers, bool)
            or not isinstance(num_workers, int)
            or num_workers <= 0
        ):
            raise ValueError("num_workers must be a positive integer")
        if worker_timeout is not None:
            if isinstance(worker_timeout, bool) or not isinstance(
                worker_timeout, (int, float)
            ):
                raise ValueError(
                    "worker_timeout must be a positive finite number or None"
                )
            try:
                is_finite_timeout = math.isfinite(worker_timeout)
            except OverflowError:
                is_finite_timeout = False
            if not is_finite_timeout or worker_timeout <= 0:
                raise ValueError(
                    "worker_timeout must be a positive finite number or None"
                )

        self.num_workers = num_workers
        self._env_factory = env_factory
        self._base_seed = seed
        self._worker_timeout = worker_timeout

        # Track worker state
        self._dones = [False] * num_workers
        self._obs_list: List[Observation] = [None] * num_workers  # type: ignore
        self._last_infos: List[Dict[str, Any]] = [{} for _ in range(num_workers)]
        self._has_reset = False
        self._closed = False

        # Start worker processes
        self._parent_conns = []
        self._processes = []

        self._start_workers()

    def _start_workers(self):
        """Start all worker processes and establish connections."""
        ctx = mp.get_context("spawn")
        try:
            for _ in range(self.num_workers):
                parent_conn, worker_conn = ctx.Pipe(duplex=True)
                try:
                    proc = ctx.Process(
                        target=_worker_pipe,
                        args=(parent_conn, worker_conn, self._env_factory),
                        daemon=True,
                    )
                    proc.start()
                except BaseException:
                    parent_conn.close()
                    worker_conn.close()
                    raise

                self._parent_conns.append(parent_conn)
                self._processes.append(proc)
                worker_conn.close()
        except BaseException:
            self.close()
            raise

    def _receive_worker_results(
        self, operation: str, worker_indices: Optional[List[int]] = None
    ) -> List[Any]:
        """Collect worker replies and raise after draining all pending results."""
        results = []
        errors = []
        if worker_indices is None:
            worker_indices = list(range(self.num_workers))
        deadline = (
            time.monotonic() + self._worker_timeout
            if self._worker_timeout is not None
            else None
        )
        for worker_index in worker_indices:
            parent_conn = self._parent_conns[worker_index]
            try:
                if deadline is not None:
                    remaining = max(0.0, deadline - time.monotonic())
                    if not parent_conn.poll(remaining):
                        results.append(None)
                        errors.append(
                            RuntimeError(
                                f"Parallel environment worker {worker_index} timed "
                                f"out during {operation}"
                            )
                        )
                        continue
                response = parent_conn.recv()
                if (
                    not isinstance(response, tuple)
                    or len(response) != 2
                    or not isinstance(response[0], bool)
                ):
                    raise RuntimeError("worker returned an invalid response")
                succeeded, result = response
                if not succeeded:
                    raise RuntimeError(result)
                results.append(result)
            except (EOFError, OSError) as exc:
                results.append(None)
                errors.append(
                    RuntimeError(
                        f"Parallel environment worker {worker_index} exited "
                        f"unexpectedly during {operation}"
                    )
                )
                errors[-1].__cause__ = exc
            except RuntimeError as exc:
                results.append(None)
                errors.append(
                    RuntimeError(
                        f"Parallel environment worker {worker_index} failed "
                        f"during {operation}: {exc}"
                    )
                )

        if errors:
            self.close()
            raise errors[0]
        return results

    def _send_command(
        self,
        worker_index: int,
        command: str,
        data: Any,
        operation: Optional[str] = None,
    ) -> None:
        """Send a command, closing the wrapper if dispatch leaves it unsynchronized."""
        try:
            self._parent_conns[worker_index].send((command, data))
        except (EOFError, OSError) as exc:
            self.close()
            operation = operation or command
            raise RuntimeError(
                f"Parallel environment worker {worker_index} exited "
                f"unexpectedly during {operation}"
            ) from exc
        except Exception:
            self.close()
            raise

    def reset(self, seeds: Optional[List[int]] = None) -> List[Observation]:
        """Reset all parallel environments.

        Args:
            seeds: Optional list of seeds, one per worker. If None, uses
                base seed incremented per worker.

        Returns:
            List of initial observations, one per worker.
        """
        if self._closed:
            raise RuntimeError("ParallelEnvironment is closed")

        if seeds is None:
            if self._base_seed is not None:
                seeds = [self._base_seed + i for i in range(self.num_workers)]
            else:
                seeds = [None] * self.num_workers
        elif len(seeds) != self.num_workers:
            raise ValueError(f"Expected {self.num_workers} seeds, got {len(seeds)}")

        # Send reset commands to all workers
        for worker_index, seed in enumerate(seeds):
            self._send_command(worker_index, "reset", seed)

        observations = self._receive_worker_results("reset")
        for worker_index, observation in enumerate(observations):
            if not isinstance(observation, Observation):
                self.close()
                raise RuntimeError(
                    f"Parallel environment worker {worker_index} returned an invalid "
                    "reset result; expected an Observation"
                )

        cached_observations = []
        returned_observations = []
        for worker_index, observation in enumerate(observations):
            try:
                cached_observations.append(deepcopy(observation))
                returned_observations.append(deepcopy(observation))
            except Exception as exc:
                self.close()
                raise RuntimeError(
                    f"Parallel environment worker {worker_index} returned a reset "
                    "result that could not be isolated"
                ) from exc

        self._obs_list = cached_observations

        self._dones = [False] * self.num_workers
        self._last_infos = [{} for _ in range(self.num_workers)]
        self._has_reset = True
        return returned_observations

    def step(
        self, actions: List[Action]
    ) -> Tuple[List[Observation], List[float], List[bool], List[Dict[str, Any]]]:
        """Execute actions in all parallel environments.

        Args:
            actions: List of actions, one per worker environment.

        Returns:
            Tuple of (observations, rewards, dones, infos), each a list
            with one entry per worker.
        """
        if self._closed:
            raise RuntimeError("ParallelEnvironment is closed")
        if not self._has_reset:
            raise RuntimeError("ParallelEnvironment must be reset before stepping")

        if len(actions) != self.num_workers:
            raise ValueError(f"Expected {self.num_workers} actions, got {len(actions)}")

        active_worker_indices = []
        for i, action in enumerate(actions):
            if not self._dones[i]:
                self._send_command(i, "step", action)
                active_worker_indices.append(i)

        results = self._receive_worker_results("step", active_worker_indices)
        active_results = dict(zip(active_worker_indices, results))
        for worker_index, result in active_results.items():
            if (
                not isinstance(result, tuple)
                or len(result) != 4
                or not isinstance(result[0], Observation)
                or isinstance(result[1], bool)
                or not isinstance(result[1], Real)
                or not _is_finite_real(result[1])
                or not isinstance(result[2], bool)
                or not isinstance(result[3], dict)
            ):
                self.close()
                raise RuntimeError(
                    f"Parallel environment worker {worker_index} returned an invalid "
                    "step result; expected an Observation, finite numeric reward, boolean "
                    "done flag, and info dictionary"
                )

        obs_list = []
        reward_list = []
        done_list = []
        info_list = []
        next_observations = self._obs_list.copy()
        next_infos = self._last_infos.copy()
        next_dones = self._dones.copy()

        for i in range(self.num_workers):
            if self._dones[i]:
                try:
                    obs = deepcopy(self._obs_list[i])
                    info = deepcopy(self._last_infos[i])
                except Exception as exc:
                    self.close()
                    raise RuntimeError(
                        f"Parallel environment worker {i} could not isolate its "
                        "cached terminal result"
                    ) from exc
                reward = 0.0
                done = True
            else:
                obs, reward, done, info = active_results[i]
                try:
                    next_observations[i] = deepcopy(obs)
                    next_infos[i] = deepcopy(info)
                except Exception as exc:
                    self.close()
                    raise RuntimeError(
                        f"Parallel environment worker {i} returned a step result "
                        "that could not be isolated"
                    ) from exc
                next_dones[i] = done
            obs_list.append(obs)
            reward_list.append(reward)
            done_list.append(done)
            info_list.append(info)

        self._obs_list = next_observations
        self._last_infos = next_infos
        self._dones = next_dones

        return obs_list, reward_list, done_list, info_list

    def get_available_actions(self) -> List[List[Action]]:
        """Get available actions for all parallel environments.

        Returns:
            List of action lists, one per worker.
        """
        if self._closed:
            raise RuntimeError("ParallelEnvironment is closed")

        for worker_index in range(self.num_workers):
            self._send_command(
                worker_index, "get_actions", None, operation="get_available_actions"
            )

        results = self._receive_worker_results("get_available_actions")
        for worker_index, actions in enumerate(results):
            if not isinstance(actions, list) or any(
                not isinstance(action, Action) for action in actions
            ):
                self.close()
                raise RuntimeError(
                    f"Parallel environment worker {worker_index} returned an invalid "
                    "get_available_actions result; expected a list of Actions"
                )

        return results

    def render(self) -> List[str]:
        """Render all parallel environments.

        Returns:
            List of rendered strings, one per worker.
        """
        if self._closed:
            raise RuntimeError("ParallelEnvironment is closed")

        for worker_index in range(self.num_workers):
            self._send_command(worker_index, "render", None)

        results = self._receive_worker_results("render")
        for worker_index, result in enumerate(results):
            if not isinstance(result, str):
                self.close()
                raise RuntimeError(
                    f"Parallel environment worker {worker_index} returned an invalid "
                    "render result; expected a string"
                )

        return results

    @property
    def dones(self) -> List[bool]:
        """Current done status for each worker."""
        return self._dones.copy()

    @property
    def observations(self) -> List[Observation]:
        """Current observations for each worker."""
        return deepcopy(self._obs_list)

    def close(self):
        """Close all worker processes and connections."""
        if getattr(self, "_closed", True):
            return

        self._closed = True
        for parent_conn in self._parent_conns:
            try:
                parent_conn.send(("close", None))
            except (EOFError, OSError):
                continue

        shutdown_deadline = time.monotonic() + 5
        for worker_index, proc in enumerate(self._processes):
            try:
                proc.join(timeout=max(0, shutdown_deadline - time.monotonic()))
            except Exception:
                logger.warning(
                    "Failed to join parallel environment worker %s during graceful shutdown",
                    worker_index,
                    exc_info=True,
                )
                continue

        processes_to_join = []
        for worker_index, proc in enumerate(self._processes):
            try:
                is_alive = proc.is_alive()
            except Exception:
                logger.warning(
                    "Could not check whether parallel environment worker %s is alive",
                    worker_index,
                    exc_info=True,
                )
                is_alive = True
            if is_alive:
                try:
                    proc.terminate()
                except Exception:
                    logger.warning(
                        "Failed to terminate parallel environment worker %s",
                        worker_index,
                        exc_info=True,
                    )
                processes_to_join.append((worker_index, proc))

        termination_deadline = time.monotonic() + 5
        for worker_index, proc in processes_to_join:
            try:
                proc.join(timeout=max(0, termination_deadline - time.monotonic()))
            except Exception:
                logger.warning(
                    "Failed to join parallel environment worker %s after termination",
                    worker_index,
                    exc_info=True,
                )
                continue

        for conn in self._parent_conns:
            try:
                conn.close()
            except OSError:
                continue

    def __del__(self):
        """Ensure workers are cleaned up."""
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
