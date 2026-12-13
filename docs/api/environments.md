# Environments API

Reference documentation for all environment implementations.

## Environment Base Class

::: envgen.environments.base.Environment
    options:
      show_source: true
      show_root_heading: true

## PuzzleEnvironment

Grid-world navigation with items and goals.

::: envgen.environments.puzzle_env.PuzzleEnvironment
    options:
      show_source: true

## MazeEnvironment

Procedural maze navigation.

::: envgen.environments.maze_env.MazeEnvironment
    options:
      show_source: true

## ResourceEnvironment

Resource management under constraints.

::: envgen.environments.resource_env.ResourceEnvironment
    options:
      show_source: true

## TextTaskEnvironment

Text-based reasoning puzzles.

::: envgen.environments.text_env.TextTaskEnvironment
    options:
      show_source: true

## CartPoleEnvironment

Classic CartPole balancing.

::: envgen.environments.cartpole_env.CartPoleEnvironment
    options:
      show_source: true

## MultiAgentEnvironment

Multi-agent competitive/cooperative grid.

::: envgen.environments.multi_agent_env.MultiAgentEnvironment
    options:
      show_source: true

## GymnasiumEnvironment

Gymnasium compatibility wrapper.

::: envgen.environments.gymnasium_wrapper.GymnasiumEnvironment
    options:
      show_source: true

## ParallelEnvironment

Parallel environment execution with multiprocessing.

Call `reset()` before `step()`; stepping before the first reset raises `RuntimeError`
without shutting down the worker pool.

Workers that return `done=True` are not stepped again until the next reset.
Subsequent vector steps return the cached terminal observation, zero reward,
`done=True`, and the terminal step's info for those workers.

`worker_timeout` optionally limits how long the wrapper waits for all workers to
reply to an operation. It defaults to `None` (no timeout); when a timeout is
reached, the wrapper shuts down the worker pool and raises `RuntimeError`.
Because workers use the `spawn` start method, `env_factory` must be picklable.

::: envgen.environments.parallel_env.ParallelEnvironment
    options:
      show_source: true

## EnvironmentRegistry

Save and load environment configurations.

::: envgen.environments.registry.EnvironmentRegistry
    options:
      show_source: true
