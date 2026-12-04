# EnvGen-LLM

This project teaches AI agents how to learn by having another AI create their training challenges.

**Release status: Alpha (`1.0.0a1`).** The evaluator reports observable task outcomes; its metrics are not validated measures of cognitive skills such as memory or reasoning.

Imagine you want to train a robot to navigate mazes. Normally you would spend days designing those mazes, figuring out how hard they should be, and slowly making them tougher as the robot improves. That is boring and slow.

So instead, we ask a large language model to help create them.

You tell the LLM what you want in plain English. It builds a training environment. An agent practices inside it. We report task-outcome metrics, then the LLM can use those results to create another environment. The loop supports iterative training, but does not guarantee improvement in every run.

It is like having a personal coach who reviews your results and suggests another workout.

## How it works

The whole system runs in a loop with four steps.

**Step one: The LLM creates a challenge.** You say something like "make a maze that tests navigation and memory." The LLM turns that into a real training environment with walls, items, and goals.

**Step two: The agent practices.** The agent explores the environment, tries different actions, gets rewards for good moves and penalties for bad ones, and slowly learns what works.

**Step three: We score observed outcomes.** After training, the evaluator reports movement success, objective progress, collection success, collection completion, and estimated path efficiency. These task-specific metrics are normalized to the range from zero to one.

**Step four: The LLM adapts.** It can use lower outcome scores to choose a different training scenario. The scores indicate what happened in the evaluated episodes, not why the agent behaved that way or whether a cognitive ability improved.

Then we go back to step one. The agent can continue training; improvement is not guaranteed by the loop.

```
LLM creates challenge
       |
       v
Agent practices
       |
       v
We score the agent
       |
       v
LLM uses outcome feedback to create another challenge
       |
       +----> (repeat)
```

## Getting started

Install the project:

```bash
pip install -e .
```

That installs the core package, including YAML config support, and is enough to run training with the built-in mock LLM. No API keys are needed.

Run the default YAML-backed training command:

```bash
python -m envgen train --config configs/default.yaml --cycles 1 --episodes 1

# Repeat supported random streams with a fixed seed
python -m envgen train --config configs/default.yaml --seed 42
```

`--episodes` sets the training episode budget per cycle, distributed across generated environments; evaluation uses the count in the YAML configuration.

For reproducible single-agent CLI runs, set `training.seed` in the YAML file or pass `--seed` to seed Python and installed NumPy/PyTorch generators and the generated environments. External LLM responses and hardware-specific kernels may still vary between runs.

If you want neural network agents or real LLM support, install the extras:

```bash
pip install -e ".[torch, llm]"
```

Run the demo:

```bash
python examples/demo_pipeline.py
```

You will see output like this:

```
Cycle 1/5
  Environment: Simple Grid Puzzle (Easy)
  Training 20 episodes...
  Evaluation results:
    Movement success rate:          0.62
    Objective progress:             0.48
    Collection success rate:        0.55
    Collection completion fraction: 0.38
    Estimated path efficiency:      0.60

Cycle 2/5
  Environment: Medium Grid Puzzle (Medium)
  Training 20 episodes...
  Evaluation results:
    Movement success rate: 0.71
    Objective progress:    0.55
    ...
```

These example values are illustrative; a higher task metric alone does not establish general skill improvement.

To use a real LLM instead of the mock one, just add a flag:

```bash
python examples/demo_pipeline.py --llm openai
python examples/demo_pipeline.py --llm ollama
python examples/demo_pipeline.py --llm anthropic
```

## The big picture

Here are all the moving parts and how they connect:

The LLM is the coach. It creates training challenges based on your description and the agent's performance.

The environment is the gym. It is the actual challenge the agent practices in, like a maze or a puzzle grid.

The agent is the student. It learns by trying actions and getting rewards or penalties.

The evaluator reports five task-outcome metrics after each training round; these are not cognitive-skill assessments.

The reward engine shapes what the agent learns by giving points for good behavior and penalties for bad behavior.

The curriculum manager tracks difficulty and decides when to make things harder or easier.

```
+------------------+
|    LLM           |  Creates challenges
|   (Coach)        |
+--------+---------+
         |
         v
+--------+---------+
|   Environment    |  The actual challenge
|     (Gym)        |
+--------+---------+
         |
         v
+--------+---------+
|     Agent        |  Learns by trying things
|    (Student)     |
+--------+---------+
         |
         v
+--------+---------+     +--------------+
|   Evaluator      |---->|  Reward      |
|    (Teacher)     |     |   Engine     |
+--------+---------+     +--------------+
         |
         v
+--------+---------+
|   Curriculum   |  Decides next difficulty
|    (Tracker)   |
+--------+---------+
         |
         +----> Back to LLM with feedback
```

## Environments

Environments are the training grounds. Think of them as different types of gyms for your agent.

Puzzle: A grid where the agent moves around, collects items, and reaches a goal. It teaches basic navigation and planning.

Maze: A procedurally generated maze the agent must escape. It teaches spatial reasoning and memory.

Resource: The agent collects and manages limited resources to complete tasks. It teaches decision making under constraints.

Text: The agent answers math problems, logic puzzles, and pattern questions. It teaches reasoning and problem solving.

CartPole: A classic physics problem where the agent balances a pole on a moving cart. It teaches timing and continuous control.

Multi-Agent: Two agents on the same grid, either competing or cooperating. It teaches strategy and interaction.

Here is what a puzzle environment looks like:

```
+---+---+---+---+---+
|   | # |   | # |   |    # = wall
+---+---+---+---+---+    @ = agent
| @ |   | # |   | * |    * = item to collect
+---+---+---+---+---+    G = goal
|   | # |   | # |   |
+---+---+---+---+---+
| # |   | * |   | G |
+---+---+---+---+---+

The agent needs to navigate around walls, collect items, and reach the goal.
```

## Agent types

Different agents learn in different ways. Here is what each one does in simple terms.

PPO (Simple): Keeps a table of what worked before. Fast to run, no GPU needed. Good for quick experiments.

PPO-Torch: A neural network that recognizes patterns. This is real deep learning. Use it when you want the agent to generalize beyond what it has seen.

GRPO: Learns from groups of similar situations. Good when you want to compare multiple strategies at once.

GRPO-Torch: Neural network version of GRPO. Combines both ideas.

RNN/LSTM: Maintains a recurrent hidden state across steps. Use it for tasks where earlier observations may matter.

Transformer: Looks at the entire history of what happened all at once. Best for complex tasks with long sequences of events.

Nearest-Neighbor: Asks "what worked in similar situations before?" A simple baseline for comparison.

SB3: Uses proven algorithms from the Stable-Baselines3 library. PPO, SAC, A2C, and DQN are all available.

A simple way to think about it:

PPO is like studying flashcards. You remember what worked last time.

RNN is like remembering a story from start to finish. The order matters.

Transformer is like reading the whole book, then answering questions about any part of it.

Nearest-Neighbor is like saying "last time I saw something like this, I did X and it worked."

## LLM backends

The LLM is the coach that designs training scenarios. You have four options.

Mock: Built-in simulator. No real AI, no API keys. Free and great for testing.

OpenAI: Uses GPT models via the OpenAI API. You pay per use but get powerful environment generation.

Ollama: Runs models on your own computer. Free if you have a good GPU. No data leaves your machine.

Anthropic: Uses Claude models via the Anthropic API. Another paid option with strong reasoning.

## Things you will want to do

Train an agent:

```bash
python -m envgen train --config configs/default.yaml
```

You can control every detail:

```bash
python -m envgen train --config configs/default.yaml \
    --agent ppo_torch \
    --env-type maze \
    --cycles 20 \
    --episodes 50
```

Compare different agents on the same task:

```bash
python examples/agent_comparison.py
```

See which environment is hardest for your agent:

```bash
python examples/multi_env_benchmark.py
```

Test a saved agent without retraining:

```bash
python -m envgen evaluate --checkpoint my_agent.json --episodes 50
```

Watch training progress in your browser:

```bash
python -m envgen train --config configs/default.yaml --log-dir ./logs
python -m envgen dashboard --log-dir ./logs
```

Then open http://localhost:8080 to see charts of how your agent improved.

Find the best settings automatically:

```bash
python -m envgen hyperparam-search --agent ppo_torch --episodes 10
```

Optimize reward weights:

```bash
python -m envgen optimize-rewards --agent ppo_torch --episodes 10
```

## Understanding the scores

When training runs, you will see five task-outcome metrics. They describe the recorded episodes, not validated measures of broader capabilities.

`movement_success_rate`: The fraction of move actions that changed the agent's position.

`objective_progress`: One for a successful episode; otherwise, the observed reduction in remaining items divided by the configured item count (zero when progress cannot be measured).

`collection_success_rate`: Successful collection actions divided by collection attempts (zero when there were no attempts).

`collection_completion_fraction`: Successful collection events divided by the configured item count, capped at one.

`estimated_path_efficiency`: For successful episodes, a rough configured-path-length estimate divided by actual steps, capped at one; it is not a shortest-path calculation.

Each metric ranges from zero to one. The overall score is an uncalibrated average of these metrics and should not be interpreted as a general capability rating.

The `task.skills` values in configuration describe environment-generation objectives for the LLM. They are separate from these evaluator metrics and do not mean the evaluator measures those cognitive skills.

## Configuration

Everything is controlled through a YAML file. The default one is at configs/default.yaml:

```yaml
task:
  description: "Navigate a grid, collect items, reach the goal"
  skills: [navigation, planning, reasoning, memory, efficiency]

training:
  max_cycles: 10
  episodes_per_cycle: 50
  eval_episodes: 20
  initial_difficulty: easy
  num_initial_envs: 5
  save_interval: 5

agent:
  type: ppo
  learning_rate: 0.1
  discount_factor: 0.95
  initial_epsilon: 0.3
  epsilon_min: 0.05
  epsilon_decay: 0.95
  max_experience: 100

environment:
  type: puzzle
  default_grid_size: 5
  default_num_items: 3
  default_num_obstacles: 2

llm:
  client: mock
  model: gpt-4o-mini
```

This example follows the supported `configs/default.yaml` structure: agent parameters are flat under `agent`, and the LLM backend is selected with `llm.client`. Change these keys to configure a run; explicitly supplied CLI flags override them.

Benchmark environment seeds are fixed for a given base seed, environment, and difficulty, and are passed to each environment's random generator. `--seeds` repeats each environment/difficulty pair with additional fixed seeds; the report includes per-seed scores and variability. The runner seeds Python's random module and loaded NumPy/PyTorch generators, and also calls an agent's `set_seed` hook when available. Hardware-specific kernels or custom random sources may still be nondeterministic. `--held-out` selects maze, resource, text, CartPole, and multi-agent environments (excluding the default puzzle environment). Use `--baseline random` to compare against a seeded uniform-random policy on the same environment seeds, and `--output` to save the settings and measurements as JSON.

## Docker

You can run everything inside a container:

```bash
docker compose run --rm train
docker compose up dashboard
```

## Project structure

```
envgen-llm/
envgen/                  Main library
  agents/                AI agents
  environments/          Training scenarios
  llm/                   LLM integrations
  pipeline/              Training loop
  rewards/               Scoring system
  evaluators/            Task-outcome metrics
  curriculum/            Difficulty progression
  benchmark/             Comparison tools
  dashboard/             Web UI
  cli/                   Command-line tools
  config/                YAML loader
  utils/                 Helpers
examples/                Demo scripts
tests/                   Test suite
notebooks/               Jupyter tutorials
docs/                    Documentation site
configs/                 Configuration files
benchmarks/              Performance tests
```

## Learn more

The notebooks are the best way to learn. Open them in Jupyter and run each cell:

notebooks/getting_started.ipynb walks you through the basics step by step.

notebooks/agent_comparison.ipynb compares all agent types side by side.

notebooks/environment_exploration.ipynb lets you try every environment.

notebooks/llm_integration.ipynb shows how to connect real LLM models.

For other resources:

TROUBLESHOOTING.md covers common problems and how to fix them.

CHANGELOG.md lists what changed in each version.

CONTRIBUTING.md explains how to help improve the project.

MIGRATION.md documents how to upgrade between versions.

## License

MIT. Do what you want with this code. See LICENSE for the full text.

## Need help

Check TROUBLESHOOTING.md first. If your issue is not there, open a GitHub issue and we will help.
