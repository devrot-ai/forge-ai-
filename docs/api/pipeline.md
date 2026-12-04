# Pipeline API

Reference documentation for training pipelines.

## TrainingPipeline

Main training loop and orchestration.

::: envgen.pipeline.trainer.TrainingPipeline
    options:
      show_source: true
      show_root_heading: true

## MultiAgentPipeline

Train multiple agents with joint or independent episode rollouts.

The built-in `MultiAgentEnvironment` implements `step_agents(actions)` and
`get_agent_observation(agent_index)` for joint interactions and player-specific
outcomes. Standard single-agent environments are also supported; the pipeline
runs a separate episode for each agent so every recorded action is executed.

::: envgen.pipeline.multi_agent_trainer.MultiAgentPipeline
    options:
      show_source: true

## TransferLearningPipeline

Fine-tune pre-trained agents on new environments.

::: envgen.pipeline.transfer_trainer.TransferLearningPipeline
    options:
      show_source: true
