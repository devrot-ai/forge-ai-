"""Regression tests for the PyTorch PPO agent."""

import json
import math
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

try:
    import torch

    from envgen.agents.ppo_torch import PPOAgentTorch
except ImportError:
    torch = None
    PPOAgentTorch = None

from envgen.utils.types import Action, Episode, Observation, Transition


class OneStepEnvironment:
    config = Mock()
    config.to_dict.return_value = {}

    def __init__(self):
        self.terminal = False

    def reset(self):
        return Observation(state={})

    def is_terminal(self):
        return self.terminal

    def get_available_actions(self):
        return [Action("left"), Action("right")]

    def step(self, action):
        self.terminal = True
        return Observation(state={}), 1.0, True, {}


@unittest.skipIf(PPOAgentTorch is None, "torch and numpy are required")
class TestPPOAgentTorch(unittest.TestCase):
    def test_run_episode_records_behavior_policy_metadata(self):
        agent = PPOAgentTorch(
            config={"initial_epsilon": 0.0, "hidden_size": 4, "num_layers": 1}
        )

        episode = agent.run_episode(OneStepEnvironment())

        metadata = episode.transitions[0].info["_agent"]
        self.assertIn(metadata["action_index"], (0, 1))
        self.assertTrue(math.isfinite(metadata["behavior_log_prob"]))

    def test_multi_agent_collection_records_behavior_policy_metadata(self):
        from envgen.pipeline.multi_agent_trainer import MultiAgentPipeline

        agent = PPOAgentTorch(
            config={"initial_epsilon": 0.0, "hidden_size": 4, "num_layers": 1}
        )
        trainer = MultiAgentPipeline(
            num_agents=1,
            mode="cooperative",
            config={},
            agents=[agent],
            env_factory=OneStepEnvironment,
            evaluator=None,
            curriculum_manager=None,
            reward_engine=None,
        )

        transitions = trainer._collect_independent_episodes(
            OneStepEnvironment(), max_steps=1
        )

        metadata = transitions[0][0].info["_agent"]
        self.assertIn(metadata["action_index"], (0, 1))
        self.assertTrue(math.isfinite(metadata["behavior_log_prob"]))

    def test_policy_ratio_uses_stored_behavior_probability(self):
        agent = PPOAgentTorch(
            config={
                "initial_epsilon": 0.0,
                "hidden_size": 4,
                "num_layers": 1,
                "ppo_epochs": 1,
            }
        )
        agent.obs_dim = 10
        agent.action_dim = 2
        agent._init_networks(agent.obs_dim, agent.action_dim)
        with torch.no_grad():
            for parameter in agent.policy_net.parameters():
                parameter.zero_()
            for parameter in agent.value_net.parameters():
                parameter.zero_()
        agent.optimizer = Mock()

        episode = Episode()
        for _ in range(32):
            episode.add_transition(
                Transition(
                    observation=Observation(state={}),
                    action=Action("left"),
                    reward=1.0,
                    next_observation=Observation(state={}),
                    done=True,
                    info={
                        "_agent": {
                            "action_index": 0,
                            "behavior_log_prob": math.log(0.25),
                            "epsilon": 0.0,
                        }
                    },
                )
            )

        metrics = agent.train([episode])

        # Current probability is 0.5 and behavior probability was 0.25, so
        # the ratio is 2.0 and PPO clips the positive-advantage objective at 1.2.
        self.assertAlmostEqual(metrics["policy_loss"], -1.2, places=5)
        self.assertEqual(agent.buffer, [])

    def test_gae_bootstraps_truncated_episodes_without_crossing_boundaries(self):
        agent = PPOAgentTorch(
            config={
                "hidden_size": 4,
                "num_layers": 1,
                "ppo_epochs": 1,
                "discount_factor": 0.9,
                "gae_lambda": 0.8,
            }
        )
        agent.obs_dim = 10
        agent.action_dim = 2
        agent._init_networks(agent.obs_dim, agent.action_dim)

        class ConstantValueNetwork(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.value = torch.nn.Parameter(torch.tensor(1.0))

            def forward(self, observations):
                return self.value.expand(observations.shape[0], 1)

        agent.value_net = ConstantValueNetwork()
        agent.optimizer = Mock()
        episodes = []
        reward_sequences = [[0.0] * 16, [1.0] * 16]
        for episode_index, rewards in enumerate(reward_sequences):
            episode = Episode()
            for index, reward in enumerate(rewards):
                is_final_transition = index == len(rewards) - 1
                truncated = is_final_transition and episode_index == 0
                episode.add_transition(
                    Transition(
                        observation=Observation(state={}),
                        action=Action("left"),
                        reward=reward,
                        next_observation=Observation(state={}),
                        done=is_final_transition,
                        info={
                            "_agent": {
                                "action_index": 0,
                                "behavior_log_prob": math.log(0.5),
                            },
                            "truncated": truncated,
                        },
                    )
                )
            episodes.append(episode)

        captured_targets = []
        original_mse_loss = torch.nn.functional.mse_loss

        def capture_target(predictions, targets, *args, **kwargs):
            captured_targets.append(targets.detach().clone())
            return original_mse_loss(predictions, targets, *args, **kwargs)

        with patch("torch.nn.functional.mse_loss", side_effect=capture_target):
            agent.train(episodes)

        expected_advantages = []
        for episode_index, rewards in enumerate(reward_sequences):
            gae = 0.0
            episode_advantages = []
            for index in reversed(range(len(rewards))):
                is_final_transition = index == len(rewards) - 1
                bootstraps = not is_final_transition or episode_index == 0
                reward = rewards[index]
                delta = reward + agent.discount_factor * float(bootstraps) - 1.0
                gae = (
                    delta
                    + agent.discount_factor
                    * agent.gae_lambda
                    * float(not is_final_transition)
                    * gae
                )
                episode_advantages.append(gae)
            expected_advantages.extend(reversed(episode_advantages))

        expected_advantages = torch.tensor(expected_advantages, dtype=torch.float32)
        expected_advantages = (expected_advantages - expected_advantages.mean()) / (
            expected_advantages.std() + 1e-8
        )
        expected_targets = expected_advantages + 1.0

        self.assertEqual(len(captured_targets), 1)
        self.assertTrue(torch.allclose(captured_targets[0], expected_targets))

    @unittest.skipIf(
        torch is None or torch.cuda.is_available(), "requires CPU-only execution"
    )
    def test_amp_training_runs_without_cuda(self):
        agent = PPOAgentTorch(
            config={
                "use_amp": True,
                "hidden_size": 4,
                "num_layers": 1,
                "ppo_epochs": 1,
            }
        )
        agent.obs_dim = 10
        agent.action_dim = 2
        agent._init_networks(agent.obs_dim, agent.action_dim)

        episode = Episode()
        for _ in range(32):
            episode.add_transition(
                Transition(
                    observation=Observation(state={}),
                    action=Action("left"),
                    reward=1.0,
                    next_observation=Observation(state={}),
                    done=True,
                    info={
                        "_agent": {
                            "action_index": 0,
                            "behavior_log_prob": math.log(0.5),
                            "epsilon": 0.0,
                            "action_count": 2,
                        }
                    },
                )
            )

        metrics = agent.train([episode])

        self.assertTrue(math.isfinite(metrics["policy_loss"]))

    def test_checkpoint_restores_model_configuration_and_optimizer(self):
        agent = PPOAgentTorch(
            config={
                "hidden_size": 4,
                "num_layers": 1,
                "learning_rate": 1e-3,
            }
        )
        agent.obs_dim = 10
        agent.action_dim = 2
        agent._init_networks(agent.obs_dim, agent.action_dim)
        loss = sum(parameter.sum() for parameter in agent.policy_net.parameters())
        agent.optimizer.zero_grad()
        loss.backward()
        agent.optimizer.step()

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = os.path.join(directory, "ppo-agent")
            agent.save(checkpoint_path)
            with open(checkpoint_path + ".json", encoding="utf-8") as metadata_file:
                metadata = json.load(metadata_file)

            self.assertNotIn("optimizer_state_dict", metadata)
            self.assertNotIn("scaler_state_dict", metadata)

            restored_agent = PPOAgentTorch()
            restored_agent.load(checkpoint_path)

        self.assertEqual(restored_agent.hidden_size, 4)
        self.assertEqual(restored_agent.num_layers, 1)
        self.assertEqual(restored_agent.learning_rate, 1e-3)
        self.assertEqual(restored_agent.agent_id, agent.agent_id)
        self.assertEqual(
            len(restored_agent.optimizer.state), len(agent.optimizer.state)
        )


if __name__ == "__main__":
    unittest.main()
