import unittest
from unittest.mock import Mock

from envgen.environments.base import EnvironmentConfig
from envgen.environments.multi_agent_env import MultiAgentEnvironment
from envgen.pipeline.multi_agent_trainer import MultiAgentPipeline
from envgen.utils.types import Action, Observation


class TestMultiAgentEnvironment(unittest.TestCase):
    def test_joint_step_applies_both_actions_and_returns_player_observations(self):
        env = MultiAgentEnvironment(
            EnvironmentConfig(
                name="joint_test",
                description="Test simultaneous multi-agent actions",
                parameters={
                    "grid_width": 4,
                    "grid_height": 4,
                    "num_items": 2,
                    "target_count": 2,
                },
            )
        )
        env.reset()
        env.agent_pos = (0, 0)
        env.opponent_pos = (3, 3)
        env.items = [(0, 0), (3, 3)]

        observations, rewards, done, infos = env.step_agents(
            [Action("collect"), Action("collect")]
        )

        self.assertTrue(done)
        self.assertEqual([env.agent_inventory, env.opponent_inventory], [1, 1])
        self.assertEqual([obs.state["own_inventory"] for obs in observations], [1, 1])
        self.assertEqual(observations[0].state["own_position"], [0, 0])
        self.assertEqual(observations[1].state["own_position"], [3, 3])
        self.assertEqual([info["result"] for info in infos], ["draw", "draw"])
        self.assertEqual(rewards, [1.95, 1.95])

    def test_single_step_ignores_actions_after_step_limit(self):
        env = MultiAgentEnvironment(
            EnvironmentConfig(
                name="terminal_multi_agent",
                description="Test terminal multi-agent steps",
                max_steps=1,
                seed=1,
            )
        )
        env.reset()
        _, _, done, _ = env.step(Action("noop"))
        self.assertTrue(done)
        terminal_state = (
            env.current_step,
            env.agent_pos,
            env.opponent_pos,
            env.agent_inventory,
            env.opponent_inventory,
            env.items.copy(),
        )

        _, reward, done, info = env.step(Action("move", {"direction": "right"}))

        self.assertTrue(done)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info, {})
        self.assertEqual(
            (
                env.current_step,
                env.agent_pos,
                env.opponent_pos,
                env.agent_inventory,
                env.opponent_inventory,
                env.items,
            ),
            terminal_state,
        )

    def test_joint_step_ignores_actions_after_step_limit(self):
        env = MultiAgentEnvironment(
            EnvironmentConfig(
                name="terminal_joint_multi_agent",
                description="Test terminal joint multi-agent steps",
                max_steps=1,
                seed=1,
            )
        )
        env.reset()
        _, _, done, _ = env.step_agents([Action("noop"), Action("noop")])
        self.assertTrue(done)
        terminal_state = (
            env.current_step,
            env.agent_pos,
            env.opponent_pos,
            env.agent_inventory,
            env.opponent_inventory,
            env.items.copy(),
        )

        observations, rewards, done, infos = env.step_agents(
            [Action("move", {"direction": "right"}), Action("noop")]
        )

        self.assertTrue(done)
        self.assertEqual(len(observations), 2)
        self.assertEqual(rewards, [0.0, 0.0])
        self.assertEqual(infos, [{}, {}])
        self.assertEqual(
            (
                env.current_step,
                env.agent_pos,
                env.opponent_pos,
                env.agent_inventory,
                env.opponent_inventory,
                env.items,
            ),
            terminal_state,
        )

    def test_cooperative_mode_shares_joint_rewards(self):
        env = MultiAgentEnvironment(
            EnvironmentConfig(
                name="cooperative_test",
                description="Test shared rewards",
                parameters={
                    "grid_width": 4,
                    "grid_height": 4,
                    "num_items": 2,
                    "target_count": 2,
                },
            )
        )
        env.reset()
        env.cooperation_mode = True
        env.agent_pos = (0, 0)
        env.opponent_pos = (3, 3)
        env.items = [(0, 0), (2, 2)]

        _, rewards, done, _ = env.step_agents([Action("collect"), Action("noop")])

        self.assertEqual(rewards, [1.9, 1.9])
        self.assertFalse(done)

    def test_joint_step_requires_an_action_per_player(self):
        env = MultiAgentEnvironment(
            EnvironmentConfig(name="joint_test", description="Test action count")
        )

        with self.assertRaisesRegex(ValueError, "Expected actions for 2 players"):
            env.step_agents([Action("noop")])

    def test_simultaneous_contested_collection_does_not_favor_player_order(self):
        env = MultiAgentEnvironment(
            EnvironmentConfig(
                name="contested_collection",
                description="Test simultaneous attempts to collect one item",
                parameters={"grid_width": 4, "grid_height": 4, "num_items": 1},
            )
        )
        env.reset()
        env.agent_pos = env.opponent_pos = (1, 1)
        env.items = [(1, 1)]

        _, _, done, infos = env.step_agents([Action("collect"), Action("collect")])

        self.assertFalse(done)
        self.assertEqual([env.agent_inventory, env.opponent_inventory], [0, 0])
        self.assertEqual(env.items, [(1, 1)])
        self.assertEqual([info["collected"] for info in infos], [False, False])
        self.assertEqual([info["contested"] for info in infos], [True, True])

    def test_invalid_grid_and_item_configurations_fail_fast(self):
        invalid_configurations = [
            ({"grid_width": 0}, "grid_width must be a positive integer"),
            (
                {
                    "grid_width": 1,
                    "grid_height": 2,
                    "num_items": 1,
                    "target_count": 1,
                },
                "at least 3 cells",
            ),
            ({"num_items": -1}, "num_items must be non-negative"),
            ({"num_items": 2.5}, "num_items must be an integer"),
            (
                {"num_items": 2, "target_count": 3},
                "target_count must be between 1 and num_items",
            ),
        ]

        for parameters, message in invalid_configurations:
            with self.subTest(parameters=parameters):
                with self.assertRaisesRegex(ValueError, message):
                    MultiAgentEnvironment(
                        EnvironmentConfig(
                            name="invalid_config",
                            description="Reject impossible grid configuration",
                            parameters=parameters,
                        )
                    )

    def test_default_target_is_capped_by_custom_item_count(self):
        env = MultiAgentEnvironment(
            EnvironmentConfig(
                name="custom_items",
                description="Use a reachable default target",
                parameters={"num_items": 2},
            )
        )

        self.assertEqual(env.target_count, 2)

    def test_joint_moves_are_resolved_without_order_dependent_collisions(self):
        env = MultiAgentEnvironment(
            EnvironmentConfig(
                name="joint_test",
                description="Test simultaneous movement",
                parameters={"grid_width": 4, "grid_height": 4},
            )
        )
        env.reset()
        env.agent_pos = (0, 0)
        env.opponent_pos = (1, 0)

        observations, rewards, _, infos = env.step_agents(
            [
                Action("move", {"direction": "right"}),
                Action("move", {"direction": "down"}),
            ]
        )

        self.assertEqual(observations[0].state["own_position"], [1, 0])
        self.assertEqual(observations[1].state["own_position"], [1, 1])
        self.assertEqual(rewards, [-0.05, -0.05])
        self.assertNotIn("collision", infos[0])
        self.assertNotIn("collision", infos[1])

    def test_cooperative_completion_survives_step_limit(self):
        env = MultiAgentEnvironment(
            EnvironmentConfig(
                name="cooperative_test",
                description="Test cooperative terminal result",
                parameters={
                    "grid_width": 4,
                    "grid_height": 4,
                    "num_items": 2,
                    "target_count": 1,
                },
                max_steps=1,
            )
        )
        env.reset()
        env.cooperation_mode = True
        env.agent_pos = (0, 0)
        env.opponent_pos = (3, 3)
        env.items = [(0, 0), (2, 2)]

        _, _, done, infos = env.step_agents([Action("collect"), Action("noop")])

        self.assertTrue(done)
        self.assertEqual(env.winner, "team")
        self.assertEqual([info["result"] for info in infos], ["complete", "complete"])

    def test_single_agent_step_stops_at_configured_step_limit(self):
        env = MultiAgentEnvironment(
            EnvironmentConfig(
                name="single_step_limit",
                description="Test standard step limit boundary",
                max_steps=1,
                parameters={"num_items": 2, "target_count": 2},
            )
        )
        env.reset()

        _, _, done, _ = env.step(Action("noop"))

        self.assertTrue(done)
        self.assertEqual(env.step_count, 1)


class TestMultiAgentPipeline(unittest.TestCase):
    def test_collect_episode_records_joint_actions_and_agent_specific_results(self):
        observations = [
            Observation(state={"player": 0}),
            Observation(state={"player": 1}),
        ]
        actions = [Action("move", {"direction": "left"}), Action("collect")]

        class JointEnvironment:
            def reset(self):
                return observations[0]

            def get_agent_observation(self, agent_index):
                return observations[agent_index]

            def get_available_actions(self):
                return actions

            def step_agents(self, selected_actions):
                self.selected_actions = selected_actions
                return observations, [2.0, -1.0], True, [{}, {}]

        environment = JointEnvironment()
        agents = [Mock(name="agent-zero"), Mock(name="agent-one")]
        for agent, action in zip(agents, actions):
            agent.select_action.return_value = action

        pipeline = MultiAgentPipeline(
            num_agents=2,
            mode="competitive",
            config={},
            agents=agents,
            env_factory=lambda: environment,
            evaluator=Mock(),
            curriculum_manager=None,
            reward_engine=None,
        )

        transitions = pipeline._collect_episode(environment, max_steps=1)

        self.assertEqual(environment.selected_actions, actions)
        self.assertEqual(transitions[0][0].observation, observations[0])
        self.assertEqual(transitions[1][0].observation, observations[1])
        self.assertEqual([items[0].action for items in transitions], actions)
        self.assertEqual([items[0].reward for items in transitions], [2.0, -1.0])

    def test_single_agent_environment_runs_a_separate_episode_per_agent(self):
        observations = [Observation(state={"step": 0}), Observation(state={"step": 1})]
        actions = [Action("left"), Action("right")]

        class SingleAgentEnvironment:
            def __init__(self):
                self.executed_actions = []

            def reset(self):
                return observations[0]

            def get_available_actions(self):
                return actions

            def step(self, action):
                self.executed_actions.append(action)
                return observations[1], float(len(self.executed_actions)), True, {}

        environment = SingleAgentEnvironment()
        agents = [Mock(), Mock()]
        for agent, action in zip(agents, actions):
            agent.select_action.return_value = action
        pipeline = MultiAgentPipeline(
            num_agents=2,
            mode="competitive",
            config={},
            agents=agents,
            env_factory=Mock(),
            evaluator=Mock(),
            curriculum_manager=None,
            reward_engine=None,
        )

        transitions = pipeline._collect_episode(environment)

        self.assertEqual(environment.executed_actions, actions)
        self.assertEqual([items[0].action for items in transitions], actions)
        self.assertEqual([items[0].reward for items in transitions], [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
