"""Tests for the shared observation feature encoder."""

import unittest

import numpy as np

from envgen.utils.observation_features import extract_observation_features
from envgen.utils.types import Observation


class TestObservationFeatures(unittest.TestCase):
    def test_rectangular_grid_features_are_normalized_and_fixed_size(self):
        observation = Observation(
            state={
                "agent_pos": [4, 2],
                "goal_pos": [6, 0],
                "grid_width": 8,
                "grid_height": 4,
                "items_remaining": 3,
                "items_collected": 1,
                "num_items": 4,
                "visited": 8,
                "current_step": 20,
                "max_steps": 40,
            }
        )

        features = extract_observation_features(observation)

        np.testing.assert_array_equal(
            features,
            np.array(
                [0.5, 0.5, 0.75, 0.0, 0.75, 0.25, 0.375, 0.25, 0.5, 0.125],
                dtype=np.float32,
            ),
        )
        self.assertEqual(features.shape, (10,))
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.all((features >= 0.0) & (features <= 1.0)))
