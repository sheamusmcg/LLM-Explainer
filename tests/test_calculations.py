import unittest

import numpy as np
import torch

from components.calculations import format_signed_sum, neuron_calculation
from components.inference import (
    MAX_INPUT_TOKENS,
    _recent_context_inputs,
    _softmax,
    _top_k_sampling,
    _top_p_sampling,
)


class NeuronCalculationTests(unittest.TestCase):
    def test_guided_positive_bias_relu_example(self):
        products, weighted_sum, output = neuron_calculation(
            [1.0, 0.5, -0.3], [0.8, -0.5, 1.2], 0.1, "ReLU"
        )
        np.testing.assert_allclose(products, [0.8, -0.25, -0.36])
        self.assertAlmostEqual(weighted_sum, 0.29)
        self.assertAlmostEqual(output, 0.29)

    def test_guided_negative_bias_relu_and_linear_examples(self):
        _, relu_sum, relu_output = neuron_calculation(
            [1.0, 0.5, -0.3], [0.8, -0.5, 1.2], -1.0, "ReLU"
        )
        _, linear_sum, linear_output = neuron_calculation(
            [1.0, 0.5, -0.3], [0.8, -0.5, 1.2], -1.0, "Linear"
        )
        self.assertAlmostEqual(relu_sum, -0.81)
        self.assertEqual(relu_output, 0.0)
        self.assertAlmostEqual(linear_sum, -0.81)
        self.assertAlmostEqual(linear_output, -0.81)

    def test_worked_sum_uses_readable_signed_operators(self):
        expression = format_signed_sum([0.8, -0.25, -0.36], 0.1)
        self.assertEqual(expression, "0.80 − 0.25 − 0.36 + 0.10")

    def test_generation_keeps_most_recent_context(self):
        class FakeTokenizer:
            def __call__(self, text, return_tensors, truncation):
                values = torch.arange(MAX_INPUT_TOKENS + 5).unsqueeze(0)
                return {"input_ids": values, "attention_mask": torch.ones_like(values)}

        inputs = _recent_context_inputs("ignored", FakeTokenizer())
        self.assertEqual(inputs["input_ids"].shape[1], MAX_INPUT_TOKENS)
        self.assertEqual(int(inputs["input_ids"][0, 0]), 5)
        self.assertEqual(int(inputs["input_ids"][0, -1]), MAX_INPUT_TOKENS + 4)

    def test_sampling_distributions_are_normalized_and_filtered(self):
        logits = torch.tensor([4.0, 3.0, 2.0, 1.0])
        top_k = _top_k_sampling(logits, 2)
        top_p = _top_p_sampling(logits, 0.7)
        self.assertAlmostEqual(float(top_k.sum()), 1.0)
        self.assertEqual(int(torch.count_nonzero(top_k)), 2)
        self.assertAlmostEqual(float(top_p.sum()), 1.0)
        self.assertLess(int(torch.count_nonzero(top_p)), len(logits))

    def test_softmax_is_stable_and_normalized(self):
        probabilities = _softmax(np.array([1000.0, 1001.0, 1002.0]))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertAlmostEqual(float(probabilities.sum()), 1.0)


if __name__ == "__main__":
    unittest.main()
