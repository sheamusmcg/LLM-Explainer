"""Small, testable calculations used by teaching pages."""


def neuron_calculation(inputs, weights, bias, activation):
    """Return per-input products, weighted sum, and activated output."""
    if len(inputs) != len(weights):
        raise ValueError("inputs and weights must have the same length")
    products = [x * w for x, w in zip(inputs, weights)]
    weighted_sum = sum(products) + bias
    output = max(0.0, weighted_sum) if activation == "ReLU" else weighted_sum
    return products, weighted_sum, output
