"""Small, testable calculations used by teaching pages."""


def neuron_calculation(inputs, weights, bias, activation):
    """Return per-input products, weighted sum, and activated output."""
    if len(inputs) != len(weights):
        raise ValueError("inputs and weights must have the same length")
    products = [x * w for x, w in zip(inputs, weights)]
    weighted_sum = sum(products) + bias
    output = max(0.0, weighted_sum) if activation == "ReLU" else weighted_sum
    return products, weighted_sum, output


def format_signed_sum(terms, bias):
    """Format a sum with readable plus/minus operators for beginner examples."""
    values = [*terms, bias]
    formatted = []
    for index, value in enumerate(values):
        magnitude = abs(value)
        if index == 0:
            formatted.append(f"− {magnitude:.2f}" if value < 0 else f"{magnitude:.2f}")
        else:
            operator = "−" if value < 0 else "+"
            formatted.append(f"{operator} {magnitude:.2f}")
    return " ".join(formatted)
