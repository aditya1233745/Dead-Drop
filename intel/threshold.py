"""Choose a probability threshold that minimises validation-set cost."""

def best_threshold(y_true, p, cost_fp=50, cost_fn=30):
    """Return (threshold, details); cost_fp is the cost of a false positive."""
    y = [int(value) for value in y_true]
    prob = [float(value) for value in p]
    if not y or len(y) != len(prob):
        raise ValueError("y_true and p must be non-empty arrays of equal length")
    if any(not 0 <= value <= 1 for value in prob):
        raise ValueError("probabilities must be in [0, 1]")
    candidates = sorted({0.0, 1.0, *prob})
    scored = []
    for threshold in candidates:
        fp = sum(value >= threshold and target == 0 for target, value in zip(y, prob))
        fn = sum(value < threshold and target == 1 for target, value in zip(y, prob))
        scored.append((fp * cost_fp + fn * cost_fn, threshold, fp, fn))
    total, threshold, fp, fn = min(scored)
    return threshold, {"cost": total, "false_positives": fp, "false_negatives": fn,
                       "cost_fp": cost_fp, "cost_fn": cost_fn}
