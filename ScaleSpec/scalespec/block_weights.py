import numpy as np

def block_weighted_estimator(values: np.ndarray, block_ids: np.ndarray, weights=None) -> float:
    blocks = np.unique(block_ids)
    mu_b = np.array([np.mean(values[block_ids == b]) for b in blocks])
    pi_b = np.array([np.sum(block_ids == b) / len(values) for b in blocks]) if weights is None else np.asarray(weights, float) / np.sum(weights)
    return float(np.sum(pi_b * mu_b))
