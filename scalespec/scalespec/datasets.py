import numpy as np

def generate_temporal_blocks(n_samples=240, n_features=6, n_blocks=4, seed=42):
    rng = np.random.default_rng(seed)
    block_ids = np.repeat(np.arange(n_blocks), n_samples // n_blocks)
    X = rng.normal(size=(len(block_ids), n_features)) + 0.5 * block_ids[:, None]
    w_true = np.linspace(1.0, -0.5, n_features)
    y = X @ w_true + 0.25 * rng.normal(size=len(block_ids))
    return X, y, block_ids
