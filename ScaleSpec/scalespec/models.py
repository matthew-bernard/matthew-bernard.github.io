import numpy as np

def mlp_forward_loss(X, y, width=32, seed=42):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(scale=0.1, size=(X.shape[1], width))
    W2 = rng.normal(scale=0.1, size=(width, 1))
    h = np.maximum(0.0, X @ W1)
    return float(np.mean(((h @ W2).ravel() - y) ** 2))

def graphsage_forward_loss(X, y, block_ids, width=32, seed=42):
    X_agg = np.vstack([0.5 * X[i] + 0.5 * np.mean(X[block_ids == block_ids[i]], axis=0) for i in range(len(y))])
    return mlp_forward_loss(X_agg, y, width=width, seed=seed + 1)
