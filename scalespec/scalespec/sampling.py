import numpy as np

def sample_minibatch(X: np.ndarray, y: np.ndarray, batch_size: int, strategy: str = "uniform", block_ids=None, rng=None, markov_block=None):
    rng = rng or np.random.default_rng(42)
    N = len(y)
    if strategy == "uniform" or block_ids is None:
        idx = rng.choice(N, size=min(batch_size, N), replace=False)
    elif strategy == "markov" and markov_block is not None:
        uniq = np.unique(block_ids)
        chosen = uniq[int(markov_block) % len(uniq)]
        pool = np.where(block_ids == chosen)[0]
        idx = rng.choice(pool, size=min(batch_size, len(pool)), replace=len(pool) < batch_size)
    else:
        chosen = rng.choice(np.unique(block_ids))
        pool = np.where(block_ids == chosen)[0]
        idx = rng.choice(pool, size=min(batch_size, len(pool)), replace=len(pool) < batch_size)
    return X[idx], y[idx], idx
