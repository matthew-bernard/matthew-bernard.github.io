from math import comb
import numpy as np
from .states import enumerate_balanced_words, state_to_index_map

def summarize_vector(arr):
    a = np.asarray(arr, dtype=float)
    return {"mean": float(np.mean(a)), "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, "min": float(np.min(a)), "max": float(np.max(a))}

def empirical_stationary_check(n: int, T: int = 15000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    states = enumerate_balanced_words(n)
    idx_map = state_to_index_map(states)
    m = comb(2 * n, n)
    counts = np.zeros(m, dtype=np.int64)
    w = [0] * n + [1] * n
    rng.shuffle(w)
    for _ in range(T):
        first = w.pop(0)
        w.insert(int(rng.integers(0, 2 * n)), first)
        counts[idx_map[tuple(w)]] += 1
    pi_hat = counts / T
    pi_true = np.full(m, 1.0 / m, dtype=np.float64)
    return {
        "n": n, "num_states": m, "uniform_prob": 1.0 / m,
        "tv_distance": float(0.5 * np.sum(np.abs(pi_hat - pi_true))),
        "max_abs_error": float(np.max(np.abs(pi_hat - pi_true))),
        "chi2_stat": float(T * np.sum((pi_hat - pi_true) ** 2 / pi_true)),
    }
