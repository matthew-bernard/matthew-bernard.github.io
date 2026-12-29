import numpy as np

def simulate_top_to_random(n: int, T: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    w = [0] * n + [1] * n
    rng.shuffle(w)
    f_first, f_half = np.empty(T), np.empty(T)
    for t in range(T):
        first = w.pop(0)
        w.insert(int(rng.integers(0, 2 * n)), first)
        f_first[t], f_half[t] = w.index(1), sum(w[:n])
    return f_first, f_half

def empirical_acf(f: np.ndarray, max_lag: int = 40) -> np.ndarray:
    fb = np.asarray(f, dtype=float) - np.mean(f)
    v = np.mean(fb * fb)
    K = min(max_lag, len(f) - 1)
    return np.zeros(K) if v <= 0 else np.array([np.mean(fb[:-k] * fb[k:]) / v for k in range(1, K + 1)])

def integrated_autocorr_time(f: np.ndarray, max_lag: int = 100) -> float:
    s = 0.0
    for rk in empirical_acf(f, max_lag):
        if rk <= 0:
            break
        s += rk
    return float(1.0 + 2.0 * s)

def effective_sample_size(f: np.ndarray, max_lag: int = 100) -> float:
    return float(len(f) / integrated_autocorr_time(f, max_lag))
