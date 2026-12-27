import numpy as np

def paired_bootstrap_diff(a, b, n_boot=2000, conf=0.95, seed=42):
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, float) - np.asarray(b, float)
    n = len(diff)
    means = np.array([np.mean(diff[rng.integers(0, n, n)]) for _ in range(n_boot)])
    alpha = (1.0 - conf) / 2.0
    return {"mean_diff": float(np.mean(diff)), "ci_low": float(np.quantile(means, alpha)), "ci_high": float(np.quantile(means, 1.0 - alpha))}
