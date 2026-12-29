import numpy as np
from .sampling import sample_minibatch
from .precision import to_bf16_sim
from .markov_chain import simulate_top_to_random

def cast_prec(arr, mode):
    if mode == "fp32":
        return np.asarray(arr, dtype=np.float32).astype(np.float64)
    if mode == "bf16":
        return to_bf16_sim(arr)
    return np.asarray(arr, dtype=np.float64)

def run_optimizer(X, y, method="Adam", lr=0.01, epochs=15, batch_size=32, strategy="uniform", block_ids=None, precision="fp64", seed=42, markov_n=3):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    m = np.zeros(d)
    v = np.zeros(d)
    b1, b2, eps = 0.9, 0.999, 1e-8
    steps_per_ep = max(1, n // batch_size)
    total_steps = epochs * steps_per_ep
    _, f_half = simulate_top_to_random(markov_n, T=total_steps + 1, seed=seed + 101)
    step = 0
    history = []
    for _ in range(epochs):
        for _ in range(steps_per_ep):
            step += 1
            m_blk = int(f_half[step - 1]) if strategy == "markov" else None
            Xb, yb, _ = sample_minibatch(X, y, batch_size, strategy, block_ids, rng, markov_block=m_blk)
            Xb, yb, wc = cast_prec(Xb, precision), cast_prec(yb, precision), cast_prec(w, precision)
            g = cast_prec((Xb.T @ (Xb @ wc - yb)) / len(yb), precision)
            if method == "SGD":
                upd = lr * g
            elif method == "Momentum":
                v = b1 * v + g
                upd = lr * v
            elif method == "RMSProp":
                v = b2 * v + (1 - b2) * (g ** 2)
                upd = lr * g / (np.sqrt(v) + eps)
            elif method == "Adam":
                m = b1 * m + (1 - b1) * g
                v = b2 * v + (1 - b2) * (g ** 2)
                upd = lr * (m / (1 - b1 ** step)) / (np.sqrt(v / (1 - b2 ** step)) + eps)
            elif method == "AdamW":
                m = b1 * m + (1 - b1) * g
                v = b2 * v + (1 - b2) * (g ** 2)
                upd = lr * ((m / (1 - b1 ** step)) / (np.sqrt(v / (1 - b2 ** step)) + eps) + 0.01 * wc)
            else:
                H = (Xb.T @ Xb) / len(yb) + 1e-4 * np.eye(d)
                upd = lr * np.linalg.solve(H, g)
            w = cast_prec(w - upd, precision)
        history.append(float(np.mean((X @ w - y) ** 2)))
    return w, history
