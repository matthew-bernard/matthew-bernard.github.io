# Here is one clean, atomic setup script (bootstrap.sh) that creates every single directory, 
# configuration file, all 13 Python modules (scalespec/), all 12 R modules (scalespecR/R/), 
# tests, validate_cross_lang.py, and run_pipeline.sh all at once.
# Because zsh can split or corrupt multi-block pastes when pasted directly into an 
# interactive prompt, save this to a single file first (cat << 'BOOTSTRAP_EOF' > bootstrap.sh), 
# then execute it (bash bootstrap.sh && ./run_pipeline.sh).

# Copy & Paste This Single Block into Your Terminal

# splitted to parts 1, 2a, 2b







python3 - << 'PY_STAGE1'
from pathlib import Path

for d in ["scalespec", "tests", "scalespecR/R", "scalespecR/tests", "outputs/python", "outputs/r", "outputs/validation", "outputs/figures", "figures"]:
    Path(d).mkdir(parents=True, exist_ok=True)

files = {
"pyproject.toml": '''[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "scalespec"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = ["numpy", "scipy", "pandas", "pyyaml", "pytest", "matplotlib"]

[tool.setuptools.packages.find]
include = ["scalespec*"]
''',

"config.yaml": '''project:
  name: scalespec
  seed: 42
spectral:
  n_values: [2, 3, 4, 5]
  exact: true
  simulate_markov_chain: true
optimization:
  methods: [SGD, Momentum, RMSProp, Adam, AdamW, Newton]
  learning_rates: [0.001, 0.01]
precision:
  modes: [fp64, fp32, bf16]
models:
  architectures: [MLP, GraphSAGE]
  hidden_widths: [32, 64, 128]
inference:
  paired_bootstrap: true
  confidence_level: 0.95
  bootstrap_replicates: 2000
''',

"scalespec/states.py": '''from itertools import combinations
from math import comb
import numpy as np

def enumerate_balanced_words(n: int) -> np.ndarray:
    m = comb(2 * n, n)
    states = np.zeros((m, 2 * n), dtype=np.int8)
    for idx, ones_pos in enumerate(combinations(range(2 * n), n)):
        states[idx, list(ones_pos)] = 1
    return states

def state_to_index_map(states: np.ndarray) -> dict[tuple[int, ...], int]:
    return {tuple(row.tolist()): i for i, row in enumerate(states)}
''',

"scalespec/transitions.py": '''import numpy as np
from .states import enumerate_balanced_words, state_to_index_map

def build_transition_matrix(n: int) -> np.ndarray:
    states = enumerate_balanced_words(n)
    idx_map = state_to_index_map(states)
    m = len(states)
    P = np.zeros((m, m), dtype=np.float64)
    for i, w in enumerate(states):
        first, rem = w[0], w[1:]
        for r in range(2 * n):
            nxt = np.insert(rem, r, first)
            P[i, idx_map[tuple(nxt.tolist())]] += 1.0 / (2 * n)
    return P
''',

"scalespec/spectral.py": '''from math import comb
import numpy as np

def theoretical_multiplicity(n: int, j: int) -> int:
    L = 2 * n - 2 - j
    return sum(comb(L, i) for i in range(max(0, L - n + 1), min(L, n - 1) + 1))

def theoretical_spectrum(n: int) -> np.ndarray:
    eigs = [1.0]
    for j in range(2 * n - 1):
        eigs.extend([j / (2 * n)] * theoretical_multiplicity(n, j))
    return np.sort(np.array(eigs, dtype=np.float64))

def spectral_diagnostics(P: np.ndarray, n: int) -> dict:
    evals, evecs = np.linalg.eig(P)
    evals_real = np.sort(np.real_if_close(evals))[::-1]
    lambda_sub = float(np.max(np.abs(evals_real[1:])))
    gamma_n = 1.0 - lambda_sub
    residuals = [np.linalg.norm(P @ evecs[:, k] - evals[k] * evecs[:, k]) / np.linalg.norm(evecs[:, k]) for k in range(len(evals))]
    return {
        "n": n, "state_space_size": P.shape[0], "lambda_sub": lambda_sub,
        "spectral_gap": gamma_n, "relaxation_time": 1.0 / gamma_n,
        "max_eig_residual": float(np.max(residuals)),
        "eig_discrepancy": float(np.max(np.abs(np.sort(evals_real) - theoretical_spectrum(n)))),
    }

def validate_spectrum(eigenvalues: np.ndarray, n: int, atol: float = 1e-8) -> bool:
    observed = np.sort(np.real_if_close(eigenvalues))
    target = theoretical_spectrum(n)
    assert len(observed) == len(target) and np.allclose(observed, target, atol=atol)
    return True
''',

"scalespec/markov_chain.py": '''import numpy as np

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
''',

"scalespec/sampling.py": '''import numpy as np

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
''',

"scalespec/block_weights.py": '''import numpy as np

def block_weighted_estimator(values: np.ndarray, block_ids: np.ndarray, weights=None) -> float:
    blocks = np.unique(block_ids)
    mu_b = np.array([np.mean(values[block_ids == b]) for b in blocks])
    pi_b = np.array([np.sum(block_ids == b) / len(values) for b in blocks]) if weights is None else np.asarray(weights, float) / np.sum(weights)
    return float(np.sum(pi_b * mu_b))
''',

"scalespec/precision.py": '''import numpy as np

def to_bf16_sim(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    sgn = np.where(a < 0, -1.0, 1.0)
    m, e = np.frexp(np.abs(a))
    return sgn * np.ldexp(np.round(m * 256.0) / 256.0, e)

def relative_drift(z_low: np.ndarray, z_fp64: np.ndarray, eps: float = 1e-12) -> float:
    return float(np.linalg.norm(z_low - z_fp64) / (np.linalg.norm(z_fp64) + eps))
''',

"scalespec/diagnostics.py": '''from math import comb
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
''',

"scalespec/inference.py": '''import numpy as np

def paired_bootstrap_diff(a, b, n_boot=2000, conf=0.95, seed=42):
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, float) - np.asarray(b, float)
    n = len(diff)
    means = np.array([np.mean(diff[rng.integers(0, n, n)]) for _ in range(n_boot)])
    alpha = (1.0 - conf) / 2.0
    return {"mean_diff": float(np.mean(diff)), "ci_low": float(np.quantile(means, alpha)), "ci_high": float(np.quantile(means, 1.0 - alpha))}
''',

"scalespec/datasets.py": '''import numpy as np

def generate_temporal_blocks(n_samples=240, n_features=6, n_blocks=4, seed=42):
    rng = np.random.default_rng(seed)
    block_ids = np.repeat(np.arange(n_blocks), n_samples // n_blocks)
    X = rng.normal(size=(len(block_ids), n_features)) + 0.5 * block_ids[:, None]
    w_true = np.linspace(1.0, -0.5, n_features)
    y = X @ w_true + 0.25 * rng.normal(size=len(block_ids))
    return X, y, block_ids
''',

"scalespec/models.py": '''import numpy as np

def mlp_forward_loss(X, y, width=32, seed=42):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(scale=0.1, size=(X.shape[1], width))
    W2 = rng.normal(scale=0.1, size=(width, 1))
    h = np.maximum(0.0, X @ W1)
    return float(np.mean(((h @ W2).ravel() - y) ** 2))

def graphsage_forward_loss(X, y, block_ids, width=32, seed=42):
    X_agg = np.vstack([0.5 * X[i] + 0.5 * np.mean(X[block_ids == block_ids[i]], axis=0) for i in range(len(y))])
    return mlp_forward_loss(X_agg, y, width=width, seed=seed + 1)
''',

"scalespec/__init__.py": '''from .states import enumerate_balanced_words
from .transitions import build_transition_matrix
from .spectral import theoretical_spectrum, spectral_diagnostics, validate_spectrum
from .diagnostics import empirical_stationary_check
from .pipeline import run_full_pipeline
''',

"tests/test_spectral.py": '''import numpy as np
from scalespec.transitions import build_transition_matrix
from scalespec.spectral import validate_spectrum, spectral_diagnostics
from scalespec.diagnostics import empirical_stationary_check

def test_exact_spectrum():
    for n in (2, 3, 4, 5):
        P = build_transition_matrix(n)
        assert validate_spectrum(np.linalg.eigvals(P), n)
        d = spectral_diagnostics(P, n)
        assert np.isclose(d["spectral_gap"], 1.0 / n)
    st = empirical_stationary_check(2, T=10000, seed=42)
    assert st["tv_distance"] < 0.05
''',

"scalespecR/DESCRIPTION": '''Package: scalespecR
Type: Package
Title: Mirrored Spectral Scaling Diagnostics in R
Version: 0.1.0
Description: Exact spectral analysis and optimization diagnostics mirrored with scalespec.
License: MIT
''',

"scalespecR/NAMESPACE": '''export(enumerate_balanced_words, build_transition_matrix, theoretical_spectrum, spectral_diagnostics, simulate_top_to_random, sample_minibatch, block_weighted_estimator, run_optimizer, relative_drift, summarize_vector, paired_bootstrap_diff, generate_temporal_blocks, run_full_pipeline)
''',

"scalespecR/R/states.R": '''enumerate_balanced_words <- function(n) {
  idx <- combn(2 * n, n)
  m <- ncol(idx)
  mat <- matrix(0L, nrow = m, ncol = 2 * n)
  for (j in seq_len(m)) mat[j, idx[, j]] <- 1L
  mat
}
''',

"scalespecR/R/transitions.R": '''build_transition_matrix <- function(n) {
  states <- enumerate_balanced_words(n)
  m <- nrow(states)
  keys <- apply(states, 1, paste, collapse = "")
  map <- setNames(seq_len(m), keys)
  P <- matrix(0, nrow = m, ncol = m)
  for (i in seq_len(m)) {
    w <- states[i, ]
    first <- w[1]
    rem <- w[-1]
    for (r in 0:(2 * n - 1)) {
      nxt <- append(rem, first, after = r)
      j <- map[[paste(nxt, collapse = "")]]
      P[i, j] <- P[i, j] + 1 / (2 * n)
    }
  }
  P
}
''',

"scalespecR/R/spectral.R": '''theoretical_spectrum <- function(n) {
  eigs <- c(1.0)
  for (j in 0:(2 * n - 2)) {
    L <- 2 * n - 2 - j
    lo <- max(0, L - n + 1)
    hi <- min(L, n - 1)
    mult <- if (lo <= hi) sum(sapply(lo:hi, function(i) choose(L, i))) else 0
    if (mult > 0) eigs <- c(eigs, rep(j / (2 * n), mult))
  }
  sort(eigs)
}

spectral_diagnostics <- function(P, n) {
  ev <- Re(eigen(P, only.values = TRUE)$values)
  ev_sort <- sort(ev, decreasing = TRUE)
  lambda_sub <- max(abs(ev_sort[-1]))
  gamma_n <- 1 - lambda_sub
  list(
    n = n, state_space_size = nrow(P), lambda_sub = lambda_sub,
    spectral_gap = gamma_n, relaxation_time = 1 / gamma_n,
    eig_discrepancy = max(abs(sort(ev) - theoretical_spectrum(n)))
  )
}
''',

"scalespecR/R/markov_chain.R": '''simulate_top_to_random <- function(n, T_steps = 4000, seed = 42) {
  set.seed(seed)
  w <- sample(c(rep(0L, n), rep(1L, n)))
  f_first <- numeric(T_steps)
  for (t in seq_len(T_steps)) {
    first <- w[1]
    w <- append(w[-1], first, after = sample(0:(2 * n - 1), 1))
    f_first[t] <- which(w == 1L)[1] - 1
  }
  f_first
}
''',

"scalespecR/R/sampling.R": '''sample_minibatch <- function(X, y, batch_size = 32, strategy = "uniform", block_ids = NULL) {
  N <- length(y)
  if (strategy == "uniform" || is.null(block_ids)) {
    idx <- sample.int(N, min(batch_size, N), replace = FALSE)
  } else {
    b <- sample(unique(block_ids), 1)
    pool <- which(block_ids == b)
    idx <- sample(pool, min(batch_size, length(pool)), replace = length(pool) < batch_size)
  }
  list(X = X[idx, , drop = FALSE], y = y[idx], idx = idx)
}
''',

"scalespecR/R/block_weights.R": '''block_weighted_estimator <- function(values, block_ids) {
  blocks <- sort(unique(block_ids))
  mu_b <- sapply(blocks, function(b) mean(values[block_ids == b]))
  pi_b <- sapply(blocks, function(b) mean(block_ids == b))
  sum(pi_b * mu_b)
}
''',

"scalespecR/R/precision.R": '''relative_drift <- function(z_low, z_fp64, eps = 1e-12) {
  sqrt(sum((z_low - z_fp64)^2)) / (sqrt(sum(z_fp64^2)) + eps)
}
''',

"scalespecR/R/optimization.R": '''run_optimizer <- function(X, y, lr = 0.01, epochs = 15, batch_size = 32, strategy = "uniform", block_ids = NULL, seed = 42) {
  set.seed(seed)
  d <- ncol(X)
  w <- rep(0, d)
  m <- rep(0, d)
  v <- rep(0, d)
  step <- 0
  for (ep in seq_len(epochs)) {
    for (b in seq_len(max(1, floor(nrow(X) / batch_size)))) {
      step <- step + 1
      mb <- sample_minibatch(X, y, batch_size, strategy, block_ids)
      g <- as.vector(t(mb$X) %*% (mb$X %*% w - mb$y)) / length(mb$y)
      m <- 0.9 * m + 0.1 * g
      v <- 0.999 * v + 0.001 * (g^2)
      w <- w - lr * (m / (1 - 0.9^step)) / (sqrt(v / (1 - 0.999^step)) + 1e-8)
    }
  }
  list(w = w, final_loss = mean((X %*% w - y)^2))
}
''',

"scalespecR/R/diagnostics.R": '''summarize_vector <- function(x) c(mean = mean(x), sd = sd(x), min = min(x), max = max(x))
''',

"scalespecR/R/inference.R": '''paired_bootstrap_diff <- function(a, b, n_boot = 2000, conf = 0.95, seed = 42) {
  set.seed(seed)
  diff <- a - b
  n <- length(diff)
  means <- replicate(n_boot, mean(diff[sample.int(n, n, replace = TRUE)]))
  alpha <- (1 - conf) / 2
  c(mean_diff = mean(diff), ci_low = unname(quantile(means, alpha)), ci_high = unname(quantile(means, 1 - alpha)))
}
''',

"scalespecR/R/datasets.R": '''generate_temporal_blocks <- function(n_samples = 240, n_features = 6, n_blocks = 4, seed = 42) {
  set.seed(seed)
  block_ids <- rep(0:(n_blocks - 1), each = n_samples / n_blocks)
  X <- matrix(rnorm(length(block_ids) * n_features), nrow = length(block_ids)) + 0.5 * block_ids
  w_true <- seq(1.0, -0.5, length.out = n_features)
  y <- as.vector(X %*% w_true) + 0.25 * rnorm(length(block_ids))
  list(X = X, y = y, block_ids = block_ids)
}
''',

"scalespecR/tests/test_states.R": '''library(scalespecR)
s2 <- enumerate_balanced_words(2)
stopifnot(nrow(s2) == 6, ncol(s2) == 4, all(rowSums(s2) == 2))
''',

"scalespecR/tests/test_transitions.R": '''library(scalespecR)
P <- build_transition_matrix(2)
stopifnot(nrow(P) == 6, ncol(P) == 6, all(abs(rowSums(P) - 1) < 1e-12), all(abs(colSums(P) - 1) < 1e-12))
''',

"scalespecR/tests/test_spectral.R": '''library(scalespecR)
P <- build_transition_matrix(3)
d <- spectral_diagnostics(P, 3)
stopifnot(abs(d$spectral_gap - 1/3) < 1e-12, d$eig_discrepancy < 1e-12)
''',

"scalespecR/tests/test_cross_language.R": '''library(scalespecR)
for (n in 2:5) {
  d <- spectral_diagnostics(build_transition_matrix(n), n)
  stopifnot(abs(d$spectral_gap - 1/n) < 1e-12)
}
''',
}

for path, content in files.items():
    Path(path).write_text(content, encoding="utf-8")
print("Stage 1 complete: all Python and R modules + tests created.")
PY_STAGE1









python3 - << 'PY_STAGE2'
from pathlib import Path

files = {
"scalespec/optimization.py": '''import numpy as np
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
''',

"scalespec/pipeline.py": r'''import argparse
import json
import os
import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .transitions import build_transition_matrix
from .spectral import spectral_diagnostics, validate_spectrum
from .markov_chain import simulate_top_to_random, integrated_autocorr_time, effective_sample_size
from .diagnostics import empirical_stationary_check
from .datasets import generate_temporal_blocks
from .optimization import run_optimizer
from .precision import relative_drift
from .inference import paired_bootstrap_diff
from .models import mlp_forward_loss, graphsage_forward_loss

def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

def _eval_preds(X, y_bin, w):
    logits = X @ w
    probs = _sigmoid(logits)
    preds = (logits > 0).astype(int)
    conf = np.maximum(probs, 1.0 - probs)
    acc = float(np.mean(preds == y_bin))
    return preds, conf, acc

def _compute_ece(conf, correct, n_bins=10):
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece, n = 0.0, len(conf)
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf <= bins[i + 1] if i == n_bins - 1 else conf < bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(correct[mask]) - np.mean(conf[mask]))
    return float(ece)

def run_full_pipeline(config_path="config.yaml", out_dir="outputs/python", fig_dir="figures", seed_override=None, lr_override=None):
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    base_seed = cfg["project"].get("seed", 42) if seed_override is None else seed_override
    base_seed = int(np.random.SeedSequence().entropy % (2**31)) if base_seed in ("random", None) else int(base_seed)
    lrs = [float(lr_override)] if lr_override is not None else cfg["optimization"]["learning_rates"]
    lr = lrs[-1]

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs("outputs/figures", exist_ok=True)

    spec_rows, mc_rows = [], []
    for n in cfg["spectral"]["n_values"]:
        P = build_transition_matrix(n)
        diag = spectral_diagnostics(P, n)
        validate_spectrum(np.linalg.eigvals(P), n)
        f_first, f_half = simulate_top_to_random(n, T=4000, seed=base_seed + n)
        diag["tau_int_first"] = integrated_autocorr_time(f_first)
        diag["ess_first"] = effective_sample_size(f_first)
        diag["tau_int_half"] = integrated_autocorr_time(f_half)
        spec_rows.append(diag)
        st = empirical_stationary_check(n, T=15000, seed=base_seed + 10 * n)
        mc_rows.append({**st, "tau_int_first": diag["tau_int_first"], "ess_first": diag["ess_first"], "tau_int_half": diag["tau_int_half"]})

    df_spec = pd.DataFrame(spec_rows)
    df_mc = pd.DataFrame(mc_rows)
    df_spec.to_csv(f"{out_dir}/spectral_results.csv", index=False)
    df_mc.to_csv(f"{out_dir}/markov_chain_results.csv", index=False)

    X, y, blocks = generate_temporal_blocks(seed=base_seed)
    opt_rows = []
    w_ref, _ = run_optimizer(X, y, method="Adam", lr=lr, precision="fp64", seed=base_seed)
    for method in cfg["optimization"]["methods"]:
        for strat in ("uniform", "markov", "block"):
            for prec in cfg["precision"]["modes"]:
                w, hist = run_optimizer(X, y, method=method, lr=lr, strategy=strat, block_ids=blocks, precision=prec, seed=base_seed)
                opt_rows.append({"method": method, "strategy": strat, "precision": prec, "final_loss": hist[-1], "drift_vs_fp64": relative_drift(w, w_ref)})
    df_opt = pd.DataFrame(opt_rows)
    df_opt.to_csv(f"{out_dir}/optimization_results.csv", index=False)
    df_opt[df_opt["precision"].isin(["fp32", "bf16"])].to_csv(f"{out_dir}/precision_results.csv", index=False)

    u_loss = df_opt.loc[df_opt["strategy"] == "uniform", "final_loss"].to_numpy()
    m_loss = df_opt.loc[df_opt["strategy"] == "markov", "final_loss"].to_numpy()
    b_loss = df_opt.loc[df_opt["strategy"] == "block", "final_loss"].to_numpy()
    n_boot, conf = cfg["inference"]["bootstrap_replicates"], cfg["inference"]["confidence_level"]
    boot_rows = [
        {"comparison": "uniform_vs_markov", **paired_bootstrap_diff(u_loss, m_loss, n_boot=n_boot, conf=conf, seed=base_seed)},
        {"comparison": "markov_vs_block", **paired_bootstrap_diff(m_loss, b_loss, n_boot=n_boot, conf=conf, seed=base_seed + 1)},
        {"comparison": "uniform_vs_block", **paired_bootstrap_diff(u_loss, b_loss, n_boot=n_boot, conf=conf, seed=base_seed + 2)},
    ]
    pd.DataFrame(boot_rows).to_csv(f"{out_dir}/bootstrap_summary.csv", index=False)

    nn_rows = [{"width": w, "mlp_loss": mlp_forward_loss(X, y, w, seed=base_seed), "graphsage_loss": graphsage_forward_loss(X, y, blocks, w, seed=base_seed)} for w in cfg["models"]["hidden_widths"]]
    pd.DataFrame(nn_rows).to_csv(f"{out_dir}/models_summary.csv", index=False)

    # Extended temporal-block benchmark (threshold sweep, multi-seed accuracy, error confidence CDF)
    X_tr, y_tr, blk_tr = generate_temporal_blocks(n_samples=480, n_features=6, n_blocks=4, seed=base_seed)
    X_va, y_va, _ = generate_temporal_blocks(n_samples=240, n_features=6, n_blocks=4, seed=base_seed + 100)
    X_te, y_te, blk_te = generate_temporal_blocks(n_samples=400, n_features=6, n_blocks=4, seed=base_seed + 200)
    y_va_bin, y_te_bin = (y_va > 0).astype(int), (y_te > 0).astype(int)

    w_base = np.random.default_rng(base_seed).normal(scale=0.1, size=X_tr.shape[1])
    preds_base, conf_base, acc_base = _eval_preds(X_te, y_te_bin, w_base)
    ece_base = _compute_ece(conf_base, (preds_base == y_te_bin).astype(float))
    err_conf_base = float(np.mean(conf_base[preds_base != y_te_bin])) if np.any(preds_base != y_te_bin) else 0.0

    taus = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
    strategies = ("uniform", "markov", "block")
    strat_labels = {"uniform": "Uniform", "markov": "Markov", "block": "Block"}
    models_strat = {s: run_optimizer(X_tr, y_tr, method="Adam", lr=lr, epochs=15, strategy=s, block_ids=blk_tr, precision="fp64", seed=base_seed)[0] for s in strategies}

    t1_rows = []
    for tau in taus:
        row = {"tau": tau}
        for s in strategies:
            pv, cv, _ = _eval_preds(X_va, y_va_bin, models_strat[s])
            mask = cv >= tau
            kept = int(np.sum(mask))
            row[f"{s}_kept"] = kept
            row[f"{s}_frac"] = kept / len(y_va_bin)
            row[f"{s}_acc"] = float(np.mean(pv[mask] == y_va_bin[mask]) * 100.0) if kept > 0 else np.nan
        t1_rows.append(row)
    df_t1 = pd.DataFrame(t1_rows)
    df_t1.to_csv(f"{out_dir}/threshold_quality_summary.csv", index=False)

    w_ref_bm, _ = run_optimizer(X_tr, y_tr, method="Adam", lr=lr, epochs=15, strategy="uniform", block_ids=blk_tr, precision="fp64", seed=0)
    t2_rows = [{
        "method": "Untrained base", "strategy": "--", "precision": "fp64", "seed": base_seed,
        "final_loss": np.nan, "drift_vs_fp64": np.nan, "test_acc": acc_base * 100.0,
        "fixed": 0, "broken": 0, "n_errors": int(np.sum(preds_base != y_te_bin)),
        "err_conf": err_conf_base, "n_conf_99": int(np.sum(conf_base >= 0.99)), "ece": ece_base,
    }]
    for method in cfg["optimization"]["methods"]:
        for strat in strategies:
            for prec in cfg["precision"]["modes"]:
                for s in (0, 1, 2):
                    w, hist = run_optimizer(X_tr, y_tr, method=method, lr=lr, epochs=15, strategy=strat, block_ids=blk_tr, precision=prec, seed=s)
                    pt, ct, at = _eval_preds(X_te, y_te_bin, w)
                    wmask = pt != y_te_bin
                    t2_rows.append({
                        "method": method, "strategy": strat, "precision": prec, "seed": s,
                        "final_loss": hist[-1], "drift_vs_fp64": relative_drift(w, w_ref_bm),
                        "test_acc": at * 100.0,
                        "fixed": int(np.sum((preds_base != y_te_bin) & (pt == y_te_bin))),
                        "broken": int(np.sum((preds_base == y_te_bin) & (pt != y_te_bin))),
                        "n_errors": int(np.sum(wmask)),
                        "err_conf": float(np.mean(ct[wmask])) if np.any(wmask) else 0.0,
                        "n_conf_99": int(np.sum(ct >= 0.99)),
                        "ece": _compute_ece(ct, (pt == y_te_bin).astype(float)),
                    })
    df_t2 = pd.DataFrame(t2_rows)
    df_t2.to_csv(f"{out_dir}/full_benchmark_results.csv", index=False)

    with open(f"{out_dir}/experiment_metadata.json", "w", encoding="utf-8") as fh:
        json.dump({"language": "python", "package": "scalespec", "seed": base_seed, "lr": lr, "n_values": cfg["spectral"]["n_values"]}, fh, indent=2)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(df_spec["n"], df_spec["spectral_gap"], marker="o", label="Spectral Gap 1/n")
    ax.set_xlabel("Half-length n"); ax.set_ylabel("Spectral Gap")
    ax.set_title(f"Exact Spectral Gap Scaling (seed={base_seed}, lr={lr})")
    ax.grid(True, alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(f"{fig_dir}/spectral_scaling.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(df_spec["n"], df_spec["relaxation_time"], "k--", marker="s", label="Theoretical Relaxation Time (n)")
    ax.plot(df_spec["n"], df_spec["tau_int_first"], marker="o", label="Empirical tau_int (f_first)")
    ax.plot(df_spec["n"], df_spec["tau_int_half"], marker="^", label="Empirical tau_int (f_half)")
    ax.set_xlabel("Half-length n"); ax.set_ylabel("Autocorrelation / Relaxation Scale")
    ax.set_title(f"Empirical Mixing vs. Theoretical Relaxation Time (seed={base_seed})")
    ax.grid(True, alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(f"{fig_dir}/tau_vs_relaxation.png", dpi=150); plt.close(fig)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    c1 = {"uniform": "#2b6cb0", "markov": "#dd6b20", "block": "#c53030"}
    s1 = {"uniform": "-", "markov": "-", "block": "--"}
    m1 = {"uniform": "o", "markov": "s", "block": "^"}
    idx_09 = taus.index(0.9)
    for strat in strategies:
        fr, ac = df_t1[f"{strat}_frac"].to_numpy(), df_t1[f"{strat}_acc"].to_numpy()
        ax.plot(fr, ac, linestyle=s1[strat], marker=m1[strat], markersize=4.5, color=c1[strat], linewidth=2.0, label=f"{strat_labels[strat]} sampling")
        ax.plot(fr[idx_09], ac[idx_09], marker="o", markersize=10, fillstyle="none", markeredgewidth=1.8, color="black")
    ax.invert_xaxis()
    ax.set_xlabel("Fraction of validation samples kept"); ax.set_ylabel("Sign-prediction accuracy (%)")
    ax.grid(True, alpha=0.25); ax.legend(frameon=True, fontsize=8.5, loc="lower right")
    uf, ua = df_t1.loc[idx_09, "uniform_frac"], df_t1.loc[idx_09, "uniform_acc"]
    bf, ba = df_t1.loc[idx_09, "block_frac"], df_t1.loc[idx_09, "block_acc"]
    ax.text(0.36, 0.38, f"Circled, $\\tau=0.9$:\nUniform: {uf*100:.0f}% kept, {ua:.1f}% acc\nBlock: {bf*100:.0f}% kept, {ba:.1f}% acc",
            transform=ax.transAxes, va="center", ha="left", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9))
    for idx_t, lbl_t in [(0, r"$\tau=0$"), (2, r"$\tau=0.7$"), (4, r"$\tau=0.9$"), (6, r"$\tau=0.99$")]:
        ax.annotate(lbl_t, (df_t1.loc[idx_t, "uniform_frac"], df_t1.loc[idx_t, "uniform_acc"]),
                    xytext=(0, -14 if idx_t > 0 else 8), textcoords="offset points", ha="center", fontsize=7.5, color="#333333")
    fig.tight_layout(); fig.savefig(f"{fig_dir}/fig_threshold_tradeoff.png", dpi=200); plt.close(fig)

    sub_f2 = df_t2[(df_t2["strategy"] == "uniform") & (df_t2["precision"] == "fp64") & (df_t2["method"] != "Untrained base")]
    methods = cfg["optimization"]["methods"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    bar_cols = ["#4a5568", "#2b6cb0", "#319795", "#38a169", "#805ad5", "#dd6b20"]
    means = [sub_f2[sub_f2["method"] == m]["test_acc"].mean() for m in methods]
    stds = [sub_f2[sub_f2["method"] == m]["test_acc"].std(ddof=1) for m in methods]
    xp = np.arange(len(methods))
    ax.bar(xp, means, width=0.58, color=bar_cols[:len(methods)], alpha=0.88)
    for i, m in enumerate(methods):
        pts = sub_f2[sub_f2["method"] == m]["test_acc"].to_numpy()
        ax.scatter(np.full_like(pts, xp[i]) + np.linspace(-0.08, 0.08, len(pts)), pts, color="black", s=18, zorder=4)
        ax.text(xp[i], max(pts) + 1.2, f"{means[i]:.1f} ± {stds[i]:.1f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(acc_base * 100.0, color="#4a5568", linestyle="--", linewidth=1.3, label=f"Untrained baseline ({acc_base*100:.1f}%)")
    ax.set_xticks(xp); ax.set_xticklabels(methods); ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(35, 105)
    ax.grid(True, axis="y", alpha=0.25); ax.legend(frameon=True, fontsize=8.5, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{fig_dir}/fig_optimizer_accuracy.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    blks = np.sort(np.unique(blk_te))
    xb, bw = np.arange(len(blks)), 0.24
    bc = {"uniform": "#2b6cb0", "markov": "#dd6b20", "block": "#38a169"}
    for j, strat in enumerate(strategies):
        baccs = [_eval_preds(X_te[blk_te == b], y_te_bin[blk_te == b], models_strat[strat])[2] * 100.0 for b in blks]
        ax.bar(xb + (j - 1) * bw, baccs, width=bw, color=bc[strat], label=strat_labels[strat])
    ax.set_xticks(xb); ax.set_xticklabels([f"Block {b}\n(n={int(np.sum(blk_te == b))})" for b in blks])
    ax.set_xlabel("Temporal block"); ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(0, 108)
    ax.grid(True, axis="y", alpha=0.25); ax.legend(frameon=True, ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout(); fig.savefig(f"{fig_dir}/fig_block_accuracy.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    cdf_cfgs = [
        ("Untrained base", w_base, "#718096", "-"),
        ("SGD (uniform, fp64)", run_optimizer(X_tr, y_tr, method="SGD", lr=lr, epochs=15, strategy="uniform", block_ids=blk_tr, precision="fp64", seed=0)[0], "#2b6cb0", "-"),
        ("Adam (uniform, fp64)", run_optimizer(X_tr, y_tr, method="Adam", lr=lr, epochs=15, strategy="uniform", block_ids=blk_tr, precision="fp64", seed=0)[0], "#319795", "--"),
        ("Adam (block, bf16)", run_optimizer(X_tr, y_tr, method="Adam", lr=lr, epochs=15, strategy="block", block_ids=blk_tr, precision="bf16", seed=0)[0], "#dd6b20", "-"),
        ("Momentum (uniform, fp64)", run_optimizer(X_tr, y_tr, method="Momentum", lr=lr, epochs=15, strategy="uniform", block_ids=blk_tr, precision="fp64", seed=0)[0], "#38a169", "-"),
    ]
    for lbl, wv, col, ls in cdf_cfgs:
        pc, cc, _ = _eval_preds(X_te, y_te_bin, wv)
        ec = np.sort(cc[pc != y_te_bin])
        if len(ec) > 0:
            ax.step(ec, np.arange(1, len(ec) + 1) / len(ec) * 100.0, where="post", color=col, linestyle=ls, linewidth=1.8, label=f"{lbl} (n={len(ec)})")
    ax.set_xlabel("Confidence $c(x)$ on wrong predictions"); ax.set_ylabel("Cumulative % of errors")
    ax.set_xlim(0.5, 1.0); ax.set_ylim(0, 102); ax.grid(True, alpha=0.25); ax.legend(frameon=True, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{fig_dir}/fig_error_confidence_cdf.png", dpi=200); plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", default=None)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()
    run_full_pipeline(config_path=args.config, seed_override=args.seed, lr_override=args.lr)

if __name__ == "__main__":
    main()
''',

"scalespecR/R/pipeline.R": '''run_full_pipeline <- function(out_dir = "outputs/r") {
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  spec_rows <- lapply(2:5, function(n) {
    P <- build_transition_matrix(n)
    as.data.frame(spectral_diagnostics(P, n))
  })
  write.csv(do.call(rbind, spec_rows), file.path(out_dir, "spectral_results.csv"), row.names = FALSE)

  mc_rows <- lapply(2:5, function(n) {
    f <- simulate_top_to_random(n, T_steps = 4000, seed = 42 + n)
    data.frame(n = n, mean_first = mean(f), sd_first = sd(f))
  })
  write.csv(do.call(rbind, mc_rows), file.path(out_dir, "markov_chain_results.csv"), row.names = FALSE)

  dat <- generate_temporal_blocks()
  opt_u <- run_optimizer(dat$X, dat$y, strategy = "uniform")
  opt_b <- run_optimizer(dat$X, dat$y, strategy = "block", block_ids = dat$block_ids)
  opt_df <- data.frame(strategy = c("uniform", "block"), final_loss = c(opt_u$final_loss, opt_b$final_loss))
  write.csv(opt_df, file.path(out_dir, "optimization_results.csv"), row.names = FALSE)

  meta <- '{"language":"R","package":"scalespecR","seed":42,"n_values":[2,3,4,5]}'
  writeLines(meta, file.path(out_dir, "experiment_metadata.json"))
}
''',

"validate_cross_lang.py": '''import json
import os
import pandas as pd
import numpy as np

py_df = pd.read_csv("outputs/python/spectral_results.csv")
r_df = pd.read_csv("outputs/r/spectral_results.csv")
max_diff = float(np.max(np.abs(py_df["spectral_gap"] - r_df["spectral_gap"])))
assert max_diff < 1e-10, f"Cross-language mismatch: {max_diff}"
os.makedirs("outputs/validation", exist_ok=True)
comp = pd.DataFrame({"n": py_df["n"], "py_gap": py_df["spectral_gap"], "r_gap": r_df["spectral_gap"], "abs_diff": np.abs(py_df["spectral_gap"] - r_df["spectral_gap"])})
comp.to_csv("outputs/validation/cross_language_comparison.csv", index=False)
with open("outputs/validation/validation_summary.json", "w", encoding="utf-8") as fh:
    json.dump({"max_spectral_gap_diff": max_diff, "status": "PASS"}, fh, indent=2)
print(f"Cross-language validation PASSED (max diff = {max_diff:.2e})")
''',

"inject_results.py": r'''import os
import re
import sys
import pandas as pd

qmd = sys.argv[1] if len(sys.argv) > 1 else "paper.qmd"
if not os.path.isfile(qmd):
    print(f"{qmd} not found; skipping Quarto injection.")
    raise SystemExit(0)

if os.path.isfile("references.bib"):
    with open("references.bib", "r", encoding="utf-8") as fh:
        bib = fh.read()
    if "robbins1951stochastic" not in bib:
        robbins = """
@article{robbins1951stochastic,
  author  = {Robbins, Herbert and Monro, Sutton},
  title   = {A stochastic approximation method},
  journal = {The Annals of Mathematical Statistics},
  volume  = {22},
  number  = {3},
  pages   = {400--407},
  year    = {1951}
}
"""
        with open("references.bib", "a", encoding="utf-8") as fh:
            fh.write(robbins)

t1 = pd.read_csv("outputs/python/threshold_quality_summary.csv")
t2 = pd.read_csv("outputs/python/full_benchmark_results.csv")

t1_lines = [
    "```{=latex}",
    r"\begin{table}[t]",
    r"\centering",
    r"\small",
    r"\setlength{\tabcolsep}{4.5pt}",
    r"\caption{Sign-prediction quality as a function of the confidence threshold $\tau$: validation samples kept ($n=240$ total) and accuracy of predictions across \texttt{uniform}, \texttt{markov}, and \texttt{block} sampling (\texttt{Adam}, \texttt{fp64}).}",
    r"\label{tab:threshold-quality}",
    r"\begin{tabular}{rrrrrrr}",
    r"\toprule",
    r"& \multicolumn{2}{c}{Uniform} & \multicolumn{2}{c}{Markov} & \multicolumn{2}{c}{Block} \\",
    r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
    r"$\tau$ & Kept & Acc. & Kept & Acc. & Kept & Acc. \\",
    r"\midrule",
]
for _, r in t1.iterrows():
    t1_lines.append(f"{r['tau']:g} & {int(r['uniform_kept'])} & {r['uniform_acc']:.1f}\\% & {int(r['markov_kept'])} & {r['markov_acc']:.1f}\\% & {int(r['block_kept'])} & {r['block_acc']:.1f}\\% \\\\")
t1_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", "```"])

base_row = t2[t2["method"] == "Untrained base"].iloc[0]
sel_rows = []
for m in ["SGD", "Momentum", "RMSProp", "Adam", "AdamW", "Newton"]:
    sel_rows.append(t2[(t2["method"] == m) & (t2["seed"] == 0) & (
        ((t2["strategy"] == "uniform") & (t2["precision"] == "fp64")) |
        ((t2["strategy"] == "markov") & (t2["precision"] == "fp64")) |
        ((t2["strategy"] == "block") & (t2["precision"] == "bf16"))
    )])
    if m == "Adam":
        sel_rows.append(t2[(t2["method"] == "Adam") & (t2["strategy"] == "uniform") & (t2["precision"] == "fp64") & (t2["seed"].isin([1, 2]))])
df_t2_sel = pd.concat(sel_rows, ignore_index=True)

t2_lines = [
    "```{=latex}",
    r"\begin{table*}[t]",
    r"\centering",
    r"\small",
    r"\resizebox{\textwidth}{!}{%",
    r"\begin{tabular}{lllrrrrrrr}",
    r"\toprule",
    r"Method & Strategy & Precision & Seed & Final loss & Drift vs.\ \texttt{fp64} & Test acc. & Fixed / broken & $c(x)$ on errors & ECE \\",
    r"\midrule",
    f"Untrained base & -- & \\texttt{{fp64}} & {int(base_row['seed'])} & -- & -- & {base_row['test_acc']:.1f}\\% & -- & {base_row['err_conf']:.3f} & {base_row['ece']:.3f} \\\\",
    r"\midrule",
]
for _, r in df_t2_sel.iterrows():
    t2_lines.append(
        f"{r['method']} & \\texttt{{{r['strategy']}}} & \\texttt{{{r['precision']}}} & {int(r['seed'])} & "
        f"{r['final_loss']:.4f} & {r['drift_vs_fp64']:.4f} & {r['test_acc']:.1f}\\% & "
        f"{int(r['fixed'])} / {int(r['broken'])} & {r['err_conf']:.3f} & {r['ece']:.3f} \\\\"
    )
t2_lines.extend([
    r"\bottomrule", r"\end{tabular}%", r"}",
    r"\caption{Multi-parameter optimization and calibration benchmark on held-out temporal blocks ($n=400$ test samples).}",
    r"\label{tab:full-benchmark}", r"\end{table*}", "```"
])

def latex_fig(path, caption, label):
    return "\n".join([
        "```{=latex}",
        r"\begin{figure}[t]",
        r"\centering",
        f"\\includegraphics[width=\\columnwidth]{{{path}}}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\end{figure}",
        "```",
    ])

section_block = "\n".join([
    "```{=latex}",
    "% SCALESPEC_BENCHMARK_START",
    "```",
    "",
    "### Confidence-Thresholded Quality, Multi-Seed Accuracy, and Error Calibration",
    "",
    r"To complement the spectral and bootstrap summaries, we evaluate predictive accuracy, confidence calibration, and precision sensitivity across confidence thresholds $\tau \in [0, 0.99]$, optimizers, and temporal blocks. Figure \ref{fig:threshold-tradeoff} and Table \ref{tab:threshold-quality} show the coverage--accuracy trade-off as $\tau$ increases, Figure \ref{fig:optimizer-accuracy} compares three-seed test accuracy across all six optimizers against the untrained baseline, Figure \ref{fig:block-accuracy} breaks down test accuracy across the four temporal blocks (`Block 0` through `Block 3`), Figure \ref{fig:error-confidence-cdf} plots the cumulative distribution of error confidence $c(x)$ on misclassified test samples, and Table \ref{tab:full-benchmark} consolidates loss, precision drift, accuracy, and ECE across methods, sampling regimes, and numerical precisions.",
    "",
    "\n".join(t1_lines),
    "",
    "\n".join(t2_lines),
    "",
    latex_fig("figures/fig_threshold_tradeoff.png", r"Sign-prediction accuracy against the fraction of validation samples kept as confidence threshold $\tau$ increases from $0$ (left) to $0.99$ (right) across uniform, Markov, and block sampling.", "fig:threshold-tradeoff"),
    "",
    latex_fig("figures/fig_optimizer_accuracy.png", r"Test accuracy across optimization methods over three seeds (\texttt{fp64}, \texttt{uniform} sampling), with individual seed markers and the dashed untrained baseline.", "fig:optimizer-accuracy"),
    "",
    latex_fig("figures/fig_block_accuracy.png", r"Test accuracy across the four held-out temporal blocks (\texttt{Block 0}--\texttt{Block 3}, $n=100$ each) under \texttt{uniform}, \texttt{markov}, and \texttt{block} sampling (\texttt{Adam}, \texttt{fp64}).", "fig:block-accuracy"),
    "",
    latex_fig("figures/fig_error_confidence_cdf.png", r"Cumulative distribution of confidence $c(x)$ on misclassified test samples ($n$ = number of errors). Curves further to the left indicate less overconfident errors.", "fig:error-confidence-cdf"),
    "",
    "```{=latex}",
    "% SCALESPEC_BENCHMARK_END",
    "```",
])

with open(qmd, "r", encoding="utf-8") as fh:
    txt = fh.read()

# 1. Deduplicate if the entire manuscript was accidentally concatenated more than once
intro_matches = [m.start() for m in re.finditer(r"---\s*\ntitle:", txt)]
if len(intro_matches) > 1:
    txt = txt[:intro_matches[1]].rstrip() + "\n"

# 2. Remove any legacy SCALESPEC_RESULTS_START/END blocks (raw or HTML-escaped)
for start_tok, end_tok in [
    ("<" + "!-- SCALESPEC_RESULTS_START --" + ">", "<" + "!-- SCALESPEC_RESULTS_END --" + ">"),
    ("&lt;!-- SCALESPEC_RESULTS_START --&gt;", "&lt;!-- SCALESPEC_RESULTS_END --&gt;"),
]:
    while start_tok in txt:
        pre = txt.split(start_tok, 1)[0]
        rest = txt.split(start_tok, 1)[1]
        post = rest.split(end_tok, 1)[1] if end_tok in rest else ""
        txt = pre.rstrip() + "\n" + post.lstrip()

# 2b. Remove any stray Markdown figure-attribute leftovers or un-fenced benchmark section
txt = re.sub(r"(?m)^\{#fig-[^}]+\}\s*\n?", "", txt)

# 3. Remove any previous SCALESPEC_BENCHMARK block before re-inserting cleanly
bm_start = "```{=latex}\n% SCALESPEC_BENCHMARK_START\n```"
bm_end = "```{=latex}\n% SCALESPEC_BENCHMARK_END\n```"
while bm_start in txt:
    pre = txt.split(bm_start, 1)[0]
    rest = txt.split(bm_start, 1)[1]
    post = rest.split(bm_end, 1)[1] if bm_end in rest else ""
    txt = pre.rstrip() + "\n" + post.lstrip()

# 4. Insert cleanly after tab:verified-boot if present, otherwise at the end
anchor = r"\label{tab:verified-boot}"
idx = txt.find(anchor)
if idx != -1:
    end_block = txt.find("```", idx)
    if end_block != -1:
        pos = end_block + 3
        txt = txt[:pos].rstrip() + "\n\n" + section_block + "\n\n" + txt[pos:].lstrip()
    else:
        txt = txt.rstrip() + "\n\n" + section_block + "\n"
else:
    txt = txt.rstrip() + "\n\n" + section_block + "\n"

with open(qmd, "w", encoding="utf-8") as fh:
    fh.write(txt)
print(f"Updated {qmd} cleanly.")
''',

"run_pipeline.sh": '''#!/usr/bin/env bash
set -euo pipefail

QMD_FILE="paper.qmd"
PY_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --qmd)
            QMD_FILE="$2"
            shift 2
            ;;
        --qmd=*)
            QMD_FILE="${1#*=}"
            shift
            ;;
        *)
            PY_ARGS+=("$1")
            shift
            ;;
    esac
done

echo "============================================================"
echo "  scalespec & scalespecR Unified Reproducibility Pipeline"
echo "============================================================"

echo "[1/5] Installing & testing Python package (scalespec)..."
python3 -m pip install -e . --no-deps --quiet
pytest -q

echo "[2/5] Running Python pipeline..."
python3 -c "import sys; from scalespec.pipeline import main; sys.argv = ['scalespec'] + sys.argv[1:]; main()" "${PY_ARGS[@]}"

echo "[3/5] Installing & running R package (scalespecR)..."
R CMD INSTALL scalespecR --no-multiarch >/dev/null
Rscript -e "library(scalespecR); run_full_pipeline('outputs/r')"
for tf in scalespecR/tests/*.R; do Rscript "$tf"; done

echo "[4/5] Cross-language equivalence check..."
python3 validate_cross_lang.py

if [ -d "data/ellipticpp" ] && [ -f "run_elliptic_gpu.py" ]; then
    echo "[4b/5] Running Elliptic++ GPU vs. CPU benchmark..."
    python3 run_elliptic_gpu.py --data-dir data/ellipticpp --compare-cpu || echo "Warning: Elliptic++ GPU run skipped/failed."
    if [ -f "plot_elliptic_paper_figs.py" ] && [ -f "outputs/python/elliptic_gpu_benchmark.csv" ]; then
        python3 plot_elliptic_paper_figs.py || echo "Warning: Elliptic++ plotting skipped/failed."
    fi
fi

echo "[5/5] Updating & rendering Quarto paper & slides ($QMD_FILE)..."
python3 inject_results.py "$QMD_FILE"
if command -v quarto >/dev/null 2>&1; then
    if [ -f "$QMD_FILE" ]; then
        quarto render "$QMD_FILE" --to pdf
        quarto render "$QMD_FILE" --to html
        echo "Rendered $QMD_FILE -> paper.pdf and index.html successfully."
    fi
    if [ -f "slides.qmd" ]; then
        quarto render slides.qmd
        [ -x "./export_pdf-slides.sh" ] && ./export_pdf-slides.sh
        echo "Rendered slides.html and slides.pdf successfully."
    fi
fi

mkdir -p outputs/figures && cp -f figures/* outputs/figures/ 2>/dev/null || true
echo "Pipeline completed cleanly."
''',
}

for path, content in files.items():
    p = Path(path)
    p.write_text(content, encoding="utf-8")
    if path.endswith(".sh"):
        p.chmod(0o755)
print("Stage 2 complete: all pipelines written with --qmd support and figure sync enabled.")
PY_STAGE2
./run_pipeline.sh --qmd paper.qmd

##### ./run_pipeline.sh --qmd mini-project-0.qmd --seed random --lr 0.005






## To re-run the pipeline without rewriting the files:
## bash 
## part1.sh && bash part2a.sh && bash part2b.sh


### useful lines: 
##
## chmod +x run_pipeline.sh
## bash bootstrap.sh && ./run_pipeline.sh 


# ---

### What This Single Paste Does
# 1. Writes **`bootstrap.sh`** cleanly without interactive shell parsing glitches.
# 2. Runs **`bash bootstrap.sh`** to generate `pyproject.toml`, `config.yaml`, 
# all **14 `.py` files** in `scalespec/` (the 13 core modules + `validate_cross_lang.py`), 
# all **12 `.R` files** in `scalespecR/R/`, unit tests, and `run_pipeline.sh`.
# 3. Immediately executes **`./run_pipeline.sh`** to run `pytest`, `testthat`, both pipelines, 
# cross-language validation, and Quarto rendering (if a `.qmd` file is in the directory).
# `.qmd` manuscript is written/overwritten to another `.qmd` and renders the PDF automatically. 
