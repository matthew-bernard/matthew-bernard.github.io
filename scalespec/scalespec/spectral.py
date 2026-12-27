from math import comb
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
