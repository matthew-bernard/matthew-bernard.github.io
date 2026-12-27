import numpy as np

def to_bf16_sim(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    sgn = np.where(a < 0, -1.0, 1.0)
    m, e = np.frexp(np.abs(a))
    return sgn * np.ldexp(np.round(m * 256.0) / 256.0, e)

def relative_drift(z_low: np.ndarray, z_fp64: np.ndarray, eps: float = 1e-12) -> float:
    return float(np.linalg.norm(z_low - z_fp64) / (np.linalg.norm(z_fp64) + eps))
