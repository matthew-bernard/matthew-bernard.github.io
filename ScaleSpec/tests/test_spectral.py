import numpy as np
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
