import numpy as np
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
