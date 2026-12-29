from itertools import combinations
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
