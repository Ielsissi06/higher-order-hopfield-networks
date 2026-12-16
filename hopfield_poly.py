from functools import lru_cache

import numpy as np


def _check_order(n):
    if not isinstance(n, (int, np.integer)) or n <= 0 or n % 2:
        raise ValueError("n must be a positive even integer")
    return int(n)


def store_patterns(patterns):
    memories = np.asarray(patterns)
    if memories.ndim != 2 or memories.size == 0:
        raise ValueError("patterns must be a nonempty (P, N) array")
    if not np.all((memories == -1) | (memories == 1)):
        raise ValueError("patterns must contain only -1 and +1")
    return memories.astype(np.int8)


def _prepare(memories, state):
    M = store_patterns(memories).astype(np.int64)
    state = np.asarray(state)
    if state.shape != (M.shape[1],):
        raise ValueError("state must have shape (N,)")
    if not np.all((state == -1) | (state == 1)):
        raise ValueError("state must contain only -1 and +1")
    return M, state.astype(np.int8)


def _energy(overlaps, N, n):
    return -sum(int(q) ** n for q in overlaps) / N**n


def energy(memories, state, n=4):
    n = _check_order(n)
    M, state = _prepare(memories, state)
    return _energy(M @ state, len(state), n)


@lru_cache(maxsize=32)
def _score_differences(P, N, n):
    # For an even power, multiplying each overlap by its memory bit
    # leaves the score unchanged. The two candidates then have scores
    # (a + 1)^n and (a - 1)^n, before the common division by N^n.
    values = [(a + 1)**n - (a - 1)**n for a in range(1 - N, N)]
    # Use Python integers when the sum could overflow, e.g. n=8 on MNIST.
    dtype = np.int64 if P * values[-1] <= np.iinfo(np.int64).max else object
    return np.array(values, dtype=dtype)


def _preferred_state(col, overlaps, old, differences):
    # Remove this neuron's contribution and shift the index by N - 1.
    a = col * overlaps - old
    advantage = differences[a + len(differences) // 2].sum()
    if advantage > 0:
        return 1
    if advantage < 0:
        return -1
    return old


def update_neuron(memories, state, i, n=4):
    n = _check_order(n)
    M, out = _prepare(memories, state)
    differences = _score_differences(*M.shape, n)
    old = int(out[i])
    out[i] = _preferred_state(M[:, i], M @ out, old, differences)
    return out, bool(out[i] != old)


def run_async(memories, initial_state, rng, max_sweeps=1000, n=4):
    """Visit neurons in random order until a full sweep leaves the state unchanged."""
    n = _check_order(n)
    M, state = _prepare(memories, initial_state)
    P, N = M.shape
    differences = _score_differences(P, N, n)
    overlaps = M @ state
    history = [_energy(overlaps, N, n)]

    for _ in range(max_sweeps):
        flips = 0
        for i in rng.permutation(N):
            old = int(state[i])
            col = M[:, i]
            new = _preferred_state(col, overlaps, old, differences)
            if new != old:
                state[i] = new
                overlaps += col * (new - old)
                flips += 1
        history.append(_energy(overlaps, N, n))
        if flips == 0:
            return state, history

    raise RuntimeError(f"Not stationary after {max_sweeps} sweeps")


def recall_errors(memories, patterns, k, rng, max_sweeps=1000, n=4):
    patterns = store_patterns(patterns)
    if not isinstance(k, (int, np.integer)) or not 0 <= k <= patterns.shape[1]:
        raise ValueError("k must be an integer between 0 and N")
    errors = []
    for target in patterns:
        noisy = target.copy()
        noisy[rng.permutation(len(target))[:k]] *= -1
        recalled, _ = run_async(memories, noisy, rng, max_sweeps=max_sweeps, n=n)
        errors.append(np.count_nonzero(recalled != target))
    return np.asarray(errors, dtype=np.int64)
