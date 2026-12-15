import numpy as np


def store_patterns(patterns):
    memories = np.asarray(patterns, dtype=np.int8)
    if memories.ndim != 2 or not all(dim > 0 for dim in memories.shape):
        raise ValueError("patterns must be a nonempty (P, N) array")
    if not np.all((memories == -1) | (memories == +1)):
        raise ValueError("patterns must contain only -1 and +1")
    return memories.copy()


def energy(memories, state):
    memories = np.asarray(memories, dtype=np.int8)
    state = np.asarray(state, dtype=np.int8)
    N = memories.shape[1]
    overlap = memories.astype(np.int64) @ state.astype(np.int64)
    return -float(np.sum((overlap / N) ** 4))


def _preferred_state(memories_col, overlaps, current):
    col = memories_col.astype(np.int64, copy=False)
    a = overlaps - col * current
    advantage = np.sum(col * a * (a * a + 1), dtype=np.int64)
    if advantage > 0:
        return 1
    if advantage < 0:
        return -1
    return current


def update_neuron(memories, state, i):
    memories = np.asarray(memories, dtype=np.int8)
    out = np.array(state, dtype=np.int8, copy=True)
    overlaps = memories.astype(np.int64) @ out.astype(np.int64)
    old = int(out[i])
    out[i] = _preferred_state(memories[:, i], overlaps, old)
    return out, bool(out[i] != old)


def run_async(memories, initial_state, rng, max_sweeps=1000):
    memories = np.asarray(memories, dtype=np.int8)
    state = np.array(initial_state, dtype=np.int8, copy=True)
    if state.shape != (memories.shape[1],):
        raise ValueError("initial_state must have shape (N,)")
    if not np.all((state == -1) | (state == 1)):
        raise ValueError("initial_state must contain only -1 and +1")

    N = memories.shape[1]
    mem64 = memories.astype(np.int64)
    overlaps = mem64 @ state.astype(np.int64)
    history = [-float(np.sum((overlaps / N) ** 4))]

    for _ in range(max_sweeps):
        flips = 0
        for i in rng.permutation(N):
            old = int(state[i])
            new = _preferred_state(mem64[:, i], overlaps, old)
            if new != old:
                state[i] = new
                overlaps += mem64[:, i] * (new - old)
                flips += 1
        history.append(-float(np.sum((overlaps / N) ** 4)))
        if flips == 0:
            return state, history

    raise RuntimeError(f"Not stationary after {max_sweeps} sweeps")


def recall_errors(memories, patterns, k, rng, max_sweeps=1000):
    patterns = np.asarray(patterns, dtype=np.int8)
    errors = []
    for target in patterns:
        noisy = target.copy()
        noisy[rng.permutation(len(target))[:k]] *= -1
        recalled, _ = run_async(memories, noisy, rng, max_sweeps=max_sweeps)
        errors.append(np.count_nonzero(recalled != target))
    return np.asarray(errors, dtype=np.int64)
