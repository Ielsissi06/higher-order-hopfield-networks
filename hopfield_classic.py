import math
import numpy as np


def store_patterns(patterns):
    P = np.asarray(patterns, dtype=np.int64)
    T = P.T @ P
    np.fill_diagonal(T, 0)
    return T


def update_neuron(T, V, i, U=None):
    T = np.asarray(T)
    state = np.array(V, dtype=np.int64, copy=True)
    threshold = 0 if U is None else np.asarray(U)[i]
    h = T[i] @ state - T[i, i] * state[i] 
    old = state[i]
    if h > threshold:
        state[i] = +1
    elif h < threshold:
        state[i] = -1
    return state, bool(state[i] != old)


def energy(T, V, U=None):
    T = np.asarray(T)
    state = np.asarray(V)
    thresholds = np.zeros(len(state)) if U is None else np.asarray(U)
    interaction = state @ T @ state - np.trace(T)
    return float(-0.5 * interaction + thresholds @ state)


def run_async(T, V, rng, U=None, max_sweeps=1000):
    weights = np.asarray(T, dtype=float).copy()
    np.fill_diagonal(weights, 0)
    state = np.array(V, dtype=np.int64, copy=True)
    thresholds = np.zeros(len(state)) if U is None else np.asarray(U)
    history = [energy(weights, state, thresholds)]

    fields = weights @ state
    for _ in range(max_sweeps):
        n_flips = 0
        for i in rng.permutation(len(state)):
            old = state[i]
            if fields[i] > thresholds[i]:
                new = +1
            elif fields[i] < thresholds[i]:
                new = -1
            else:
                new = old
            if new != old:
                state[i] = new
                fields += weights[:, i] * (new - old)
                n_flips += 1
        history.append(energy(weights, state, thresholds))
        if n_flips == 0:
            return state, history
    raise RuntimeError(f"Not stationary after {max_sweeps} sweeps")


def balanced_thresholds(T):
    return np.zeros(np.asarray(T).shape[0])


def recall_errors(T, patterns, k, rng, U=None):
    patterns = np.asarray(patterns, dtype=np.int64)
    errors = []
    for target in patterns:
        noisy = target.copy()
        positions = rng.permutation(len(target))[:k]
        noisy[positions] *= -1
        recalled, _ = run_async(T, noisy, rng, U)
        errors.append(np.count_nonzero(recalled != target))
    return np.asarray(errors, dtype=np.int64)



def basin_curve(N, n, dists, trials, seed=0, balanced=False):
    rng = np.random.default_rng(seed)
    successes = np.zeros(len(dists), dtype=float)
    for _ in range(trials):
        patterns = rng.choice([-1, +1], size=(n, N))
        T = store_patterns(patterns)
        U = balanced_thresholds(T) if balanced else None
        target = patterns[rng.integers(n)]
        for k, d in enumerate(dists):
            noisy = target.copy()
            noisy[rng.permutation(N)[:d]] *= -1
            recalled, _ = run_async(T, noisy, rng, U)
            successes[k] += np.array_equal(recalled, target)
    return successes / trials


def field_split(patterns, s):
    patterns = np.asarray(patterns, dtype=np.int64)
    target = patterns[s]
    N = len(target)
    signal = (N - 1) * target
    others = np.delete(patterns, s, axis=0)
    if len(others) == 0:
        noise = np.zeros(N, dtype=np.int64)
    else:
        noise = others.T @ (others @ target) - len(others) * target
    return signal, noise


def bit_error_probability(n, N):
    if n <= 1:
        return 0.0
    if N <= 1:
        raise ValueError("N must be at least 2")
    return 0.5 * math.erfc(math.sqrt((N - 1) / (2 * (n - 1))))


def capacity_curve(N, n_list, trials, seed=0, balanced=False):
    rng = np.random.default_rng(seed)
    exact, under5 = [], []
    for n in n_list:
        n_exact = n_under5 = count = 0
        for _ in range(trials):
            patterns = rng.choice([-1, +1], size=(n, N))
            T = store_patterns(patterns)
            U = balanced_thresholds(T) if balanced else None
            errs = recall_errors(T, patterns, 0, rng, U)
            n_exact += np.count_nonzero(errs == 0)
            n_under5 += np.count_nonzero(errs < 5)
            count += n
        exact.append(n_exact / count)
        under5.append(n_under5 / count)
    return {"exact": np.asarray(exact), "under5": np.asarray(under5)}


def clip_weights(T):
    clipped = np.sign(np.asarray(T)).astype(np.int64)
    np.fill_diagonal(clipped, 0)
    return clipped


def store_bounded(patterns, limit=3):
    patterns = np.asarray(patterns, dtype=np.int64)
    N = patterns.shape[1]
    T = np.zeros((N, N), dtype=np.int64)
    for p in patterns:
        T = np.clip(T + np.outer(p, p), -limit, limit)
        np.fill_diagonal(T, 0)
    return T
