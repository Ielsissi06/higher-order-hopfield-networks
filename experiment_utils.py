"""Shared setup, sampling and paired trials for the experiment notebooks."""

from pathlib import Path

import numpy as np

import hopfield_classic as classical
import hopfield_poly as poly


def output_dirs():
    root = Path(__file__).resolve().parent
    results = root / "results"
    figures = root / "figures"
    results.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    return results, figures


def load_mnist():
    from torchvision.datasets import MNIST

    dataset = MNIST(root="./data", train=True, download=True)
    images = dataset.data.numpy().reshape(-1, 784)
    patterns = (images >= 128).astype(np.int8) * 2 - 1
    return patterns, dataset.targets.numpy()


def sample_memories(patterns, labels, condition, P, rng, shuffle=True):
    if condition == "Random":
        return rng.choice([-1, 1], size=(P, patterns.shape[1])).astype(np.int8), None

    if condition == "Same digit":
        indices = rng.choice(np.flatnonzero(labels == 7), P, replace=False)
    elif condition == "Mixed digit":
        # In the small, distinct-digit runs, keep the order of the digit draw.
        if not shuffle and P < 10:
            digits = rng.choice(10, P, replace=False)
            indices = [rng.choice(np.flatnonzero(labels == d)) for d in digits]
        else:
            counts = np.full(10, P // 10)
            counts[rng.choice(10, P % 10, replace=False)] += 1
            indices = np.concatenate([
                rng.choice(np.flatnonzero(labels == d), count, replace=False)
                for d, count in enumerate(counts) if count
            ])
            if shuffle:
                indices = rng.permutation(indices)
    else:
        raise ValueError(f"Unknown condition: {condition}")

    return patterns[indices], labels[indices]


def correlated_memories(P, N, flip_rate, rng):
    base = rng.choice([-1, 1], size=N)
    flips = rng.random((P, N)) < flip_rate
    return np.where(flips, -base, base).astype(np.int8)


def overlaps(memories):
    X = memories.astype(float)
    Q = (X @ X.T) / X.shape[1]
    mean_overlap = Q[np.triu_indices(len(X), k=1)].mean()
    np.fill_diagonal(Q, -np.inf)
    return mean_overlap, Q.max(axis=1)


def corrupt(original, noise, rng, positions=None):
    """Return one corrupted cue and a common update seed for all models."""
    if not 0 <= noise <= 1:
        raise ValueError("noise must be between 0 and 1")
    if positions is None:
        positions = np.arange(len(original))
    flips = rng.choice(positions, size=round(noise * len(positions)), replace=False)
    start = original.copy()
    start[flips] *= -1
    return start, int(rng.integers(0, 2**32))


def retrieve_both(weights, memories, start, seed):
    c, _ = classical.run_async(weights, start, np.random.default_rng(seed))
    p, _ = poly.run_async(memories, start, np.random.default_rng(seed), n=4)
    return c, p


def compare_networks(weights, memories, noise, trials, rng):
    correct_c = correct_p = 0
    for original in memories:
        for _ in range(trials):
            start, seed = corrupt(original, noise, rng)
            c, p = retrieve_both(weights, memories, start, seed)
            correct_c += np.array_equal(c, original)
            correct_p += np.array_equal(p, original)
    total = len(memories) * trials
    return {"Classical": correct_c / total, "Polynomial": correct_p / total}
