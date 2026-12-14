import numpy as np


def validate_splits(splits, n, groups=None):
    """All four splits must be nonempty, disjoint, and cover this dataset."""
    names = ("train", "validation", "calibration", "test")
    if set(splits) != set(names):
        raise ValueError(f"splits must contain exactly {names}")
    seen, group_seen = set(), set()
    for name in names:
        idx = splits[name]
        if not idx or any(not isinstance(i, (int, np.integer)) for i in idx):
            raise ValueError(f"{name} must contain integer dataset indices")
        if len(set(idx)) != len(idx) or min(idx) < 0 or max(idx) >= n:
            raise ValueError(f"Invalid/duplicate indices in {name}")
        if seen.intersection(idx):
            raise ValueError("Split leakage: overlapping dataset indices")
        seen.update(idx)
        if groups is not None:
            g = {str(groups[i]) for i in idx}
            if group_seen.intersection(g):
                raise ValueError("Split leakage: a simulation/movie occurs in multiple splits")
            group_seen.update(g)
    if seen != set(range(n)):
        raise ValueError("Splits must cover every dataset row exactly once")


def split_counts(n, fractions):
    """Return whole-group counts in train, validation, calibration, test order."""
    values = np.asarray(fractions, dtype=float)
    if (values.shape != (4,) or not np.isfinite(values).all()
            or (values <= 0).any() or not np.isclose(values.sum(), 1., atol=1e-8, rtol=0)):
        raise ValueError("Supply four positive split fractions that sum to one.")
    counts = [int(n * value) for value in values]
    counts[0] += n - sum(counts)
    if min(counts) < 1:
        raise ValueError(f"{n} independent groups cannot fill every split with the chosen fractions.")
    return counts


def make_splits(n, seed=50, groups=None, fractions=(.80, .05, .10, .05)):
    """Split whole groups in train, validation, calibration and test order."""
    if groups is None:
        groups = [str(i) for i in range(n)]
    if len(groups) != n:
        raise ValueError("One group ID is required per dataset row")
    groups = np.asarray(groups, dtype=str)
    unique = np.unique(groups)
    shuffled = np.random.default_rng(seed).permutation(unique)
    counts = split_counts(len(unique), fractions)
    splits, start = {}, 0
    for name, count in zip(("train", "validation", "calibration", "test"), counts):
        selected = shuffled[start:start + count]
        splits[name] = np.flatnonzero(np.isin(groups, selected)).tolist()
        start += count
    validate_splits(splits, n, groups)
    return splits
