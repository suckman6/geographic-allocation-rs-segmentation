"""Descriptive resampling helper for the four-fold comparison."""
import numpy as np

def nested_bootstrap(by_fold: dict[str, dict[str, list[float]]], metric: str, rng: np.random.Generator, reps: int = 10000) -> tuple[float, float]:
    folds = list(by_fold)
    values = np.empty(reps, dtype=float)
    for index in range(reps):
        sampled_fold_indexes = rng.integers(0, len(folds), size=len(folds))
        sampled_values = []
        for fold_index in sampled_fold_indexes:
            fold_values = by_fold[folds[int(fold_index)]][metric]
            sampled_seed_indexes = rng.integers(0, len(fold_values), size=len(fold_values))
            sampled_values.extend(fold_values[int(seed_index)] for seed_index in sampled_seed_indexes)
        values[index] = float(np.mean(sampled_values))
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))
