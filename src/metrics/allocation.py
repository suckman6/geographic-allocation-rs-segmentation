"""Small, dependency-free helpers for frozen allocation summaries."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping


def budget_cardinality(fraction: float, n_train: int) -> int:
    """Return the frozen selector budget, using Python's ``round`` semantics."""
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("fraction must be finite and in (0, 1]")
    if n_train < 0:
        raise ValueError("n_train must be non-negative")
    return int(round(fraction * n_train))


def allocation_cv(
    selected_counts: Mapping[str, int | float],
    operational_groups: Iterable[str],
) -> float:
    """Population CV across all operational groups, including zero-count groups."""
    groups = tuple(operational_groups)
    if not groups or len(set(groups)) != len(groups):
        raise ValueError("operational_groups must be non-empty and unique")
    values = []
    for group in groups:
        count = float(selected_counts.get(group, 0))
        if not math.isfinite(count) or count < 0:
            raise ValueError(f"invalid selected count for {group!r}")
        values.append(count)
    mean = sum(values) / len(values)
    if mean <= 0:
        raise ValueError("allocation CV is undefined when the mean count is zero")
    population_variance = sum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(population_variance) / mean


def effect_percentage_points(reference: float, comparison: float) -> float:
    """Convert a difference between fractional scores to percentage points."""
    if not math.isfinite(reference) or not math.isfinite(comparison):
        raise ValueError("scores must be finite")
    return 100.0 * (comparison - reference)
