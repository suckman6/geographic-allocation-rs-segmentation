"""Reference selector components for local Train data and embeddings."""
from collections import defaultdict
import hashlib
import random
from typing import Any

import numpy as np

CLASS_IDS = (0, 1, 2, 3, 4)

def group_records(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["geographic_group_id"]].append(record)
    return {group_id: sorted(items, key=lambda item: item["patch_id"]) for group_id, items in sorted(grouped.items())}


def balanced_group_quotas(records: list[dict[str, Any]], budget: int) -> dict[str, int]:
    grouped = group_records(records)
    if budget < len(grouped):
        raise RuntimeError("Subset budget is smaller than the number of Train geographic groups")
    base_quota, remainder = divmod(budget, len(grouped))
    quotas = {group_id: base_quota for group_id in grouped}
    for group_id in sorted(grouped)[:remainder]:
        quotas[group_id] += 1
    if any(value <= 0 for value in quotas.values()) or sum(quotas.values()) != budget:
        raise RuntimeError(f"Invalid balanced geographic-group quotas: {quotas}")
    return quotas


def stable_seed(seed: int, group_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{group_id}".encode()).hexdigest()
    return int(digest[:8], 16)


def farthest_first(
    records: list[dict[str, Any]], feature_rows: dict[str, np.ndarray], budget: int
) -> list[dict[str, Any]]:
    if budget >= len(records):
        return list(records)
    matrix = np.asarray([feature_rows[record["patch_id"]] for record in records], dtype=np.float32)
    centroid = matrix.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
    first = int(np.argmax(matrix @ centroid))
    selected_positions = [first]
    min_distance = 1.0 - (matrix @ matrix[first])
    min_distance[first] = -np.inf
    for _ in range(1, budget):
        position = int(np.argmax(min_distance))
        selected_positions.append(position)
        distance = 1.0 - (matrix @ matrix[position])
        min_distance = np.minimum(min_distance, distance)
        min_distance[position] = -np.inf
    return [records[position] for position in selected_positions]


def select_records(
    method: str,
    train_records: list[dict[str, Any]],
    budget: int,
    seed: int,
    feature_rows: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    ordered = sorted(train_records, key=lambda item: item["patch_id"])
    if method == "random":
        rng = random.Random(seed)
        return [ordered[index] for index in sorted(rng.sample(range(len(ordered)), budget))]
    if method == "feature_kcenter":
        return farthest_first(ordered, feature_rows, budget)
    quotas = balanced_group_quotas(ordered, budget)
    grouped = group_records(ordered)
    if method == "ssr":
        selected: list[dict[str, Any]] = []
        for group_id, items in grouped.items():
            rng = random.Random(stable_seed(seed, group_id))
            positions = sorted(rng.sample(range(len(items)), quotas[group_id]))
            selected.extend(items[position] for position in positions)
        return sorted(selected, key=lambda item: item["patch_id"])
    if method == "ssr_feature_kcenter":
        selected = []
        for group_id, items in grouped.items():
            selected.extend(farthest_first(items, feature_rows, quotas[group_id]))
        return sorted(selected, key=lambda item: item["patch_id"])
    raise ValueError(f"Unknown method: {method}")


def class_vector(record: dict[str, Any]) -> np.ndarray:
    return np.asarray([int(record["class_histogram"]["counts"][str(index)]) for index in CLASS_IDS], dtype=np.float64)


def class_histogram(records: list[dict[str, Any]]) -> np.ndarray:
    if not records:
        return np.zeros(len(CLASS_IDS), dtype=np.float64)
    return np.sum([class_vector(record) for record in records], axis=0)


def class_proportions(histogram: np.ndarray) -> np.ndarray:
    return histogram / max(float(np.sum(histogram)), 1.0)


def farthest_first_order(records: list[dict[str, Any]], feature_rows: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    ordered = sorted(records, key=lambda item: item["patch_id"])
    matrix = np.asarray([feature_rows[record["patch_id"]] for record in ordered], dtype=np.float32)
    centroid = matrix.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
    first = int(np.argmax(matrix @ centroid))
    selected = [first]
    min_distance = 1.0 - matrix @ matrix[first]
    min_distance[first] = -np.inf
    for _ in range(1, len(ordered)):
        position = int(np.argmax(min_distance))
        selected.append(position)
        distance = 1.0 - matrix @ matrix[position]
        min_distance = np.minimum(min_distance, distance)
        min_distance[position] = -np.inf
    return [ordered[position] for position in selected]


def cm_feature_select(records: list[dict[str, Any]], feature_rows: dict[str, np.ndarray], target_histogram: np.ndarray, budget: int, pool_size: int, rank_penalty: float) -> list[dict[str, Any]]:
    ordering = farthest_first_order(records, feature_rows)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    current = np.zeros(len(CLASS_IDS), dtype=np.float64)
    target = class_proportions(target_histogram)
    for _ in range(budget):
        pool: list[tuple[int, dict[str, Any]]] = []
        for rank, candidate in enumerate(ordering):
            if candidate["patch_id"] not in selected_ids:
                pool.append((rank, candidate))
                if len(pool) >= pool_size:
                    break
        if not pool:
            raise RuntimeError("CM-Feature candidate pool exhausted")
        scored = []
        for rank, candidate in pool:
            candidate_prop = class_proportions(current + class_vector(candidate))
            class_distance = float(np.sum(np.abs(candidate_prop - target)))
            rank_fraction = rank / max(len(ordering) - 1, 1)
            score = class_distance + rank_penalty * rank_fraction
            scored.append((score, rank, candidate["patch_id"], candidate))
        _, chosen_rank, _, chosen = min(scored, key=lambda item: (item[0], item[1], item[2]))
        selected.append(chosen)
        selected_ids.add(chosen["patch_id"])
        current += class_vector(chosen)
    return sorted(selected, key=lambda item: item["patch_id"])
