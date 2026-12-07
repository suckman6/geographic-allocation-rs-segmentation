from __future__ import annotations

import math
import csv
import hashlib
import unittest
from collections import defaultdict
from pathlib import Path

from src.metrics.allocation import allocation_cv, budget_cardinality, effect_percentage_points


class FrozenInvariantTests(unittest.TestCase):
    def test_c02_ten_percent_cardinality(self) -> None:
        self.assertEqual(budget_cardinality(0.10, 6732), 673)

    def test_population_cv_includes_zero_count_group(self) -> None:
        cv = allocation_cv({"g1": 3, "g2": 1}, ["g1", "g2", "g3"])
        self.assertAlmostEqual(cv, math.sqrt(14) / 4, places=12)

    def test_effect_is_percentage_points(self) -> None:
        self.assertAlmostEqual(effect_percentage_points(0.70, 0.717), 1.7)

    def test_invalid_zero_mean_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            allocation_cv({}, ["g1", "g2"])

    def test_public_group_assignments_are_unique_within_protocol(self) -> None:
        path = Path(__file__).resolve().parents[1] / "data/group_definitions/group_split_membership.csv"
        seen: set[tuple[str, str, str, str]] = set()
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                key = (row["dataset"], row["protocol"], row["fold"], row["group_id"])
                self.assertNotIn(key, seen)
                seen.add(key)

    def test_public_subset_ids_are_safe_and_hashes_match(self) -> None:
        path = Path(__file__).resolve().parents[1] / "data/subset_manifests/selected_patch_ids.csv"
        records: dict[str, tuple[str, list[str]]] = {}
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                patch_id = row["patch_id"]
                self.assertTrue(patch_id)
                self.assertNotIn("/", patch_id)
                self.assertNotIn("\\", patch_id)
                source = row["source_record"]
                self.assertFalse(source.startswith(("/", "\\")))
                self.assertNotIn(":\\", source)
                if source not in records:
                    records[source] = (row["subset_sha256"], [])
                digest, ids = records[source]
                self.assertEqual(digest, row["subset_sha256"])
                ids.append(patch_id)
        self.assertGreater(len(records), 0)
        for digest, ids in records.values():
            self.assertEqual(len(ids), len(set(ids)))
            ordered = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
            sorted_ids = hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()
            self.assertIn(digest, {ordered, sorted_ids})


if __name__ == "__main__":
    unittest.main()
