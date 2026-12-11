"""Run without ML dependencies: python -m unittest discover -s tests -p test_reproduce.py."""
import hashlib
import csv
import json
from pathlib import Path
import tempfile
import unittest

from scripts.reproduce import recompute_results, verify_assets


class FrozenAssetsTest(unittest.TestCase):
    def test_detects_missing_and_changed_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "reproducibility").mkdir()
            content = b"frozen research input"
            (root / "input.bin").write_bytes(content)
            manifest = {"files": {"input.bin": hashlib.sha256(content).hexdigest()}}
            (root / "reproducibility/manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(verify_assets(root), [])
            (root / "input.bin").write_bytes(b"changed")
            self.assertEqual(verify_assets(root), ["SHA256 mismatch: input.bin"])
            (root / "input.bin").unlink()
            self.assertEqual(verify_assets(root), ["Missing: input.bin"])


class ScoreReplayTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.folder = self.root / "results/coherent_daily_v7"
        self.folder.mkdir(parents=True)
        base = {"dataset": "canada", "period": "test2025", "model": "test_model", "level": "D"}
        self.seeds = [dict(base, seed=seed, mae=value, rmse=value, mape=value)
                      for seed, value in zip([42, 123, 456], [1, 2, 3])]
        self.means = [dict(base, mae_mean=2, mae_std=1, rmse_mean=2, rmse_std=1,
                           mape_mean=2, mape_std=1)]

    def write(self):
        for name, rows in [("metrics_by_seed.csv", self.seeds), ("metrics_mean_std.csv", self.means)]:
            with (self.folder / name).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    def test_recomputes_mean_and_sample_standard_deviation(self):
        self.write()
        self.assertEqual(len(recompute_results(self.root)), 1)

    def test_rejects_changed_published_score(self):
        self.means[0]["mae_mean"] = 1.5
        self.write()
        with self.assertRaisesRegex(ValueError, "Aggregate mismatch"):
            recompute_results(self.root)

    def test_rejects_missing_seed(self):
        self.seeds.pop()
        self.write()
        with self.assertRaisesRegex(ValueError, "Incomplete seed"):
            recompute_results(self.root)

    def test_rejects_duplicate_seed(self):
        self.seeds.append(self.seeds[0])
        self.write()
        with self.assertRaisesRegex(ValueError, "Duplicate seed"):
            recompute_results(self.root)

    def test_rejects_unmatched_table_groups(self):
        self.means[0]["period"] = "test2024"
        self.write()
        with self.assertRaisesRegex(ValueError, "score groups differ"):
            recompute_results(self.root)


if __name__ == "__main__":
    unittest.main()
