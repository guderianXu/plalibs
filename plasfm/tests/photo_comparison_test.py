"""Ensure the six-view evaluator matches measurements, not solver ordinals."""

import csv
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest


source = Path(sys.argv.pop(1))
scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location("evaluate_photos", scripts / "compare-photos.py")
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def rewrite(path, change):
    data = comparison.rows(path)
    change(data)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(data[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(data)


class CheckComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.case = Path(tmp.name)
        for file in source.glob("*.tsv"):
            shutil.copyfile(file, self.case / file.name)
        self.reference = comparison.HERE / "bare.json"

    def evaluate(self):
        return comparison.evaluate(self.case, self.reference, self.case / "evaluation")

    def test_track_numbers_are_not_correspondences(self):
        original = self.evaluate()
        ref = json.loads(self.reference.read_text(encoding="utf-8"))
        a, b = [str(row[0]) for row in ref["points"] if row[3] == 1][:2]
        swap = {a: b, b: a}

        def permute(rows):
            for row in rows:
                row["record"] = swap.get(row["record"], row["record"])

        for name in ("observations", "projections", "assembled", "points"):
            rewrite(self.case / (name + ".tsv"), permute)
        changed = self.evaluate()
        self.assertTrue(original["ordered_measurements_equal"])
        self.assertFalse(changed["ordered_measurements_equal"])
        self.assertEqual(original["matched"], changed["matched"])
        self.assertAlmostEqual(original["point_rmse"], changed["point_rmse"], places=14)

    def test_missing_projection(self):
        rewrite(self.case / "projections.tsv", lambda rows: rows.pop())
        with self.assertRaisesRegex(ValueError, "Missing observations"):
            self.evaluate()

    def test_aligned_cloud_and_holdout(self):
        summary = self.evaluate()
        self.assertLess(summary["held_out_center_rmse"], 2e-7)
        self.assertLess(summary["reference_spread_ratio"], 0.001)
        self.assertGreater(summary["reference_span"], 2)
        folder = self.case / "evaluation"
        header, records = (folder / "aligned.ply").read_text(encoding="ascii").split("end_header\n")
        self.assertIn("element vertex " + str(summary["points"]), header)
        with (folder / "points.csv").open(encoding="utf-8") as stream:
            points = list(csv.DictReader(stream))
        self.assertEqual(len(points), len(records.splitlines()))
        for row, point in zip(records.splitlines(), points):
            x, y, z, key = row.split()
            self.assertEqual(key, point["record"])
            self.assertEqual([float(x), float(y), float(z)], [float(point["aligned_" + a]) for a in "xyz"])

    def test_inconsistent_projection(self):
        rewrite(self.case / "projections.tsv", lambda rows: rows[0].update(error="999"))
        with self.assertRaisesRegex(ValueError, "Independent Brown projection failed"):
            self.evaluate()

    def test_reference_duplicates_do_not_count_as_unambiguous(self):
        original = self.evaluate()
        ref = json.loads(self.reference.read_text(encoding="utf-8"))
        point = next(p for p in ref["points"] if p[3] == 1)
        point[3] += 1
        self.reference = self.case / "edited.json"
        self.reference.write_text(json.dumps(ref), encoding="utf-8")
        self.assertEqual(self.evaluate()["unambiguous_points"], original["unambiguous_points"] - 1)


if __name__ == "__main__":
    unittest.main()
