"""Local CPU regression checks for ROI semantics and input provenance."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import io
import numpy as np
from bcc import centres, workload, RADIUS, run
from tiling import box, cube
from volume import read_axis
from prepare import AXES, acquire_axis


class TestVolume(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(len(AXES), 13)
        self.assertEqual(len(set(line["scan"] for line in AXES.values())), 13)
        for key, item in AXES.items():
            self.assertTrue(item["url"].endswith("_umbilicus.json"))
            self.assertIn(key + "_" + item["scan"] + "_finder-v2", item["url"])
            self.assertTrue(item["volume"].startswith(item["scan"] + "-"))
            self.assertEqual(len(bytes.fromhex(item["sha256"])), 32)
            self.assertLessEqual(item["pitch_um"] * 256.0, 2500.0)
        self.assertEqual(AXES["PHerc1545"]["shape_zyx"][0], 20961)

    def test_planner(self):
        total = 0
        for line in AXES.values():
            shape = line["shape_zyx"]
            lo, hi = box(shape, (2 * shape[0] // 3, shape[0]))
            total += workload(lo, hi, RADIUS)
        self.assertEqual(total, 14468021)

    def test_no_remote_access_on_bad_local_axis(self):
        with TemporaryDirectory() as td, patch("urllib.request.urlopen") as req:
            p = Path(td) / "PHerc1545.json"
            p.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                acquire_axis("PHerc1545", p.parent)
            self.assertEqual(p.read_bytes(), b"wrong")
            req.assert_not_called()

    def test_corrupt_response_is_not_installed(self):
        with (
            TemporaryDirectory() as td,
            patch("urllib.request.urlopen", return_value=io.BytesIO(b"wrong")),
        ):
            with self.assertRaises(ValueError):
                acquire_axis("PHerc1447", Path(td))
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_duplicated_or_invalid_points(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "line.json"
            for xyz in [[], [0], [1, 1], [0, np.nan]]:
                p.write_text(json.dumps({"control_points": [dict(x=1, y=4, z=z) for z in xyz]}))
                with self.assertRaises(ValueError):
                    read_axis(p)

    def test_outside_crop_is_invisible(self):
        full = np.zeros((300, 268, 262), dtype="u1")
        c = np.array([139, 128, 134])
        a = cube(full, c).copy()
        full[267:, :, :] = 1
        full[:11, :, :] = 2
        full[:, 256:, :] = 3
        full[:, :, :6] = 4
        np.testing.assert_array_equal(a, cube(full, c))
        full[266, 255, 261] = 113
        self.assertEqual(int(cube(full, c)[-1, -1, -1]), 113)

    def test_negative_centres_and_global_phase(self):
        # A dense parent ROI and a cut-out use identical contributing centres.
        lo, hi = box((360, 340, 330))
        pos = np.asarray([0, 5, 4])
        selected = [c for c in centres(lo, hi, RADIUS) if (c - pos) @ (c - pos) < RADIUS**2]
        found = list(centres(pos, pos + 1, RADIUS))
        self.assertEqual(set(map(tuple, found)), set(map(tuple, selected)))
        self.assertTrue(any(np.min(t) < 0 for t in found))

    def test_invalid_predictions(self):
        a = np.ones((4, 2, 3), "u1")
        for v in [-0.1, 1.1, np.nan]:

            def bad(_crop, _centre):
                return np.full((2 * RADIUS - 1,) * 3, v, "f")

            with self.assertRaises(ValueError):
                run(a, np.zeros_like(a, dtype="f"), *box(a.shape), bad, RADIUS, log_interval=0)


if __name__ == "__main__":
    unittest.main()
