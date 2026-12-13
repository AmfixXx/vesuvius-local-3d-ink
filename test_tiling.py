"""Offline tests of projection, border handling and exact global phase placement.
No scroll scans, neural weights or GPU required. Run with python -m unittest -v.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from tiling import box, cube, sign_rule, slices, choose_frame
from volume import read_axis


class TestTiling(unittest.TestCase):
    def test_boxes(self):
        full = (11, 15, 9)
        lo, hi = box(full)
        np.testing.assert_array_equal(lo, [0, 0, 0])
        np.testing.assert_array_equal(hi, full)
        lo, hi = box(full, (1, 9), (2, 12, 5, 7))
        np.testing.assert_array_equal(lo, [1, 2, 5])
        np.testing.assert_array_equal(hi, [9, 12, 7])
        for args in [((0, 12),), ((9, 9),), ((7, 3),), ((-1, 9),), (None, (0, 15, 0, 10))]:
            with self.assertRaises(ValueError):
                box(full, *args)

    def test_padding(self):
        a = np.arange(120, dtype="u1").reshape(6, 5, 4)
        for c in [[0, 0, 0], [32, -24, 8], [-16, 80, 48]]:
            crop = cube(a, np.asarray(c))
            self.assertEqual(crop.shape, (256,) * 3)
            start = 128 - np.array(c)
            np.testing.assert_array_equal(crop[slices(start, start + a.shape)], a)
            self.assertEqual(int(crop.sum()), int(a.sum()))

    def test_quarter_turn(self):
        for dim in [1, 2]:
            t = np.arange(256).astype("f")
            a = (100 + 55 * np.cos(t * 0.32)).astype("u1")
            shape = [1, 1, 1]
            shape[dim] = 256
            data = np.broadcast_to(a.reshape(shape), (256,) * 3)
            for s in [-1, 1]:
                v = np.eye(3)[dim] * s
                r = choose_frame(data, v)
                np.testing.assert_allclose(r @ r.T, np.eye(3), atol=2e-6)
                np.testing.assert_allclose(r[0], v, atol=2e-6)
                np.testing.assert_allclose(np.cross(r[1], r[0]), r[2], atol=2e-6)

    def test_direction(self):
        self.assertEqual(sign_rule(0.65, -1.0), 1)
        self.assertEqual(sign_rule(-0.66, 1.0), -1)
        self.assertEqual(sign_rule(0.46, -0.08), -1)
        self.assertEqual(sign_rule(-0.46, 0.02), 1)
        self.assertEqual(sign_rule(-0.33, 0), -1)
        self.assertEqual(sign_rule(0, 0), 1)

    def test_axis_order(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "line.json"
            pts = [dict(x=4, y=8, z=11), dict(x=8, y=2, z=2)]
            p.write_text(json.dumps(dict(control_points=pts)))
            np.testing.assert_array_equal(read_axis(p), [[2, 2, 8], [11, 8, 4]])
            pts[0]["z"] = 2
            p.write_text(json.dumps(dict(control_points=pts)))
            with self.assertRaises(ValueError):
                read_axis(p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
