"""CPU-only tests of the fixed BCC lattice and chunk accumulator."""

import itertools
import unittest

import numpy as np

from tiling import box
from bcc import centres, run, weights, workload


class TestBCC(unittest.TestCase):
    def test_coverage(self):
        t = np.arange(96)
        a = np.minimum(t, 96 - t) ** 2
        b = (t - 48) ** 2
        left = a[:, None, None] + a[None, :, None] + a[None, None, :]
        right = b[:, None, None] + b[None, :, None] + b[None, None, :]
        self.assertEqual(int(np.minimum(left, right).max()), 2880)

    def test_enumeration(self):
        rng = np.random.default_rng(4917)
        for n in range(24):
            lo = rng.integers(0, 320, size=3)
            hi = lo + rng.integers(1, 120, size=3)
            for radius in (64, 80):
                pos = np.array(
                    [
                        t
                        for p in (0, 48)
                        for t in itertools.product(range(p - 96, 600, 96), repeat=3)
                    ]
                )
                d = pos - np.clip(pos, lo, hi - 1)
                expected = set(map(tuple, pos[np.square(d).sum(1) < radius**2]))
                observed = list(map(tuple, centres(lo, hi, radius)))
                self.assertEqual(len(observed), len(expected))
                self.assertEqual(set(observed), expected)
                self.assertEqual(workload(lo, hi, radius), len(expected))

    def test_normalization(self):
        p = np.random.default_rng(717).integers(0, 96, size=(7000, 3))
        for radius in (64, 80):
            table = weights(radius)
            sums = np.zeros(len(p))
            for phase in (0, 48):
                for off in itertools.product(range(phase - 96, 192, 96), repeat=3):
                    delta = p - off
                    take = np.square(delta).sum(1) < radius**2
                    coords = delta[take] + radius - 1
                    sums[take] += table[tuple(coords.T)]
            np.testing.assert_allclose(sums, 1.0, rtol=0.0, atol=1.0e-7)
            self.assertFalse(table.flags.writeable)

    def test_taper(self):
        # Independent direct calculation at fixed and random native points.
        rng = np.random.default_rng(12881)
        w = weights(80)
        for pos in [
            (0, 0, 0),
            (24, 48, 0),
            (42, 41, 40),
            (54, 0, 0),
            (79, 0, 0),
            *rng.integers(0, 96, size=(144, 3)),
        ]:
            delta = np.array(
                [
                    np.array(pos) - c
                    for k in (0, 48)
                    for c in itertools.product(range(k - 96, 192, 96), repeat=3)
                ]
            )
            r = np.linalg.norm(delta, axis=1)
            use = r < 80
            raw = np.where(r[use] <= 54, 1.0, np.cos(np.pi * (r[use] - 54) / 52.0) ** 2)
            self.assertEqual(raw.max(), 1.0)
            np.testing.assert_allclose(
                w[tuple((delta[use] + 79).T)], raw / raw.sum(), rtol=2.0e-6, atol=1.0e-9
            )

    def test_accumulator_and_boundaries(self):
        # The ROI crosses a chunk boundary, its input support includes
        # negative and out-of-volume positions, and the cache evicts chunks.
        a = np.full((116, 98, 111), 127, np.uint8)
        lo, hi = box(a.shape, (38, 108), (33, 98, 62, 111))
        roi = np.zeros(a.shape, bool)
        roi[38:108, 33:98, 62:111] = True
        for rad, typ in [(64, np.float32), (80, np.uint16)]:
            out = np.zeros(a.shape, typ)
            tile = np.full((2 * rad - 1,) * 3, 0.537, "f")

            def predict(cube, centre):
                self.assertEqual(cube.shape, (256,) * 3)
                return tile

            stats = run(a, out, lo, hi, predict, rad, log_interval=0, cache=1)
            self.assertEqual(stats["tiles"], stats["inferred"])
            self.assertTrue((out[~roi] == 0).all())
            if typ == np.float32:
                np.testing.assert_allclose(out[roi], 0.537, rtol=0, atol=3.0e-7)
            else:
                np.testing.assert_allclose(out[roi] / 65535.0, 0.537, rtol=0, atol=5 / 65535)

    def test_empty_is_zero(self):
        a = np.zeros((45, 4, 28), np.uint8)
        out = np.zeros(a.shape, np.uint16)
        lo, hi = box(a.shape)

        def fail(*_):
            raise ArithmeticError("no need to run the model on zero cubes")

        stats = run(a, out, lo, hi, fail, 64, log_interval=0)
        self.assertEqual(stats["tiles"], stats["empty"])
        self.assertEqual(stats["inferred"], 0)
        self.assertFalse(out.any())


if __name__ == "__main__":
    unittest.main()
