import math
import sys
import tempfile
import unittest
from pathlib import Path

import laspy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preprocessing"))
from build_range_image import pass1_bounds, pass2_project


def _write_synthetic_las(
    path: Path,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    r_u8: np.ndarray,
    g_u8: np.ndarray,
    b_u8: np.ndarray,
) -> None:
    hdr = laspy.LasHeader(point_format=2, version="1.3")
    hdr.scales = np.array([1e-4, 1e-4, 1e-4])
    hdr.offsets = np.array([float(x.min()), float(y.min()), float(z.min())])
    las = laspy.LasData(hdr)
    las.x = x
    las.y = y
    las.z = z
    las.red = r_u8.astype(np.uint16) << 8
    las.green = g_u8.astype(np.uint16) << 8
    las.blue = b_u8.astype(np.uint16) << 8
    las.write(path)


def _spherical_to_xyz(r: np.ndarray, theta: np.ndarray, phi: np.ndarray):
    horiz = r * np.cos(phi)
    x = -horiz * np.cos(theta)
    y = horiz * np.sin(theta)
    z = r * np.sin(phi)
    return x, y, z


class TestBuildRangeImage(unittest.TestCase):
    def test_native_grid_jitter_zero_aliasing_and_bounds(self) -> None:
        rng = np.random.default_rng(42)
        step_deg = 0.010
        step_rad = math.radians(step_deg)
        inv_step = 1.0 / step_rad

        ny, nx = 60, 80
        th_base = math.radians(-5.0) + np.arange(nx) * step_rad
        ph_base = math.radians(15.0) + np.arange(ny) * step_rad
        th_grid, ph_grid = np.meshgrid(th_base, ph_base)

        th = th_grid.ravel() + rng.normal(0.0, 0.02 * step_rad, size=nx * ny)
        ph = ph_grid.ravel() + rng.normal(0.0, 0.02 * step_rad, size=nx * ny)
        r = np.full(nx * ny, 700.0, dtype=np.float64)

        x, y, z = _spherical_to_xyz(r, th, ph)
        self.assertTrue(np.all(z > 30.0))
        self.assertTrue(np.all(np.hypot(x, y) > 400.0))

        r_u8 = np.full(nx * ny, 120, dtype=np.uint8)
        g_u8 = np.full(nx * ny, 150, dtype=np.uint8)
        b_u8 = np.full(nx * ny, 180, dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmp_dir:
            las_path = Path(tmp_dir) / "synth_grid.las"
            _write_synthetic_las(las_path, x, y, z, r_u8, g_u8, b_u8)

            total_pts, wall_pts, th_min, th_max, ph_min, ph_max = pass1_bounds(
                las_path, z_min=30.0, r_horiz_min=400.0, chunk_size=2000
            )
            self.assertEqual(total_pts, nx * ny)
            self.assertEqual(wall_pts, nx * ny)

            W = int(np.rint((th_max - th_min) * inv_step)) + 1
            H = int(np.rint((ph_max - ph_min) * inv_step)) + 1

            gx, gy, gz, gvalid, grgb, hit_count = pass2_project(
                las_path,
                z_min=30.0,
                r_horiz_min=400.0,
                chunk_size=2000,
                H=H,
                W=W,
                theta_min=th_min,
                phi_max=ph_max,
                inv_step=inv_step,
            )

        self.assertTrue(np.any(gvalid[:, W - 1] == 1))
        self.assertTrue(np.any(gvalid[H - 1, :] == 1))

        center_hits = hit_count[2:-2, 2:-2]
        self.assertEqual(np.count_nonzero(center_hits == 0), 0)
        self.assertEqual(np.count_nonzero(center_hits >= 2), 0)
        self.assertTrue(np.all(gvalid[2:-2, 2:-2] == 1))

    def test_zbuffer_same_chunk_keeps_min_r_xyz_and_rgb(self) -> None:
        step_rad = math.radians(0.010)
        inv_step = 1.0 / step_rad

        th0, ph0 = 0.0, math.radians(20.0)
        th_list = np.array(
            [
                th0 - 2 * step_rad,
                th0 + 2 * step_rad,
                th0,
                th0,
                th0 + step_rad,
                th0 + step_rad,
            ],
            dtype=np.float64,
        )
        ph_list = np.array(
            [ph0 - 2 * step_rad, ph0 + 2 * step_rad, ph0, ph0, ph0, ph0],
            dtype=np.float64,
        )
        r_list = np.array([700.0, 700.0, 600.0, 750.0, 800.0, 550.0], dtype=np.float64)
        x, y, z = _spherical_to_xyz(r_list, th_list, ph_list)

        r_u8 = np.array([10, 20, 111, 222, 55, 77], dtype=np.uint8)
        g_u8 = np.array([11, 21, 112, 223, 56, 78], dtype=np.uint8)
        b_u8 = np.array([12, 22, 113, 224, 57, 79], dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmp_dir:
            las_path = Path(tmp_dir) / "zbuf.las"
            _write_synthetic_las(las_path, x, y, z, r_u8, g_u8, b_u8)

            _, wall_pts, th_min, th_max, ph_min, ph_max = pass1_bounds(
                las_path, z_min=30.0, r_horiz_min=400.0, chunk_size=1000
            )
            self.assertEqual(wall_pts, 6)

            W = int(np.rint((th_max - th_min) * inv_step)) + 1
            H = int(np.rint((ph_max - ph_min) * inv_step)) + 1

            gx, gy, gz, gvalid, grgb, hit_count = pass2_project(
                las_path,
                z_min=30.0,
                r_horiz_min=400.0,
                chunk_size=1000,
                H=H,
                W=W,
                theta_min=th_min,
                phi_max=ph_max,
                inv_step=inv_step,
            )

        col1 = int(np.rint((th0 - th_min) * inv_step))
        row1 = int(np.rint((ph_max - ph0) * inv_step))
        self.assertEqual(hit_count[row1, col1], 2)
        self.assertEqual(gvalid[row1, col1], 1)
        self.assertTrue(np.isclose(gx[row1, col1], x[2], atol=1e-2))
        self.assertTrue(np.isclose(gy[row1, col1], y[2], atol=1e-2))
        self.assertTrue(np.isclose(gz[row1, col1], z[2], atol=1e-2))
        self.assertEqual(tuple(grgb[row1, col1]), (111, 112, 113))

        col2 = int(np.rint((th0 + step_rad - th_min) * inv_step))
        row2 = row1
        self.assertEqual(hit_count[row2, col2], 2)
        self.assertEqual(gvalid[row2, col2], 1)
        self.assertTrue(np.isclose(gx[row2, col2], x[5], atol=1e-2))
        self.assertTrue(np.isclose(gy[row2, col2], y[5], atol=1e-2))
        self.assertTrue(np.isclose(gz[row2, col2], z[5], atol=1e-2))
        self.assertEqual(tuple(grgb[row2, col2]), (77, 78, 79))

    def test_out_of_bounds_raises_value_error(self) -> None:
        step_rad = math.radians(0.010)
        inv_step = 1.0 / step_rad

        th = np.array([0.0, 5.0 * step_rad], dtype=np.float64)
        ph = np.array([math.radians(20.0), math.radians(20.0)], dtype=np.float64)
        r = np.array([700.0, 700.0], dtype=np.float64)
        x, y, z = _spherical_to_xyz(r, th, ph)
        rgb = np.zeros(2, dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmp_dir:
            las_path = Path(tmp_dir) / "oob.las"
            _write_synthetic_las(las_path, x, y, z, rgb, rgb, rgb)

            with self.assertRaisesRegex(ValueError, "Indice fuori griglia"):
                pass2_project(
                    las_path,
                    z_min=30.0,
                    r_horiz_min=400.0,
                    chunk_size=100,
                    H=5,
                    W=3,
                    theta_min=0.0,
                    phi_max=math.radians(20.0),
                    inv_step=inv_step,
                )


if __name__ == "__main__":
    unittest.main()
