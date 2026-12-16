#!/usr/bin/env python3

import argparse
import json
import math
from pathlib import Path

import numpy as np

from build_range_image import save_bin


def ray_directions(
    H: int,
    W: int,
    theta_center_deg: float,
    phi_center_deg: float,
    step_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    step_rad = math.radians(step_deg)
    th_c = math.radians(theta_center_deg)
    ph_c = math.radians(phi_center_deg)

    cols = np.arange(W, dtype=np.float64) - (W - 1) / 2.0
    rows = np.arange(H, dtype=np.float64) - (H - 1) / 2.0

    theta_1d = th_c + cols * step_rad
    phi_1d = ph_c - rows * step_rad
    theta, phi = np.meshgrid(theta_1d, phi_1d)

    cos_phi = np.cos(phi)
    dx = -cos_phi * np.cos(theta)
    dy = cos_phi * np.sin(theta)
    dz = np.sin(phi)
    return dx, dy, dz


def intersect_plane(
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    p0: tuple[float, float, float],
    normal: tuple[float, float, float],
) -> np.ndarray:
    nx, ny, nz = normal
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / norm, ny / norm, nz / norm

    num = p0[0] * nx + p0[1] * ny + p0[2] * nz
    den = dx * nx + dy * ny + dz * nz
    if np.any(den >= -1e-6) or num >= 0.0:
        raise ValueError("Il piano non e interamente frontale rispetto ai raggi dello scanner.")
    return num / den


def project_xyz_to_range_image(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    step_deg: float,
):
    x = x.ravel().astype(np.float64)
    y = y.ravel().astype(np.float64)
    z = z.ravel().astype(np.float64)

    horiz = np.hypot(x, y)
    r = np.hypot(horiz, z).astype(np.float32)
    theta = np.arctan2(y, -x)
    phi = np.arctan2(z, horiz)

    th_min = float(theta.min())
    th_max = float(theta.max())
    ph_min = float(phi.min())
    ph_max = float(phi.max())

    step_rad = math.radians(step_deg)
    inv_step = 1.0 / step_rad
    W = int(np.rint((th_max - th_min) * inv_step)) + 1
    H = int(np.rint((ph_max - ph_min) * inv_step)) + 1

    col = np.rint((theta - th_min) * inv_step).astype(np.int64)
    row = np.rint((ph_max - phi) * inv_step).astype(np.int64)
    if col.min() < 0 or col.max() >= W or row.min() < 0 or row.max() >= H:
        raise ValueError("Indice fuori griglia nella proiezione sintetica.")

    idx = row * W + col
    order = np.lexsort((r, idx))
    idx_s = idx[order]
    first = np.empty(idx_s.size, dtype=bool)
    first[0] = True
    first[1:] = idx_s[1:] != idx_s[:-1]
    sel = order[first]
    idx_sel = idx[sel]

    n_pix = H * W
    grid_x = np.zeros(n_pix, dtype=np.float32)
    grid_y = np.zeros(n_pix, dtype=np.float32)
    grid_z = np.zeros(n_pix, dtype=np.float32)
    grid_valid = np.zeros(n_pix, dtype=np.uint8)
    grid_rgb = np.full((n_pix, 3), 180, dtype=np.uint8)

    grid_x[idx_sel] = x[sel].astype(np.float32)
    grid_y[idx_sel] = y[sel].astype(np.float32)
    grid_z[idx_sel] = z[sel].astype(np.float32)
    grid_valid[idx_sel] = 1

    return (
        grid_x.reshape(H, W),
        grid_y.reshape(H, W),
        grid_z.reshape(H, W),
        grid_valid.reshape(H, W),
        grid_rgb.reshape(H, W, 3),
        th_min,
        ph_min,
        ph_max,
        step_rad,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data_bin/synthetics"))
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--step-deg", type=float, default=0.010)
    parser.add_argument("--noise-m", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    H = W = args.size
    theta_c_deg = 0.0
    phi_c_deg = 20.0
    p0 = (-700.0, 0.0, 700.0 * math.tan(math.radians(phi_c_deg)))

    dx, dy, dz = ray_directions(H, W, theta_c_deg, phi_c_deg, args.step_deg)
    rng = np.random.default_rng(args.seed)

    s45 = math.sqrt(0.5)
    geometries = [
        {
            "name": "vertical_90",
            "type": "plane",
            "normal": (1.0, 0.0, 0.0),
            "expected_dip_deg": 90.0,
        },
        {
            "name": "slab_45",
            "type": "plane",
            "normal": (s45, 0.0, s45),
            "expected_dip_deg": 45.0,
        },
        {
            "name": "overhang_120",
            "type": "plane",
            "normal": (math.sin(math.radians(120.0)), 0.0, math.cos(math.radians(120.0))),
            "expected_dip_deg": 120.0,
        },
        {
            "name": "dihedral_90",
            "type": "dihedral",
            "normal_left": (s45, s45, 0.0),
            "normal_right": (s45, -s45, 0.0),
            "expected_dip_deg": 90.0,
        },
        {
            "name": "oblique_75",
            "type": "plane",
            "normal": (math.cos(math.radians(75.0)), math.sin(math.radians(75.0)), 0.0),
            "expected_dip_deg": 90.0,
        },
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {}

    print(f"Generazione superfici sintetiche ({H}x{W}, passo {args.step_deg} deg, p0={tuple(round(v, 1) for v in p0)} m):")
    for geom in geometries:
        if geom["type"] == "plane":
            t_clean = intersect_plane(dx, dy, dz, p0, geom["normal"])
        else:
            t_left = intersect_plane(dx, dy, dz, p0, geom["normal_left"])
            t_right = intersect_plane(dx, dy, dz, p0, geom["normal_right"])
            t_clean = np.minimum(t_left, t_right)

        for variant, sigma in (("clean", 0.0), ("noisy5mm", args.noise_m)):
            if sigma > 0.0:
                t = t_clean + rng.normal(0.0, sigma, size=t_clean.shape)
            else:
                t = t_clean

            x = t * dx
            y = t * dy
            z = t * dz

            gx, gy, gz, gvalid, grgb, th_min, ph_min, ph_max, step_rad = (
                project_xyz_to_range_image(x, y, z, args.step_deg)
            )
            valid_count = int(np.count_nonzero(gvalid))
            if valid_count != H * W:
                raise RuntimeError(
                    f"{geom['name']}_{variant}: attesi {H*W} pixel validi, ottenuti {valid_count}"
                )

            fname = f"{geom['name']}_{variant}.bin"
            out_path = args.out_dir / fname
            mean_x, mean_y, mean_z = save_bin(
                out_path, gx, gy, gz, gvalid, grgb, th_min, ph_min, ph_max, step_rad
            )

            d_horiz = np.sqrt(
                np.diff(gx, axis=1) ** 2 + np.diff(gy, axis=1) ** 2 + np.diff(gz, axis=1) ** 2
            )
            med_ds = float(np.median(d_horiz))

            print(
                f"  {fname:<28s}  H={gx.shape[0]} W={gx.shape[1]}  "
                f"valid=100%  ds_horiz={med_ds*100:5.1f} cm  "
                f"mean=({mean_x:.1f}, {mean_y:.1f}, {mean_z:.1f})"
            )

            entry = {k: v for k, v in geom.items()}
            entry.update(
                {
                    "variant": variant,
                    "noise_m": sigma,
                    "H": int(gx.shape[0]),
                    "W": int(gx.shape[1]),
                    "median_ds_horiz_m": round(med_ds, 4),
                }
            )
            metadata[fname] = entry

    gt_path = args.out_dir / "ground_truth.json"
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nGround truth salvato in: {gt_path}")


if __name__ == "__main__":
    main()
