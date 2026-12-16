#!/usr/bin/env python3
"""
Fase 0 — Ispezione della nuvola di punti LiDAR (.las) di El Capitan.

Legge il file in chunk (basso consumo RAM) per estrarre:
- Metadati dell'header LAS e dimensioni disponibili
- Range reali di X, Y, Z, distanza r dallo scanner (0,0,0) e canali RGB
- Range angolari in proiezione sferica centrata su -X:
    theta = atan2(y, -x)   (azimut)
    phi   = atan2(z, sqrt(x^2 + y^2))   (elevazione)
- Stima della dimensione nativa della Range Image alla risoluzione 0.010 deg
"""

import argparse
import math
import time
from pathlib import Path

import laspy
import numpy as np


def inspect_las(las_path: Path, chunk_size: int = 2_000_000, sample_stride: int = 20) -> None:
    t0 = time.perf_counter()

    with laspy.open(las_path) as reader:
        hdr = reader.header
        total_pts = hdr.point_count
        dims = list(hdr.point_format.dimension_names)

        print("=== HEADER LAS ===")
        print(f"File:          {las_path}")
        print(f"Versione LAS:  {hdr.version}")
        print(f"Point format:  {hdr.point_format.id}")
        print(f"Punti totali:  {total_pts:,}")
        print(f"Scale (XYZ):   {hdr.scales}")
        print(f"Offset (XYZ):  {hdr.offsets}")
        print(f"Bounds header: X=[{hdr.mins[0]:.3f}, {hdr.maxs[0]:.3f}] "
              f"Y=[{hdr.mins[1]:.3f}, {hdr.maxs[1]:.3f}] "
              f"Z=[{hdr.mins[2]:.3f}, {hdr.maxs[2]:.3f}]")
        print(f"Dimensioni:    {', '.join(dims)}")

        has_rgb = all(c in dims for c in ("red", "green", "blue"))
        has_intensity = "intensity" in dims

        # Statistiche esatte su tutti i punti
        x_min = y_min = z_min = math.inf
        x_max = y_max = z_max = -math.inf
        r_min = math.inf
        r_max = -math.inf
        th_min = ph_min = math.inf
        th_max = ph_max = -math.inf
        x_pos_count = 0
        rgb_max = [0, 0, 0]
        rgb_min = [65535, 65535, 65535]
        int_min, int_max = 65535, 0

        # Sottocampionamento regolare per percentili (evita di tenere 59M float64 in RAM)
        th_samples = []
        ph_samples = []
        r_samples = []

        processed = 0
        for chunk in reader.chunk_iterator(chunk_size):
            x = np.asarray(chunk.x, dtype=np.float64)
            y = np.asarray(chunk.y, dtype=np.float64)
            z = np.asarray(chunk.z, dtype=np.float64)

            x_min = min(x_min, float(x.min()))
            x_max = max(x_max, float(x.max()))
            y_min = min(y_min, float(y.min()))
            y_max = max(y_max, float(y.max()))
            z_min = min(z_min, float(z.min()))
            z_max = max(z_max, float(z.max()))
            x_pos_count += int(np.count_nonzero(x >= 0.0))

            horiz = np.hypot(x, y)
            r = np.hypot(horiz, z)
            theta = np.degrees(np.arctan2(y, -x))
            phi = np.degrees(np.arctan2(z, horiz))

            r_min = min(r_min, float(r.min()))
            r_max = max(r_max, float(r.max()))
            th_min = min(th_min, float(theta.min()))
            th_max = max(th_max, float(theta.max()))
            ph_min = min(ph_min, float(phi.min()))
            ph_max = max(ph_max, float(phi.max()))

            th_samples.append(theta[::sample_stride].astype(np.float32))
            ph_samples.append(phi[::sample_stride].astype(np.float32))
            r_samples.append(r[::sample_stride].astype(np.float32))

            if has_rgb:
                for i, ch in enumerate((chunk.red, chunk.green, chunk.blue)):
                    arr = np.asarray(ch)
                    rgb_min[i] = min(rgb_min[i], int(arr.min()))
                    rgb_max[i] = max(rgb_max[i], int(arr.max()))

            if has_intensity:
                iarr = np.asarray(chunk.intensity)
                int_min = min(int_min, int(iarr.min()))
                int_max = max(int_max, int(iarr.max()))

            processed += len(x)

    th_s = np.concatenate(th_samples)
    ph_s = np.concatenate(ph_samples)
    r_s = np.concatenate(r_samples)

    q_levels = [0.05, 0.5, 1.0, 5.0, 50.0, 95.0, 99.0, 99.5, 99.95]
    th_q = np.percentile(th_s, q_levels)
    ph_q = np.percentile(ph_s, q_levels)
    r_q = np.percentile(r_s, [1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0])

    print("\n=== STATISTICHE ESATTE (TUTTI I PUNTI) ===")
    print(f"Punti letti:   {processed:,}")
    print(f"X [m]:         [{x_min:.3f}, {x_max:.3f}]  (punti con X >= 0: {x_pos_count:,})")
    print(f"Y [m]:         [{y_min:.3f}, {y_max:.3f}]")
    print(f"Z [m]:         [{z_min:.3f}, {z_max:.3f}]")
    print(f"Distanza r[m]: [{r_min:.3f}, {r_max:.3f}]")
    print(f"Theta [deg]:   [{th_min:.4f}, {th_max:.4f}]  (span = {th_max - th_min:.4f} deg)")
    print(f"Phi   [deg]:   [{ph_min:.4f}, {ph_max:.4f}]  (span = {ph_max - ph_min:.4f} deg)")

    if has_rgb:
        scale_hint = "uint16 (0..65535 -> >> 8)" if max(rgb_max) > 255 else "uint8 (0..255)"
        print(f"RGB min/max:   R=[{rgb_min[0]},{rgb_max[0]}] "
              f"G=[{rgb_min[1]},{rgb_max[1]}] B=[{rgb_min[2]},{rgb_max[2]}]  ({scale_hint})")
    if has_intensity:
        print(f"Intensity:     [{int_min}, {int_max}]")

    print(f"\n=== PERCENTILI (campione 1:{sample_stride}, {len(th_s):,} punti) ===")
    print("Percentili:   " + "  ".join(f"{q:>6.2f}%" for q in q_levels))
    print("Theta [deg]:  " + "  ".join(f"{v:>7.2f}" for v in th_q))
    print("Phi   [deg]:  " + "  ".join(f"{v:>7.2f}" for v in ph_q))
    print("\nDistanza r [m] (p1, p5, p25, p50, p75, p95, p99):")
    print("  " + "  ".join(f"{v:7.1f}" for v in r_q))

    # Stima griglia nativa a 0.010 deg
    native_step = 0.010
    w_full = (th_max - th_min) / native_step
    h_full = (ph_max - ph_min) / native_step
    w_crop = (th_q[-1] - th_q[0]) / native_step
    h_crop = (ph_q[-1] - ph_q[0]) / native_step
    print("\n=== STIMA GRIGLIA RANGE IMAGE (step nativo 0.010 deg) ===")
    print(f"Span completo (min..max):   H ≈ {h_full:,.0f} x W ≈ {w_full:,.0f}  ({h_full * w_full / 1e6:.2f} M pixel)")
    print(f"Span 99.9% (0.05..99.95%):  H ≈ {h_crop:,.0f} x W ≈ {w_crop:,.0f}  ({h_crop * w_crop / 1e6:.2f} M pixel)")

    # Stima spaziatura fisica tra punti adiacenti a 0.010 deg
    rad_step = math.radians(native_step)
    print("\n=== SPAZIATURA 3D TRA PUNTI ADIACENTI (0.010 deg) ===")
    for label, dist in (("p5 ", r_q[1]), ("p50", r_q[3]), ("p95", r_q[5]), ("max", r_max)):
        print(f"  r_{label} = {dist:7.1f} m  ->  Δs ≈ {dist * rad_step * 100:5.1f} cm")

    print(f"\nTempo ispezione: {time.perf_counter() - t0:.2f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ispezione file LAS di El Capitan.")
    parser.add_argument(
        "las_file",
        nargs="?",
        default="dati_iniziali/ElCapitan_20220504_1800.las",
        help="Percorso del file .las (default: dati_iniziali/ElCapitan_20220504_1800.las)",
    )
    parser.add_argument("--chunk-size", type=int, default=2_000_000)
    args = parser.parse_args()
    inspect_las(Path(args.las_file), chunk_size=args.chunk_size)


if __name__ == "__main__":
    main()
