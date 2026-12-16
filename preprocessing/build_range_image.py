#!/usr/bin/env python3
"""
Fase 0 — Costruzione della Range Image 2D nativa da LiDAR terrestre (.las).

Pipeline:
  1. Passata 1 (streaming a chunk): applica il ritaglio parete
       z > z_min  AND  sqrt(x^2 + y^2) > r_horiz_min
     e calcola il bounding box angolare esatto (theta_min, theta_max, phi_min, phi_max)
     in coordinate sferiche centrate sullo scanner (0, 0, 0) e su -X:
       theta = atan2(y, -x)               (azimut: cresce da sinistra a destra)
       phi   = atan2(z, sqrt(x^2 + y^2))  (elevazione: cresce dal basso verso l'alto)
  2. Allocazione della griglia 2D (H x W) al passo angolare nativo (default 0.010 deg):
       row = 0 -> cima (phi_max),  row = H-1 -> base (phi_min)
       col = 0 -> sinistra (theta_min),  col = W-1 -> destra (theta_max)
  3. Passata 2 (streaming a chunk): proiezione sulla griglia 2D con z-buffer (min r)
     in caso di collisione e conteggio esatto dei punti per pixel (hit_count).
  4. Diagnostica di aliasing (righe/colonne vuote o doppie in una zona centrale di roccia).
  5. Export:
       - File binario .bin (header 64 byte + float32 x, y, z + uint8 valid + uint8 rgb)
       - PNG di controllo: RGB della parete, mappa di validità/collisioni e zoom centrale.
"""

import argparse
import math
import struct
import time
from pathlib import Path

import laspy
import numpy as np
from PIL import Image


# Header binario fisso da 64 byte (little-endian, tutti i campi allineati a 4 byte):
#   magic[4]      = b"EC3D"
#   version       = uint32 (1)
#   H, W          = uint32, uint32
#   valid_count   = uint32
#   theta_min     = float32 (rad)
#   phi_min       = float32 (rad)
#   phi_max       = float32 (rad)
#   step_rad      = float32 (rad)
#   mean_x/y/z    = float32 x 3 (baricentro globale dei punti validi, utile per SAT/separabile)
#   padding[16]   = 16 byte a zero
HEADER_STRUCT = struct.Struct("<4sIIIIfffffff16s")
assert HEADER_STRUCT.size == 64


def compute_spherical(x: np.ndarray, y: np.ndarray, z: np.ndarray):
    """Calcola distanza orizzontale, distanza 3D r e angoli (theta, phi) in radianti."""
    horiz = np.hypot(x, y)
    r = np.hypot(horiz, z)
    theta = np.arctan2(y, -x)
    phi = np.arctan2(z, horiz)
    return horiz, r, theta, phi


def pass1_bounds(
    las_path: Path,
    z_min: float,
    r_horiz_min: float,
    chunk_size: int,
):
    """Prima passata: trova i limiti angolari esatti dei punti di parete ritagliati."""
    th_min = math.inf
    th_max = -math.inf
    ph_min = math.inf
    ph_max = -math.inf
    total_pts = 0
    wall_pts = 0

    with laspy.open(las_path) as reader:
        for chunk in reader.chunk_iterator(chunk_size):
            x = np.asarray(chunk.x, dtype=np.float64)
            y = np.asarray(chunk.y, dtype=np.float64)
            z = np.asarray(chunk.z, dtype=np.float64)
            total_pts += len(x)

            horiz = np.hypot(x, y)
            mask = (z > z_min) & (horiz > r_horiz_min)
            if not np.any(mask):
                continue

            xm = x[mask]
            ym = y[mask]
            zm = z[mask]
            hm = horiz[mask]
            wall_pts += len(xm)

            theta = np.arctan2(ym, -xm)
            phi = np.arctan2(zm, hm)

            th_min = min(th_min, float(theta.min()))
            th_max = max(th_max, float(theta.max()))
            ph_min = min(ph_min, float(phi.min()))
            ph_max = max(ph_max, float(phi.max()))

    if wall_pts == 0:
        raise RuntimeError("Nessun punto supera i filtri di ritaglio!")

    return total_pts, wall_pts, th_min, th_max, ph_min, ph_max


def pass2_project(
    las_path: Path,
    z_min: float,
    r_horiz_min: float,
    chunk_size: int,
    H: int,
    W: int,
    theta_min: float,
    phi_max: float,
    step_rad: float,
):
    """Seconda passata: proietta i punti sulla griglia (H, W) con z-buffer (min r)."""
    n_pix = H * W
    grid_x = np.zeros(n_pix, dtype=np.float32)
    grid_y = np.zeros(n_pix, dtype=np.float32)
    grid_z = np.zeros(n_pix, dtype=np.float32)
    grid_valid = np.zeros(n_pix, dtype=np.uint8)
    grid_rgb = np.zeros((n_pix, 3), dtype=np.uint8)
    best_r = np.full(n_pix, np.inf, dtype=np.float32)
    hit_count = np.zeros(n_pix, dtype=np.uint32)

    inv_step = 1.0 / step_rad

    with laspy.open(las_path) as reader:
        has_rgb = all(
            c in reader.header.point_format.dimension_names
            for c in ("red", "green", "blue")
        )

        for chunk in reader.chunk_iterator(chunk_size):
            x = np.asarray(chunk.x, dtype=np.float64)
            y = np.asarray(chunk.y, dtype=np.float64)
            z = np.asarray(chunk.z, dtype=np.float64)

            horiz = np.hypot(x, y)
            mask = (z > z_min) & (horiz > r_horiz_min)
            if not np.any(mask):
                continue

            xm = x[mask]
            ym = y[mask]
            zm = z[mask]
            hm = horiz[mask]

            r = np.hypot(hm, zm).astype(np.float32)
            theta = np.arctan2(ym, -xm)
            phi = np.arctan2(zm, hm)

            # Indici interi di riga (0 = cima) e colonna (0 = sinistra)
            col = np.floor((theta - theta_min) * inv_step).astype(np.int64)
            row = np.floor((phi_max - phi) * inv_step).astype(np.int64)
            np.clip(col, 0, W - 1, out=col)
            np.clip(row, 0, H - 1, out=row)
            idx = row * W + col

            # Conteggio esatto di tutti i punti che cadono in ogni pixel (per check aliasing)
            hit_count += np.bincount(idx, minlength=n_pix).astype(np.uint32)

            # Z-buffer vettorizzato: teniamo solo i punti piu vicini del miglior r attuale
            closer = r < best_r[idx]
            if not np.any(closer):
                continue

            idx_c = idx[closer]
            r_c = r[closer]
            x_c = xm[closer].astype(np.float32)
            y_c = ym[closer].astype(np.float32)
            z_c = zm[closer].astype(np.float32)

            if has_rgb:
                # LAS 1.3 memorizza RGB 8-bit nel byte alto di uint16 (valori 0..65280 -> >> 8)
                red = (np.asarray(chunk.red)[mask][closer] >> 8).astype(np.uint8)
                green = (np.asarray(chunk.green)[mask][closer] >> 8).astype(np.uint8)
                blue = (np.asarray(chunk.blue)[mask][closer] >> 8).astype(np.uint8)

            # Ordiniamo per r DECRESCENTE: in caso di piu punti sullo stesso pixel nello
            # stesso chunk, l'ultimo scritto vince ed e garantito avere r minimo.
            order = np.argsort(r_c)[::-1]
            idx_o = idx_c[order]

            best_r[idx_o] = r_c[order]
            grid_x[idx_o] = x_c[order]
            grid_y[idx_o] = y_c[order]
            grid_z[idx_o] = z_c[order]
            grid_valid[idx_o] = 1

            if has_rgb:
                grid_rgb[idx_o, 0] = red[order]
                grid_rgb[idx_o, 1] = green[order]
                grid_rgb[idx_o, 2] = blue[order]

    return (
        grid_x.reshape(H, W),
        grid_y.reshape(H, W),
        grid_z.reshape(H, W),
        grid_valid.reshape(H, W),
        grid_rgb.reshape(H, W, 3),
        hit_count.reshape(H, W),
    )


def save_bin(
    out_path: Path,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grid_z: np.ndarray,
    grid_valid: np.ndarray,
    grid_rgb: np.ndarray,
    theta_min: float,
    phi_min: float,
    phi_max: float,
    step_rad: float,
) -> tuple[float, float, float]:
    """Salva la Range Image nel formato binario .bin (header 64 B + array contigui)."""
    H, W = grid_valid.shape
    mask = grid_valid == 1
    valid_count = int(np.count_nonzero(mask))

    # Baricentro globale dei punti validi calcolato in float64 per precisione
    mean_x = float(grid_x[mask].astype(np.float64).mean())
    mean_y = float(grid_y[mask].astype(np.float64).mean())
    mean_z = float(grid_z[mask].astype(np.float64).mean())

    header = HEADER_STRUCT.pack(
        b"EC3D",
        1,
        H,
        W,
        valid_count,
        float(theta_min),
        float(phi_min),
        float(phi_max),
        float(step_rad),
        mean_x,
        mean_y,
        mean_z,
        b"\x00" * 16,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        np.ascontiguousarray(grid_x, dtype="<f4").tofile(f)
        np.ascontiguousarray(grid_y, dtype="<f4").tofile(f)
        np.ascontiguousarray(grid_z, dtype="<f4").tofile(f)
        np.ascontiguousarray(grid_valid, dtype=np.uint8).tofile(f)
        np.ascontiguousarray(grid_rgb, dtype=np.uint8).tofile(f)

    return mean_x, mean_y, mean_z


def check_aliasing_and_save_previews(
    preview_dir: Path,
    grid_rgb: np.ndarray,
    grid_valid: np.ndarray,
    hit_count: np.ndarray,
) -> None:
    """Stampa diagnostica di collisioni/aliasing e salva PNG di verifica visiva."""
    H, W = grid_valid.shape
    n_pix = H * W
    n_zero = int(np.count_nonzero(hit_count == 0))
    n_one = int(np.count_nonzero(hit_count == 1))
    n_two = int(np.count_nonzero(hit_count == 2))
    n_gt2 = int(np.count_nonzero(hit_count > 2))

    print("\n=== DIAGNOSTICA GRIGLIA & ALIASING ===")
    print(f"Pixel totali (H x W): {H:,} x {W:,} = {n_pix:,}")
    print(f"  hit == 0 (vuoti):   {n_zero:10,} ({100.0 * n_zero / n_pix:5.2f}%)")
    print(f"  hit == 1 (unici):   {n_one:10,} ({100.0 * n_one / n_pix:5.2f}%)")
    print(f"  hit == 2 (doppi):   {n_two:10,} ({100.0 * n_two / n_pix:5.2f}%)")
    print(f"  hit >  2 (multi):   {n_gt2:10,} ({100.0 * n_gt2 / n_pix:5.2f}%)")
    print(f"  max hit/pixel:      {int(hit_count.max())}")

    # Analisi su una finestra centrale 500x500 (dove dovrebbe esserci roccia continua)
    r0 = max(0, H // 2 - 250)
    r1 = min(H, r0 + 500)
    c0 = max(0, W // 2 - 250)
    c1 = min(W, c0 + 500)
    patch = hit_count[r0:r1, c0:c1]
    p_pix = patch.size
    p0 = int(np.count_nonzero(patch == 0))
    p1 = int(np.count_nonzero(patch == 1))
    p2 = int(np.count_nonzero(patch >= 2))

    row_fill = (patch > 0).mean(axis=1)
    col_fill = (patch > 0).mean(axis=0)
    print(f"\nPatch centrale [{r0}:{r1}, {c0}:{c1}] (500x500 px di parete):")
    print(f"  hit == 0: {100.0 * p0 / p_pix:5.2f}% | hit == 1: {100.0 * p1 / p_pix:5.2f}% | hit >= 2: {100.0 * p2 / p_pix:5.2f}%")
    print(f"  Riempimento per riga:    min={100*row_fill.min():.1f}%  mediana={100*np.median(row_fill):.1f}%  std={100*row_fill.std():.2f}%")
    print(f"  Riempimento per colonna: min={100*col_fill.min():.1f}%  mediana={100*np.median(col_fill):.1f}%  std={100*col_fill.std():.2f}%")

    preview_dir.mkdir(parents=True, exist_ok=True)

    # 1. Anteprima RGB (ridimensionata a larghezza max 2400 px per apertura rapida)
    img_rgb = Image.fromarray(grid_rgb, mode="RGB")
    scale = min(1.0, 2400.0 / W)
    if scale < 1.0:
        img_rgb_small = img_rgb.resize(
            (int(W * scale), int(H * scale)), Image.Resampling.BILINEAR
        )
    else:
        img_rgb_small = img_rgb
    rgb_path = preview_dir / "range_image_rgb.png"
    img_rgb_small.save(rgb_path)

    # 2. Mappa collisioni (nero=0, verde=1, giallo=2, rosso>=3)
    vis = np.zeros((H, W, 3), dtype=np.uint8)
    vis[hit_count == 1] = (40, 180, 99)
    vis[hit_count == 2] = (241, 196, 15)
    vis[hit_count >= 3] = (231, 76, 60)

    img_hits = Image.fromarray(vis, mode="RGB")
    if scale < 1.0:
        img_hits_small = img_hits.resize(
            (int(W * scale), int(H * scale)), Image.Resampling.NEAREST
        )
    else:
        img_hits_small = img_hits
    hits_path = preview_dir / "range_image_hits.png"
    img_hits_small.save(hits_path)

    # 3. Zoom 1:1 sulla patch centrale (500x500 pixel nativi, senza alcun resize!)
    zoom_path = preview_dir / "range_image_hits_zoom500.png"
    Image.fromarray(vis[r0:r1, c0:c1], mode="RGB").save(zoom_path)

    print(f"\nPNG di controllo salvati in: {preview_dir}/")
    print(f"  - {rgb_path.name}")
    print(f"  - {hits_path.name}")
    print(f"  - {zoom_path.name} (zoom 1:1 senza resize per ispezione aliasing)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fase 0: costruisce la Range Image 2D nativa (.bin + PNG) dal .las."
    )
    parser.add_argument(
        "--las",
        type=Path,
        default=Path("dati_iniziali/ElCapitan_20220504_1800.las"),
        help="File .las di input",
    )
    parser.add_argument(
        "--out-bin",
        type=Path,
        default=Path("data_bin/elcapitan_native.bin"),
        help="File binario .bin di output",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=Path("results/fase0_previews"),
        help="Cartella per i PNG di verifica visiva",
    )
    parser.add_argument("--z-min", type=float, default=30.0, help="Soglia z minima [m]")
    parser.add_argument(
        "--r-horiz-min",
        type=float,
        default=400.0,
        help="Soglia distanza orizzontale sqrt(x^2+y^2) minima [m]",
    )
    parser.add_argument(
        "--step-deg",
        type=float,
        default=0.010,
        help="Passo angolare nativo [gradi] (default: 0.010)",
    )
    parser.add_argument("--chunk-size", type=int, default=2_000_000)
    args = parser.parse_args()

    t_start = time.perf_counter()

    print(f"Input LAS:  {args.las}")
    print(f"Filtri:     z > {args.z_min} m  AND  sqrt(x^2+y^2) > {args.r_horiz_min} m")
    print(f"Passo:      {args.step_deg:.4f} deg")

    t1 = time.perf_counter()
    total_pts, wall_pts, th_min, th_max, ph_min, ph_max = pass1_bounds(
        args.las, args.z_min, args.r_horiz_min, args.chunk_size
    )
    t_pass1 = time.perf_counter() - t1

    step_rad = math.radians(args.step_deg)
    W = int(math.floor((th_max - th_min) / step_rad)) + 1
    H = int(math.floor((ph_max - ph_min) / step_rad)) + 1

    print("\n=== PASSATA 1 — BOUNDS PARETE ===")
    print(f"Punti totali LAS:   {total_pts:,}")
    print(f"Punti parete tenuti:{wall_pts:,} ({100.0 * wall_pts / total_pts:.2f}%)")
    print(f"Theta [deg]:        [{math.degrees(th_min):.4f}, {math.degrees(th_max):.4f}] -> W = {W:,}")
    print(f"Phi   [deg]:        [{math.degrees(ph_min):.4f}, {math.degrees(ph_max):.4f}] -> H = {H:,}")
    print(f"Tempo passata 1:    {t_pass1:.2f} s")

    t2 = time.perf_counter()
    grid_x, grid_y, grid_z, grid_valid, grid_rgb, hit_count = pass2_project(
        args.las,
        args.z_min,
        args.r_horiz_min,
        args.chunk_size,
        H,
        W,
        th_min,
        ph_max,
        step_rad,
    )
    t_pass2 = time.perf_counter() - t2
    valid_count = int(np.count_nonzero(grid_valid))
    collisions = wall_pts - valid_count

    print("\n=== PASSATA 2 — PROIEZIONE & Z-BUFFER ===")
    print(f"Pixel validi:       {valid_count:,} / {H * W:,} ({100.0 * valid_count / (H * W):.2f}%)")
    print(f"Collisioni risolte: {collisions:,} ({100.0 * collisions / wall_pts:.2f}% dei punti parete)")
    print(f"Tempo passata 2:    {t_pass2:.2f} s")

    t3 = time.perf_counter()
    mean_x, mean_y, mean_z = save_bin(
        args.out_bin,
        grid_x,
        grid_y,
        grid_z,
        grid_valid,
        grid_rgb,
        th_min,
        ph_min,
        ph_max,
        step_rad,
    )
    t_save = time.perf_counter() - t3
    bin_mb = args.out_bin.stat().st_size / (1024 * 1024)

    print("\n=== EXPORT BINARIO ===")
    print(f"File salvato:       {args.out_bin} ({bin_mb:.1f} MB)")
    print(f"Baricentro parete:  ({mean_x:.2f}, {mean_y:.2f}, {mean_z:.2f}) m")
    print(f"Tempo scrittura:    {t_save:.2f} s")

    check_aliasing_and_save_previews(args.preview_dir, grid_rgb, grid_valid, hit_count)

    t_tot = time.perf_counter() - t_start
    print(f"\nTempo totale preprocessing: {t_tot:.2f} s")


if __name__ == "__main__":
    main()
