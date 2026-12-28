#!/usr/bin/env python3
"""Download real JWST NIRCam CEERS (DJA v7.2) 4-band mosaics (F115W, F150W, F277W, F444W)
and EAZY SED catalog (z_phot, M*, SFR, b/a), then extract crisp 256x256 multi-band RGB cutouts:
  - jwst_sw: (F115W=B, F150W=G, F277W=R) — rest-frame UV/optical star-forming structure
  - jwst_lw: (F150W=B, F277W=G, F444W=R) — classic JWST infrared stellar-backbone & dust palette
"""

from __future__ import annotations

import tarfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter, label

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "jwst_ceers"
OUT_DIR = ROOT / "data" / "derived" / "jwst_ceers_256"
SW_DIR = OUT_DIR / "images_sw"
LW_DIR = OUT_DIR / "images_lw"
FIG_DIR = ROOT / "figures"

S3_BASE = "https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7"
FILES = {
    "ir_cat": f"{S3_BASE}/ceers-full-grizli-v7.2-ir.cat.fits",
    "photoz": f"{S3_BASE}/ceers-full-grizli-v7.2-fix.photoz.tar.gz",
    "f115w": f"{S3_BASE}/ceers-full-grizli-v7.2-f115w-clear_drc_sci.fits.gz",
    "f150w": f"{S3_BASE}/ceers-full-grizli-v7.2-f150w-clear_drc_sci.fits.gz",
    "f277w": f"{S3_BASE}/ceers-full-grizli-v7.2-f277w-clear_drc_sci.fits.gz",
    "f444w": f"{S3_BASE}/ceers-full-grizli-v7.2-f444w-clear_drc_sci.fits.gz",
}


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[cached] {dest.name} ({dest.stat().st_size/1e6:.1f} MB)", flush=True)
        return dest
    print(f"Downloading {dest.name}...", flush=True)
    t0 = time.time()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        got = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    got += len(chunk)
        tmp.rename(dest)
    dt = max(time.time() - t0, 1e-3)
    print(f"  Done {dest.name}: {got/1e6:.1f} MB in {dt:.1f}s ({got/1e6/dt:.1f} MB/s)", flush=True)
    return dest


def load_ceers_catalog() -> pd.DataFrame:
    ir_path = download_file(FILES["ir_cat"], RAW_DIR / Path(FILES["ir_cat"]).name)
    pz_tar = download_file(FILES["photoz"], RAW_DIR / Path(FILES["photoz"]).name)

    zout_path = RAW_DIR / "ceers_eazy_zout.fits"
    if not zout_path.exists():
        with tarfile.open(pz_tar, "r:gz") as tf:
            zout_member = [m for m in tf.getmembers() if m.name.endswith(".zout.fits")][0]
            with tf.extractfile(zout_member) as src, open(zout_path, "wb") as dst:
                dst.write(src.read())
        print(f"Extracted {zout_member.name} -> {zout_path.name}", flush=True)

    with fits.open(ir_path) as h1:
        d1 = h1[1].data
        cols1 = {c.lower(): c for c in d1.names}
        id_col = cols1.get("number", cols1.get("id"))
        ra_col = cols1.get("ra", cols1.get("x_world", cols1.get("alpha_j2000")))
        dec_col = cols1.get("dec", cols1.get("y_world", cols1.get("delta_j2000")))
        a_col = cols1["a_image"]
        b_col = cols1["b_image"]
        fr_col = cols1["flux_radius"]
        df1 = pd.DataFrame(
            {
                "id": np.asarray(d1[id_col], dtype=np.int64),
                "ra": np.asarray(d1[ra_col], dtype=np.float64),
                "dec": np.asarray(d1[dec_col], dtype=np.float64),
                "a_img": np.asarray(d1[a_col], dtype=np.float32),
                "b_img": np.asarray(d1[b_col], dtype=np.float32),
                "flux_radius": np.asarray(d1[fr_col], dtype=np.float32),
            }
        )

    with fits.open(zout_path) as h2:
        d2 = h2[1].data
        cols2 = {c.lower(): c for c in d2.names}
        z_col = cols2.get("z_phot", cols2.get("z_ml"))
        m_col = cols2.get("mass", cols2.get("lmass"))
        sfr_col = cols2.get("sfr", cols2.get("lsfr"))
        df2 = pd.DataFrame(
            {
                "id": np.asarray(d2[cols2["id"]], dtype=np.int64),
                "z": np.asarray(d2[z_col], dtype=np.float32),
                "mass_raw": np.asarray(d2[m_col], dtype=np.float32),
                "sfr_raw": np.asarray(d2[sfr_col], dtype=np.float32),
            }
        )

    m = df1.merge(df2, on="id")
    # EAZY zout stores linear M* (Msun) and linear SFR (Msun/yr)
    m["log_mstar"] = np.where(m["mass_raw"] > 100.0, np.log10(np.maximum(m["mass_raw"], 1e-10)), m["mass_raw"])
    m["log_sfr"] = np.where(m["sfr_raw"] > 0.0, np.log10(np.maximum(m["sfr_raw"], 1e-4)), -4.0)
    m["log_ssfr"] = m["log_sfr"] - m["log_mstar"]
    m["ba"] = np.clip(m["b_img"] / np.maximum(m["a_img"], 1e-3), 0.12, 1.0)

    valid = (
        (m["z"] >= 0.15)
        & (m["z"] <= 3.5)
        & (m["log_mstar"] >= 8.3)
        & (m["log_mstar"] <= 11.8)
        & (m["log_sfr"] >= -3.5)
        & (m["log_sfr"] <= 3.5)
        & (m["flux_radius"] >= 5.5)
        & (m["flux_radius"] <= 90.0)
        & np.isfinite(m["ra"])
        & np.isfinite(m["dec"])
    )
    sel = m[valid].sort_values("flux_radius", ascending=False).head(8000).reset_index(drop=True)
    print(
        f"Selected {len(sel):,} resolved JWST CEERS galaxies | "
        f"z=[{sel['z'].min():.2f}, {sel['z'].max():.2f}] (med {sel['z'].median():.2f}) | "
        f"logM*=[{sel['log_mstar'].min():.2f}, {sel['log_mstar'].max():.2f}] | "
        f"med flux_radius={sel['flux_radius'].median():.1f} px",
        flush=True,
    )
    return sel


def lupton_rgb(b_band: np.ndarray, g_band: np.ndarray, r_band: np.ndarray, weights: tuple[float, float, float], q: float = 9.0) -> tuple[np.ndarray, float]:
    """True NASA/STScI JWST physical-flux Lupton asinh RGB stretch (no noise-floor color distortion!)."""
    def clean_band(img):
        # Repair single-pixel saturated/dead pixels at bright cores using local 3x3 median
        from scipy.ndimage import median_filter
        med3 = median_filter(img, size=3)
        bad = (~np.isfinite(img)) | (img < -0.5 * np.abs(med3) - 1e-3) | ((med3 > 0.05) & (img < 0.15 * med3))
        img = np.where(bad, med3, img)
        border = np.concatenate([img[:10, :].ravel(), img[-10:, :].ravel(), img[:, :10].ravel(), img[:, -10:].ravel()])
        med = float(np.nanmedian(border))
        mad = float(np.nanmedian(np.abs(border - med))) * 1.4826
        return img - med, max(mad, 1e-6)

    b0, sb = clean_band(b_band)
    g0, sg = clean_band(g_band)
    r0, sr = clean_band(r_band)

    h, w = b0.shape
    cy, cx = h // 2, w // 2
    # Require genuinely high-SNR resolved galaxy in all 3 bands (eliminates noisy confetti cutouts!)
    snr = min(
        float(np.percentile(b0[cy - 10 : cy + 10, cx - 10 : cx + 10], 95)) / sb,
        float(np.percentile(g0[cy - 10 : cy + 10, cx - 10 : cx + 10], 95)) / sg,
        float(np.percentile(r0[cy - 10 : cy + 10, cx - 10 : cx + 10], 95)) / sr,
    )
    if snr < 18.0:
        return np.zeros((h, w, 3), dtype=np.float32), snr

    # Reject diffraction spikes crossing the border (high border 98th percentile relative to center)
    border_g = np.concatenate([g0[:8, :].ravel(), g0[-8:, :].ravel(), g0[:, :8].ravel(), g0[:, -8:].ravel()])
    if float(np.percentile(border_g, 98)) > 0.25 * float(np.percentile(g0[cy - 10 : cy + 10, cx - 10 : cx + 10], 95)):
        return np.zeros((h, w, 3), dtype=np.float32), 0.0

    wb, wg, wr = weights
    # Soft 1.2-sigma sky-noise floor suppression so dark space stays truly pitch-black
    b_f = np.maximum(b0 - 0.8 * sb, 0.0) * wb
    g_f = np.maximum(g0 - 0.8 * sg, 0.0) * wg
    r_f = np.maximum(r0 - 0.8 * sr, 0.0) * wr

    inten = (b_f + g_f + r_f) / 3.0
    scale = max(float(np.percentile(inten[cy - 28 : cy + 28, cx - 28 : cx + 28], 98.5)) / 10.0, 1e-4)
    b_s, g_s, r_s = b_f / scale, g_f / scale, r_f / scale
    i_s = (b_s + g_s + r_s) / 3.0
    fac = np.arcsinh(q * i_s) / np.maximum(q * i_s, 1e-6)
    rgb = np.stack([r_s * fac, g_s * fac, b_s * fac], axis=-1)
    hi = max(float(np.percentile(rgb, 99.85)), 0.35)
    rgb = np.clip(rgb / hi, 0.0, 1.0)
    return rgb, snr


def isolate_and_resize_256(rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    h, w, _ = rgb.shape
    cy, cx = h // 2, w // 2
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    if float(lum[cy - 6 : cy + 6, cx - 6 : cx + 6].max()) < 0.20:
        return np.zeros((256, 256, 3), dtype=np.uint8), False

    mask = gaussian_filter(lum, sigma=1.1) > 0.045
    lbl, _ = label(mask)
    center_lbls = set(np.unique(lbl[cy - 8 : cy + 8, cx - 8 : cx + 8])) - {0}
    if not center_lbls:
        return np.zeros((256, 256, 3), dtype=np.uint8), False
    keep = binary_dilation(np.isin(lbl, list(center_lbls)), iterations=max(4, h // 18))
    soft_keep = np.clip(gaussian_filter(keep.astype(np.float32), sigma=max(2.0, h / 48.0)) * 1.15, 0.0, 1.0)
    rgb = rgb * soft_keep[:, :, None]

    yy, xx = np.mgrid[0:h, 0:w]
    rad = np.sqrt(((xx - (w - 1) / 2.0) / (w / 2.0)) ** 2 + ((yy - (h - 1) / 2.0) / (h / 2.0)) ** 2)
    vig = np.clip(1.0 - np.clip((rad - 0.80) / 0.24, 0.0, 1.0) ** 2, 0.0, 1.0)
    rgb = np.clip(rgb * vig[:, :, None], 0.0, 1.0)

    im = Image.fromarray((rgb * 255.0).round().astype(np.uint8))
    if (h, w) != (256, 256):
        im = im.resize((256, 256), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8), True


def extract_band_cutouts(sel: pd.DataFrame) -> pd.DataFrame:
    SW_DIR.mkdir(parents=True, exist_ok=True)
    LW_DIR.mkdir(parents=True, exist_ok=True)

    paths = {}
    for band in ("f115w", "f150w", "f277w", "f444w"):
        paths[band] = download_file(FILES[band], RAW_DIR / Path(FILES[band]).name)

    print("Opening 4-band JWST NIRCam CEERS mosaics (F115W, F150W, F277W, F444W)...", flush=True)
    data = {}
    wcs_map = {}
    for band in ("f115w", "f150w", "f277w", "f444w"):
        with fits.open(paths[band], memmap=False) as hdul:
            hdu = hdul[0] if hdul[0].data is not None else hdul[1]
            data[band] = np.asarray(hdu.data, dtype=np.float32)
            wcs_map[band] = WCS(hdu.header)
            print(f"  Loaded {band}: shape={data[band].shape}", flush=True)

    # Pixel scale of each mosaic (SW is 0.02"/px or 0.04"/px, LW is 0.04"/px)
    pixscales = {}
    for band in ("f115w", "f150w", "f277w", "f444w"):
        cd = wcs_map[band].proj_plane_pixel_scales()
        pixscales[band] = float(cd[0].to_value("arcsec"))
    print("Mosaic pixel scales (arcsec/px):", {k: round(v, 4) for k, v in pixscales.items()}, flush=True)

    kept_rows = []
    t0 = time.time()
    for idx, row in enumerate(sel.itertuples(index=False)):
        # Target physical half-box in arcsec (~3.8 * flux_radius * 0.04"/px, clamped to [1.1", 5.5"])
        half_arcsec = float(np.clip(3.8 * row.flux_radius * 0.04, 1.15, 5.5))
        cut = {}
        ok_all = True
        for band in ("f115w", "f150w", "f277w", "f444w"):
            img = data[band]
            h, w = img.shape
            px, py = wcs_map[band].world_to_pixel_values(row.ra, row.dec)
            ix, iy = int(round(float(px))), int(round(float(py)))
            half_px = max(24, int(round(half_arcsec / pixscales[band])))
            if ix - half_px < 0 or ix + half_px >= w or iy - half_px < 0 or iy + half_px >= h:
                ok_all = False
                break
            patch = img[iy - half_px : iy + half_px, ix - half_px : ix + half_px]
            # Require >=90% valid non-zero finite coverage in all 4 bands
            if np.mean(np.isfinite(patch) & (patch != 0.0)) < 0.90:
                ok_all = False
                break
            patch = np.nan_to_num(patch, nan=0.0, posinf=0.0, neginf=0.0)
            # Resample all bands to common 128x128 (or 160x160) grid before RGB stretch
            if patch.shape != (128, 128):
                patch = np.asarray(Image.fromarray(patch).resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32)
            cut[band] = patch

        if not ok_all:
            continue

        # NASA/STScI physical-flux color weights for JWST NIRCam SW & LW palettes
        rgb_sw, snr_sw = lupton_rgb(cut["f115w"], cut["f150w"], cut["f277w"], weights=(1.65, 1.15, 0.72), q=9.0)
        rgb_lw, snr_lw = lupton_rgb(cut["f150w"], cut["f277w"], cut["f444w"], weights=(1.45, 0.85, 1.15), q=9.0)
        if snr_sw < 18.0 or snr_lw < 18.0:
            continue

        im_sw, ok_sw = isolate_and_resize_256(rgb_sw)
        im_lw, ok_lw = isolate_and_resize_256(rgb_lw)
        if not (ok_sw and ok_lw):
            continue

        gid = f"ceers_{row.id}"
        Image.fromarray(im_sw).save(SW_DIR / f"{gid}.png")
        Image.fromarray(im_lw).save(LW_DIR / f"{gid}.png")
        d = row._asdict()
        d["gid"] = gid
        kept_rows.append(d)

        if (idx + 1) % 500 == 0 or (idx + 1) == len(sel):
            print(f"  Processed {idx+1}/{len(sel)} candidates -> {len(kept_rows):,} valid 4-band JWST galaxies ({time.time()-t0:.1f}s)", flush=True)

    ok_df = pd.DataFrame(kept_rows).reset_index(drop=True)
    ok_df.to_parquet(OUT_DIR / "jwst_ceers_ok.parquet", index=False)
    print(f"Saved {len(ok_df):,} clean dual-palette JWST CEERS galaxies -> {OUT_DIR}", flush=True)
    return ok_df


def make_preview(ok_df: pd.DataFrame) -> None:
    # Show 12 galaxies side-by-side: SW (F115W/F150W/F277W) vs LW (F150W/F277W/F444W)
    idxs = np.linspace(0, min(len(ok_df) - 1, 900), 12, dtype=int)
    fig, axes = plt.subplots(4, 6, figsize=(12.0, 8.2), facecolor="black")
    for k, i in enumerate(idxs):
        r = ok_df.iloc[i]
        row_pair = (k // 3) * 2
        col = (k % 3) * 2
        ax_sw = axes[k // 3, (k % 3) * 2]
        ax_lw = axes[k // 3, (k % 3) * 2 + 1]
        ax_sw.imshow(Image.open(SW_DIR / f"{r.gid}.png"))
        ax_lw.imshow(Image.open(LW_DIR / f"{r.gid}.png"))
        ax_sw.set_title(f"SW z={r.z:.2f} M*={r.log_mstar:.1f}", color="#7dd3fc", fontsize=6.5, pad=2)
        ax_lw.set_title(f"LW SFR={r.log_sfr:+.1f}", color="#fbbf24", fontsize=6.5, pad=2)
        ax_sw.axis("off")
        ax_lw.axis("off")
    fig.suptitle(
        f"Real JWST NIRCam CEERS Galaxies (N={len(ok_df):,}): Short-Wave (F115W/150W/277W) vs Long-Wave (F150W/277W/444W)",
        color="white",
        fontsize=10.5,
    )
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "preview_real_jwst_ceers_256.png", dpi=180, facecolor="black")
    plt.close(fig)
    print(f"Saved preview -> {FIG_DIR / 'preview_real_jwst_ceers_256.png'}", flush=True)


def main() -> None:
    sel = load_ceers_catalog()
    ok_df = extract_band_cutouts(sel)
    make_preview(ok_df)


if __name__ == "__main__":
    main()
