#!/usr/bin/env python3
"""Download and extract ULTRA-CLEAN, high-SNR (SNR >= 30, zero RGB confetti noise) 256x256
dual-palette JWST NIRCam galaxies across 4 major DJA v7 deep fields:
  1. CEERS (ceers-full-grizli-v7.2)
  2. GOODS-South / JADES (gds-grizli-v7.2)
  3. PRIMER-COSMOS-East (primer-cosmos-east-grizli-v7.0)
  4. PRIMER-UDS-North (primer-uds-north-grizli-v7.0)
Removes temporary FITS mosaics for newly downloaded fields after extraction to save disk space.
"""

from __future__ import annotations

import gc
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
from scipy.ndimage import binary_dilation, gaussian_filter, label, median_filter

ROOT = Path(__file__).resolve().parents[1]
RAW_BASE = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "derived" / "jwst_multifield_256"
SW_DIR = OUT_DIR / "images_sw"
LW_DIR = OUT_DIR / "images_lw"
FIG_DIR = ROOT / "figures"

S3_BASE = "https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7"
FIELDS = [
    ("ceers", "ceers-full-grizli-v7.2", True),   # keep_raw=True (already cached in jwst_ceers)
    ("gds", "gds-grizli-v7.2", False),
    ("cosmos_e", "primer-cosmos-east-grizli-v7.0", False),
    ("uds_n", "primer-uds-north-grizli-v7.0", False),
]


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"  [cached] {dest.name} ({dest.stat().st_size/1e6:.1f} MB)", flush=True)
        return dest
    print(f"  Downloading {dest.name}...", flush=True)
    t0 = time.time()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        got = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    got += len(chunk)
        tmp.rename(dest)
    dt = max(time.time() - t0, 1e-3)
    print(f"    Done {dest.name}: {got/1e6:.1f} MB in {dt:.1f}s ({got/1e6/dt:.1f} MB/s)", flush=True)
    return dest


def load_field_catalog(short_name: str, field_prefix: str, raw_dir: Path) -> pd.DataFrame:
    ir_url = f"{S3_BASE}/{field_prefix}-ir.cat.fits"
    pz_url = f"{S3_BASE}/{field_prefix}-fix.photoz.tar.gz"
    ir_path = download_file(ir_url, raw_dir / f"{field_prefix}-ir.cat.fits")
    pz_tar = download_file(pz_url, raw_dir / f"{field_prefix}-fix.photoz.tar.gz")

    zout_path = raw_dir / f"{short_name}_eazy_zout.fits"
    if not zout_path.exists():
        with tarfile.open(pz_tar, "r:gz") as tf:
            zout_member = [m for m in tf.getmembers() if m.name.endswith(".zout.fits")][0]
            with tf.extractfile(zout_member) as src, open(zout_path, "wb") as dst:
                dst.write(src.read())

    with fits.open(ir_path) as h1:
        d1 = h1[1].data
        cols1 = {c.lower(): c for c in d1.names}
        id_col = cols1.get("number", cols1.get("id"))
        ra_col = cols1.get("ra", cols1.get("x_world", cols1.get("alpha_j2000")))
        dec_col = cols1.get("dec", cols1.get("y_world", cols1.get("delta_j2000")))
        df1 = pd.DataFrame(
            {
                "id": np.asarray(d1[id_col], dtype=np.int64),
                "ra": np.asarray(d1[ra_col], dtype=np.float64),
                "dec": np.asarray(d1[dec_col], dtype=np.float64),
                "a_img": np.asarray(d1[cols1["a_image"]], dtype=np.float32),
                "b_img": np.asarray(d1[cols1["b_image"]], dtype=np.float32),
                "flux_radius": np.asarray(d1[cols1["flux_radius"]], dtype=np.float32),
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
    m["log_mstar"] = np.where(m["mass_raw"] > 100.0, np.log10(np.maximum(m["mass_raw"], 1e-10)), m["mass_raw"])
    m["log_sfr"] = np.where(m["sfr_raw"] > 0.0, np.log10(np.maximum(m["sfr_raw"], 1e-4)), -4.0)
    m["log_ssfr"] = m["log_sfr"] - m["log_mstar"]
    m["ba"] = np.clip(m["b_img"] / np.maximum(m["a_img"], 1e-3), 0.12, 1.0)
    m["field"] = short_name

    # Strict resolved galaxy selection (flux_radius >= 6.5 px -> large, crisp spirals & disks!)
    valid = (
        (m["z"] >= 0.12)
        & (m["z"] <= 3.2)
        & (m["log_mstar"] >= 8.4)
        & (m["log_mstar"] <= 11.8)
        & (m["log_sfr"] >= -3.5)
        & (m["log_sfr"] <= 3.5)
        & (m["flux_radius"] >= 6.5)
        & (m["flux_radius"] <= 95.0)
        & np.isfinite(m["ra"])
        & np.isfinite(m["dec"])
    )
    sel = m[valid].sort_values("flux_radius", ascending=False).head(6500).reset_index(drop=True)
    print(f"  [{short_name}] Selected {len(sel):,} resolved candidates (med z={sel['z'].median():.2f}, med fr={sel['flux_radius'].median():.1f} px)", flush=True)
    return sel


def clean_lupton_rgb(
    b_band: np.ndarray,
    g_band: np.ndarray,
    r_band: np.ndarray,
    weights: tuple[float, float, float],
    q: float = 9.0,
) -> tuple[np.ndarray, float]:
    """High-SNR NASA/STScI physical-flux Lupton asinh RGB stretch with strict confetti-noise rejection."""
    def prep(img):
        med3 = median_filter(img, size=3)
        bad = (~np.isfinite(img)) | (img < -0.5 * np.abs(med3) - 1e-3) | ((med3 > 0.05) & (img < 0.15 * med3))
        img = np.where(bad, med3, img)
        border = np.concatenate([img[:12, :].ravel(), img[-12:, :].ravel(), img[:, :12].ravel(), img[:, -12:].ravel()])
        med = float(np.nanmedian(border))
        mad = float(np.nanmedian(np.abs(border - med))) * 1.4826
        return img - med, max(mad, 1e-6)

    b0, sb = prep(b_band)
    g0, sg = prep(g_band)
    r0, sr = prep(r_band)

    h, w = b0.shape
    cy, cx = h // 2, w // 2
    # Require genuinely bright, high-SNR galaxy in ALL 3 bands (eliminates colorful sky-noise confetti!)
    snr = min(
        float(np.percentile(b0[cy - 12 : cy + 12, cx - 12 : cx + 12], 96)) / sb,
        float(np.percentile(g0[cy - 12 : cy + 12, cx - 12 : cx + 12], 96)) / sg,
        float(np.percentile(r0[cy - 12 : cy + 12, cx - 12 : cx + 12], 96)) / sr,
    )
    if snr < 30.0:
        return np.zeros((h, w, 3), dtype=np.float32), snr

    # Reject diffraction spikes or bright edge stars crossing the border
    border_g = np.concatenate([g0[:10, :].ravel(), g0[-10:, :].ravel(), g0[:, :10].ravel(), g0[:, -10:].ravel()])
    if float(np.percentile(border_g, 98)) > 0.20 * float(np.percentile(g0[cy - 12 : cy + 12, cx - 12 : cx + 12], 96)):
        return np.zeros((h, w, 3), dtype=np.float32), 0.0

    wb, wg, wr = weights
    # Soft 1.6-sigma sky suppression -> pitch-black sky with zero colored noise dots!
    b_f = np.maximum(b0 - 1.5 * sb, 0.0) * wb
    g_f = np.maximum(g0 - 1.5 * sg, 0.0) * wg
    r_f = np.maximum(r0 - 1.5 * sr, 0.0) * wr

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
    if float(lum[cy - 6 : cy + 6, cx - 6 : cx + 6].max()) < 0.24:
        return np.zeros((256, 256, 3), dtype=np.uint8), False

    # Reject cutouts with high-frequency outer-sky confetti noise
    outer_std = float(np.std(rgb[:16, :, :]) + np.std(rgb[-16:, :, :])) * 0.5
    if outer_std > 0.045:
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


def process_field(short_name: str, field_prefix: str, keep_raw: bool) -> pd.DataFrame:
    print(f"\n=== Processing JWST Field: {short_name} ({field_prefix}) ===", flush=True)
    field_pq = OUT_DIR / f"field_{short_name}_ok.parquet"
    if field_pq.exists():
        df = pd.read_parquet(field_pq)
        print(f"  [cached] {len(df):,} clean galaxies already extracted for {short_name}", flush=True)
        return df

    raw_dir = RAW_BASE / ("jwst_ceers" if short_name == "ceers" else f"jwst_{short_name}")
    sel = load_field_catalog(short_name, field_prefix, raw_dir)

    paths = {}
    for band in ("f115w", "f150w", "f277w", "f444w"):
        url = f"{S3_BASE}/{field_prefix}-{band}-clear_drc_sci.fits.gz"
        paths[band] = download_file(url, raw_dir / f"{field_prefix}-{band}-clear_drc_sci.fits.gz")

    data, wcs_map, pixscales = {}, {}, {}
    for band in ("f115w", "f150w", "f277w", "f444w"):
        with fits.open(paths[band], memmap=False) as hdul:
            hdu = hdul[0] if hdul[0].data is not None else hdul[1]
            data[band] = np.asarray(hdu.data, dtype=np.float32)
            wcs_map[band] = WCS(hdu.header)
            pixscales[band] = float(wcs_map[band].proj_plane_pixel_scales()[0].to_value("arcsec"))
    print(f"  Loaded 4 mosaics ({data['f444w'].shape}, pixscales={ {k: round(v,3) for k,v in pixscales.items()} })", flush=True)

    kept = []
    t0 = time.time()
    for idx, row in enumerate(sel.itertuples(index=False)):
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
            if np.mean(np.isfinite(patch) & (patch != 0.0)) < 0.92:
                ok_all = False
                break
            patch = np.nan_to_num(patch, nan=0.0, posinf=0.0, neginf=0.0)
            if patch.shape != (128, 128):
                patch = np.asarray(Image.fromarray(patch).resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32)
            cut[band] = patch

        if not ok_all:
            continue

        rgb_sw, snr_sw = clean_lupton_rgb(cut["f115w"], cut["f150w"], cut["f277w"], weights=(1.65, 1.15, 0.72), q=9.0)
        rgb_lw, snr_lw = clean_lupton_rgb(cut["f150w"], cut["f277w"], cut["f444w"], weights=(1.45, 0.85, 1.15), q=9.0)
        if snr_sw < 30.0 or snr_lw < 30.0:
            continue

        im_sw, ok_sw = isolate_and_resize_256(rgb_sw)
        im_lw, ok_lw = isolate_and_resize_256(rgb_lw)
        if not (ok_sw and ok_lw):
            continue

        gid = f"{short_name}_{row.id}"
        Image.fromarray(im_sw).save(SW_DIR / f"{gid}.png")
        Image.fromarray(im_lw).save(LW_DIR / f"{gid}.png")
        d = row._asdict()
        d["gid"] = gid
        d["snr"] = float(min(snr_sw, snr_lw))
        kept.append(d)

        if (idx + 1) % 1000 == 0 or (idx + 1) == len(sel):
            print(f"  [{short_name}] {idx+1}/{len(sel)} -> {len(kept):,} ultra-clean galaxies ({time.time()-t0:.1f}s)", flush=True)

    del data, wcs_map
    gc.collect()

    # Clean up large temporary FITS mosaics for non-cached fields to preserve disk space
    if not keep_raw:
        for p in paths.values():
            if p.exists():
                p.unlink()
        print(f"  Cleaned temporary FITS mosaics for {short_name}", flush=True)

    df_out = pd.DataFrame(kept).reset_index(drop=True)
    df_out.to_parquet(field_pq, index=False)
    print(f"  Saved {len(df_out):,} ultra-clean JWST galaxies for {short_name}", flush=True)
    return df_out


def main() -> None:
    SW_DIR.mkdir(parents=True, exist_ok=True)
    LW_DIR.mkdir(parents=True, exist_ok=True)

    dfs = [process_field(sn, pref, keep) for sn, pref, keep in FIELDS]
    all_df = pd.concat(dfs, ignore_index=True)
    all_df.to_parquet(OUT_DIR / "jwst_multifield_ok.parquet", index=False)
    print(
        f"\nTOTAL ULTRA-CLEAN JWST GALAXIES (4 FIELDS, SNR>=30): {len(all_df):,} "
        f"| per-field: {all_df['field'].value_counts().to_dict()}",
        flush=True,
    )

    # Preview 12 ultra-clean high-SNR JWST galaxies across all 4 fields
    idxs = np.linspace(0, len(all_df) - 1, 12, dtype=int)
    fig, axes = plt.subplots(4, 6, figsize=(12.0, 8.2), facecolor="black")
    for k, i in enumerate(idxs):
        r = all_df.iloc[i]
        ax_sw = axes[k // 3, (k % 3) * 2]
        ax_lw = axes[k // 3, (k % 3) * 2 + 1]
        ax_sw.imshow(Image.open(SW_DIR / f"{r.gid}.png"))
        ax_lw.imshow(Image.open(LW_DIR / f"{r.gid}.png"))
        ax_sw.set_title(f"{r.field} SW z={r.z:.2f} M*={r.log_mstar:.1f}", color="#7dd3fc", fontsize=6.2, pad=2)
        ax_lw.set_title(f"LW SFR={r.log_sfr:+.1f} SNR={r.snr:.0f}", color="#fbbf24", fontsize=6.2, pad=2)
        ax_sw.axis("off")
        ax_lw.axis("off")
    fig.suptitle(
        f"Ultra-Clean 4-Field JWST NIRCam Galaxies (N={len(all_df):,}, SNR>=30): CEERS + GOODS-S + PRIMER-COSMOS + PRIMER-UDS",
        color="white",
        fontsize=10.2,
    )
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "preview_real_jwst_multifield_256.png", dpi=180, facecolor="black")
    plt.close(fig)
    print(f"Saved preview -> {FIG_DIR / 'preview_real_jwst_multifield_256.png'}", flush=True)


if __name__ == "__main__":
    main()
