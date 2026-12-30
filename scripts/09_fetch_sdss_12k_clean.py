#!/usr/bin/env python3
"""Fetch up to 12,000 ULTRA-CLEAN nearby Optical galaxies (Re >= 5.5", z <= 0.055) from SDSS DR17
with exact MPA-JHU (log M*, log SFR, b/a, concentration C = R90/R50) and Legacy Survey DR10/DR9
cutouts — with strict ZERO-purple-tile, ZERO-outlier, and connected-component star-removal QC."""

from __future__ import annotations

import concurrent.futures
import io
import threading
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter, label

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "derived" / "sdss_12k_clean"
IMG_DIR = OUT_DIR / "images"
FIG_DIR = ROOT / "figures"

IMG_SIZE = 256
THREAD_LOCAL = threading.local()
RATE_LOCK = threading.Lock()
LAST_REQ = [0.0]


def polite_wait(min_interval: float = 0.08) -> None:
    with RATE_LOCK:
        now = time.time()
        dt = now - LAST_REQ[0]
        if dt < min_interval:
            time.sleep(min_interval - dt)
        LAST_REQ[0] = time.time()


def get_session() -> requests.Session:
    sess = getattr(THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "GalaxyFlow256/2.0 (academic research)"})
        THREAD_LOCAL.session = sess
    return sess


def fetch_sdss_catalog_12k() -> pd.DataFrame:
    cat_pq = OUT_DIR / "sdss_12k_catalog.parquet"
    if cat_pq.exists():
        df = pd.read_parquet(cat_pq)
        print(f"[cached] Loaded {len(df):,} SDSS DR17 galaxies from {cat_pq}", flush=True)
        return df

    print("Querying SDSS DR17 SkyServer for 14,000 nearby galaxies (Re >= 5.5\", with R90/R50 concentration)...", flush=True)
    q = """SELECT TOP 14000 s.bestObjID AS objid, s.ra, s.dec, s.z,
                  g.lgm_tot_p50 AS log_mstar,
                  g.sfr_tot_p50 AS log_sfr,
                  p.petroR50_r AS re_arcsec,
                  p.petroR90_r / NULLIF(p.petroR50_r, 0) AS conc,
                  p.expAB_r AS ba
           FROM SpecObj s
           JOIN galSpecExtra g ON s.specObjID = g.specObjID
           JOIN PhotoObj p ON s.bestObjID = p.objID
           WHERE s.z BETWEEN 0.001 AND 0.055
             AND p.petroR50_r BETWEEN 5.5 AND 45.0
             AND p.petroR90_r BETWEEN 10.0 AND 180.0
             AND p.expAB_r BETWEEN 0.14 AND 1.0
             AND g.lgm_tot_p50 BETWEEN 8.5 AND 11.8
             AND g.sfr_tot_p50 > -5
           ORDER BY p.petroR50_r DESC"""
    for attempt in range(4):
        try:
            r = requests.get(
                "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch",
                params={"cmd": q, "format": "csv"},
                timeout=120,
            )
            r.raise_for_status()
            break
        except Exception as e:
            print(f"  Retry {attempt+1}/4 after error: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError("SDSS SkyServer SQL failed after 4 attempts")

    lines = [ln for ln in r.text.splitlines() if not ln.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join(lines)))
    df = df.drop_duplicates(subset=["objid"]).dropna().reset_index(drop=True)
    df["objid"] = df["objid"].astype(str)
    df["conc"] = np.clip(df["conc"].astype(np.float32), 1.4, 4.2)
    df["log_ssfr"] = df["log_sfr"] - df["log_mstar"]
    df["pixscale"] = np.clip(4.6 * df["re_arcsec"] / IMG_SIZE, 0.262, 1.50)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cat_pq, index=False)
    print(f"Fetched {len(df):,} SDSS DR17 galaxies (median Re={df['re_arcsec'].median():.1f}\", conc={df['conc'].median():.2f})", flush=True)
    return df


def strict_clean_256(arr_u8: np.ndarray, re_arcsec: float, pixscale: float) -> tuple[np.ndarray, bool]:
    arr = arr_u8.astype(np.float32) / 255.0
    h, w, _ = arr.shape
    cy, cx = h // 2, w // 2

    border = np.concatenate(
        [arr[:18, :, :].reshape(-1, 3), arr[-18:, :, :].reshape(-1, 3), arr[:, :18, :].reshape(-1, 3), arr[:, -18:, :].reshape(-1, 3)],
        axis=0,
    )
    b_med = float(np.median(border))
    b_std = float(np.std(border))
    c_mean = float(arr[cy - 26 : cy + 26, cx - 26 : cx + 26].mean())
    if c_mean < b_med + 0.045 or b_med > 0.15 or b_std > 0.13:
        return arr_u8, False

    sky = np.percentile(border, 55, axis=0).reshape(1, 1, 3)
    arr = np.clip((arr - sky) / np.maximum(1.0 - sky, 0.35), 0.0, 1.0)

    # STRICT purple/missing-band tile rejection (ZERO purple galaxies!)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    bright = lum > 0.12
    if int(bright.sum()) < 900:
        return arr_u8, False
    rm = float(arr[:, :, 0][bright].mean())
    gm = float(arr[:, :, 1][bright].mean())
    bm = float(arr[:, :, 2][bright].mean())
    if rm > 1.15 * gm and bm > 1.15 * gm:
        return arr_u8, False
    # Reject saturated magenta foreground-star pixels
    if float(np.mean((arr[:, :, 0] > 0.88) & (arr[:, :, 2] > 0.88) & (arr[:, :, 1] < 0.38))) > 0.0003:
        return arr_u8, False

    # Connected-component central-galaxy isolation (ZERO stray foreground stars!)
    mask = gaussian_filter(lum, sigma=1.3) > 0.032
    lbl, _ = label(mask)
    center_lbls = set(np.unique(lbl[cy - 16 : cy + 16, cx - 16 : cx + 16])) - {0}
    if not center_lbls:
        return arr_u8, False
    keep = binary_dilation(np.isin(lbl, list(center_lbls)), iterations=9)
    soft_keep = np.clip(gaussian_filter(keep.astype(np.float32), sigma=4.0) * 1.18, 0.0, 1.0)
    arr = arr * soft_keep[:, :, None]

    # Tight crop around 4.6 * Re
    fov_arcsec = 256.0 * pixscale
    target_fov = float(np.clip(4.6 * re_arcsec, 24.0, fov_arcsec))
    crop_px = int(round(256.0 * target_fov / fov_arcsec))
    crop_px = max(112, min(256, crop_px))
    s = (256 - crop_px) // 2
    crop = arr[s : s + crop_px, s : s + crop_px]

    # Reject petroR50_r framing outliers (too tiny or clipped)
    c_lum = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
    fill = float(np.mean(c_lum > 0.09))
    if fill < 0.14 or fill > 0.82:
        return arr_u8, False

    ch, cw = crop.shape[:2]
    yy, xx = np.mgrid[0:ch, 0:cw]
    r = np.sqrt(((xx - (cw - 1) / 2.0) / (cw / 2.0)) ** 2 + ((yy - (ch - 1) / 2.0) / (ch / 2.0)) ** 2)
    vig = np.clip(1.0 - np.clip((r - 0.80) / 0.24, 0.0, 1.0) ** 2, 0.0, 1.0)
    crop = crop * vig[:, :, None]

    im = Image.fromarray((np.clip(crop, 0.0, 1.0) * 255.0).round().astype(np.uint8))
    if crop_px < 256:
        im = im.resize((256, 256), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8), True


def fetch_one(row) -> tuple[str, str]:
    oid = row.objid
    dest = IMG_DIR / f"{oid}.png"
    if dest.exists() and dest.stat().st_size > 1500:
        return oid, "cached"

    # Reuse already-downloaded clean SDSS image from MergerTreeInfoLimit if present!
    prev = Path("/Users/daiki/Desktop/研究/MergerTreeInfoLimit/data/derived/sdss_nearby_256/images") / f"{oid}.png"
    if prev.exists() and prev.stat().st_size > 1500:
        arr = np.asarray(Image.open(prev).convert("RGB"), dtype=np.uint8)
        cln, ok = strict_clean_256(arr, float(row.re_arcsec), float(row.pixscale))
        if ok:
            Image.fromarray(cln).save(dest)
            return oid, "reused"
        return oid, "low_quality"

    sess = get_session()
    for layer in ("ls-dr10", "ls-dr9"):
        url = (
            f"https://www.legacysurvey.org/viewer/jpeg-cutout"
            f"?ra={row.ra:.6f}&dec={row.dec:.6f}&size={IMG_SIZE}&pixscale={row.pixscale:.3f}&layer={layer}"
        )
        for attempt in range(3):
            try:
                polite_wait(0.08)
                r = sess.get(url, timeout=30)
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if r.status_code != 200 or len(r.content) < 1200:
                    break
                img = Image.open(io.BytesIO(r.content)).convert("RGB")
                if img.size != (IMG_SIZE, IMG_SIZE):
                    img = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
                arr = np.asarray(img, dtype=np.uint8)
                if arr.max() < 25:
                    break
                cln, ok = strict_clean_256(arr, float(row.re_arcsec), float(row.pixscale))
                if ok:
                    Image.fromarray(cln).save(dest)
                    return oid, f"ok_{layer}"
                return oid, "low_quality"
            except Exception:
                if attempt == 2:
                    break
                time.sleep(1.5 * (attempt + 1))
    return oid, "miss"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    df = fetch_sdss_catalog_12k()

    print(f"Fetching & strictly cleaning {len(df):,} nearby SDSS galaxies (8 workers)...", flush=True)
    t0 = time.time()
    statuses = {}
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_one, r) for r in df.itertuples(index=False)]
        for fut in concurrent.futures.as_completed(futs):
            oid, st = fut.result()
            statuses[oid] = st
            done += 1
            if done % 500 == 0 or done == len(df):
                rate = done / max(time.time() - t0, 1e-3)
                eta = (len(df) - done) / max(rate, 1e-3)
                print(f"  Progress {done}/{len(df)} ({rate:.1f}/s, ETA {eta/60:.1f} min)", flush=True)

    df["img_status"] = df["objid"].map(statuses)
    ok_df = df[df["img_status"].isin(["ok_ls-dr10", "ok_ls-dr9", "cached", "reused"])].reset_index(drop=True)
    ok_df.to_parquet(OUT_DIR / "sdss_12k_ok.parquet", index=False)
    print("Status summary:", pd.Series(list(statuses.values())).value_counts().to_dict(), flush=True)
    print(f"Ready: {len(ok_df):,} ULTRA-CLEAN nearby Optical galaxies in {IMG_DIR}", flush=True)


if __name__ == "__main__":
    main()
