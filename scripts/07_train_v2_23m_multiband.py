#!/usr/bin/env python3
"""Train GalaxyFlow256 v2 — High-Capacity (23.1M params, base_dim=128) Multi-Band 256x256
Conditional Latent Flow Matching on:
  - Optical (g, r, z): 2,502 ultra-nearby SDSS DR17+DR10 (Re>=7.5") + 2,007 crisp MaNGA DR17+DR9 (Re>=6.8",
    quantile-aligned to MPA-JHU total SFR) = 4,509 crisp Optical galaxies (~19,212 views)
  - JWST NIRCam (SW: F115W/150W/277W & LW: F150W/277W/444W): 4-field ultra-clean (SNR>=30)
    CEERS + GOODS-S + PRIMER-COSMOS + PRIMER-UDS galaxies (~30,000+ views)
"""

from __future__ import annotations

import copy
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from diffusers import AutoencoderKL
from PIL import Image
from scipy.ndimage import laplace
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.latent_flow_256 import LatentFlowMatching256, LatentUNet32, VAE_SCALE

# Cached Optical datasets (SDSS+DR10 and Crisp MaNGA+DR9)
SDSS_DIR = Path("/Users/daiki/Desktop/研究/MergerTreeInfoLimit/data/derived/sdss_nearby_256")
SDSS_NPZ = SDSS_DIR / "sdss_nearby_256_latents.npz"
SDSS_PQ = SDSS_DIR / "sdss_nearby_clean.parquet"

MANGA_DIR = Path("/Users/daiki/Desktop/研究/MergerTreeInfoLimit/data/derived/manga_crisp_256")
MANGA_NPZ = MANGA_DIR / "manga_crisp_256_latents_4x.npz"
MANGA_PQ = MANGA_DIR / "manga_crisp_256_ok.parquet"

# New 4-field ultra-clean JWST dataset
JWST_DIR = ROOT / "data" / "derived" / "jwst_multifield_256"
JWST_SW_DIR = JWST_DIR / "images_sw"
JWST_LW_DIR = JWST_DIR / "images_lw"
JWST_NPZ = JWST_DIR / "jwst_multifield_256_latents.npz"

MODELS_DIR = ROOT / "results" / "models"
FIG_DIR = ROOT / "figures"
OUT_CKPT = MODELS_DIR / "galaxy_flow_256_multiband.pt"


def quantile_map(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Monotone quantile mapping from src distribution to ref distribution."""
    order = np.argsort(src)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = (np.arange(len(src)) + 0.5) / len(src)
    q = np.clip(ranks, 0.005, 0.995)
    return np.quantile(ref, q).astype(np.float32)


def load_combined_optical_latents() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    d_sdss = np.load(SDSS_NPZ)
    df_sdss = pd.read_parquet(SDSS_PQ)
    c4_s = d_sdss["cond_raw"].astype(np.float32)
    z_s = np.full((len(c4_s), 1), float(df_sdss["z"].median()), dtype=np.float32)
    oh_opt_s = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(c4_s), 1))
    cond8_s = np.concatenate([c4_s, z_s, oh_opt_s], axis=1)

    d_manga = np.load(MANGA_NPZ)
    df_manga = pd.read_parquet(MANGA_PQ)
    c4_m = d_manga["cond_raw"].astype(np.float32).copy()
    # Align MaNGA fiber-aperture SFR to SDSS MPA-JHU total SFR scale so Optical conditions are 100% unified!
    c4_m[:, 1] = quantile_map(c4_m[:, 1], c4_s[:, 1])
    c4_m[:, 2] = c4_m[:, 1] - c4_m[:, 0]
    z_m = np.full((len(c4_m), 1), float(df_manga["z"].median()), dtype=np.float32)
    oh_opt_m = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(c4_m), 1))
    cond8_m = np.concatenate([c4_m, z_m, oh_opt_m], axis=1)

    opt_lat = np.concatenate([d_sdss["latents"], d_manga["latents"]], axis=0)
    opt_cond = np.concatenate([cond8_s, cond8_m], axis=0)
    print(f"[cached] Combined Optical latents: {len(opt_lat):,} views (SDSS={len(c4_s):,} + MaNGA={len(c4_m):,})", flush=True)
    return opt_lat, opt_cond, df_sdss


def encode_multifield_jwst(device: torch.device) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    ok_df = pd.read_parquet(JWST_DIR / "jwst_multifield_ok.parquet")
    if JWST_NPZ.exists():
        d = np.load(JWST_NPZ)
        print(f"[cached] Loaded {len(d['latents']):,} 4-field JWST latents from {JWST_NPZ}", flush=True)
        return d["latents"], d["cond_raw"], ok_df

    print(f"Pre-encoding {len(ok_df):,} ultra-clean 4-field JWST galaxies × 2 palettes × 4 views in FP16 on {device}...", flush=True)
    vae_enc = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float16).to(device).eval()
    lat_chunks, cond_chunks, batch_imgs, batch_conds = [], [], [], []
    t0 = time.time()

    def flush():
        if not batch_imgs:
            return
        x = torch.from_numpy(np.stack(batch_imgs, axis=0)).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        x = x.to(device=device, dtype=torch.float16)
        with torch.no_grad():
            z = vae_enc.encode(x).latent_dist.mean * VAE_SCALE
        lat_chunks.append(z.cpu().numpy().astype(np.float16))
        cond_chunks.append(np.stack(batch_conds, axis=0).astype(np.float32))
        batch_imgs.clear()
        batch_conds.clear()

    kept_rows = []
    for idx, row in enumerate(ok_df.itertuples(index=False)):
        arr_sw = np.asarray(Image.open(JWST_SW_DIR / f"{row.gid}.png").convert("RGB"), dtype=np.uint8)
        arr_lw = np.asarray(Image.open(JWST_LW_DIR / f"{row.gid}.png").convert("RGB"), dtype=np.uint8)
        # Reject rare saturated JWST 6-spike foreground stars (black saturated hole at LW center)
        if arr_lw[124:132, 124:132].mean() < 22 and arr_lw[110:146, 110:146].max() > 120:
            continue
        kept_rows.append(row._asdict())
        base_c = [row.log_mstar, row.log_sfr, row.log_ssfr, row.ba, row.z]
        for arr, band_oh in [(arr_sw, [0.0, 1.0, 0.0]), (arr_lw, [0.0, 0.0, 1.0])]:
            c = np.array(base_c + band_oh, dtype=np.float32)
            if float(row.snr) >= 80.0:
                fl = np.fliplr(arr).copy()
                views = [
                    arr, np.rot90(arr, 1).copy(), np.rot90(arr, 2).copy(), np.rot90(arr, 3).copy(),
                    fl, np.rot90(fl, 1).copy(), np.rot90(fl, 2).copy(), np.rot90(fl, 3).copy(),
                ]
            else:
                views = [arr, np.rot90(arr, 1).copy(), np.rot90(arr, 2).copy(), np.fliplr(arr).copy()]
            for v in views:
                batch_imgs.append(v)
                batch_conds.append(c)
                if len(batch_imgs) >= 32:
                    flush()
        if (idx + 1) % 400 == 0 or (idx + 1) == len(ok_df):
            print(f"  Encoded {idx+1}/{len(ok_df)} JWST galaxies ({time.time()-t0:.1f}s)", flush=True)
    flush()
    ok_df = pd.DataFrame(kept_rows).reset_index(drop=True)

    del vae_enc
    if device.type == "mps":
        torch.mps.empty_cache()

    latents = np.concatenate(lat_chunks, axis=0)
    cond_raw = np.concatenate(cond_chunks, axis=0)
    np.savez_compressed(JWST_NPZ, latents=latents, cond_raw=cond_raw)
    print(f"Saved {len(latents):,} 4-field JWST latents ({latents.nbytes/1e6:.1f} MB) -> {JWST_NPZ}", flush=True)
    return latents, cond_raw, ok_df


@torch.no_grad()
def decode_latents(vae: AutoencoderKL, z: torch.Tensor, batch_size: int = 8) -> np.ndarray:
    imgs = []
    for i in range(0, len(z), batch_size):
        zb = z[i : i + batch_size]
        x = vae.decode(zb / VAE_SCALE).sample
        x = ((x.clamp(-1.0, 1.0) + 1.0) * 0.5).cpu().numpy()
        imgs.append(np.transpose(x, (0, 2, 3, 1)))
    return np.concatenate(imgs, axis=0)


def save_all_v2_figures(
    ema_model: LatentFlowMatching256,
    vae: AutoencoderKL,
    cond_mean: np.ndarray,
    cond_std: np.ndarray,
    sdss_df: pd.DataFrame,
    jwst_df: pd.DataFrame,
    device: torch.device,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Optical 5x5 (M*, SFR) Grid
    mstars = [9.2, 9.7, 10.2, 10.6, 11.0]
    sfrs = [-1.8, -1.0, -0.3, +0.3, +0.9]
    conds = [[ms, sf, sf - ms, 0.82, 0.024, 1.0, 0.0, 0.0] for ms in reversed(mstars) for sf in sfrs]
    c_norm = (np.array(conds, dtype=np.float32) - cond_mean) / cond_std
    z = ema_model.sample_latents(torch.tensor(c_norm, device=device), n_steps=50, cfg_scale=2.4, seed=42)
    imgs = decode_latents(vae, z)

    fig, axes = plt.subplots(5, 5, figsize=(10.5, 10.5), facecolor="black")
    for idx, ax in enumerate(axes.flat):
        r, col = divmod(idx, 5)
        ax.imshow(np.clip(imgs[idx], 0, 1))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#1e1e1e")
        if r == 4:
            ax.set_xlabel(f"{sfrs[col]:+.1f}", color="white", fontsize=9.5)
        if col == 0:
            ax.set_ylabel(f"{list(reversed(mstars))[r]:.1f}", color="white", fontsize=9.5)
    fig.suptitle(
        "GalaxyFlow256 v2 (23M, Optical g,r,z, b/a=0.82): $\\log_{10}(M_*/M_\\odot)$ vs $\\log_{10}(\\mathrm{SFR})$",
        color="white", fontsize=10.8, y=0.98,
    )
    fig.supxlabel(r"Total $\log_{10}(\mathrm{SFR}\,/\,M_\odot\,\mathrm{yr}^{-1})$", color="white", fontsize=11, y=0.02)
    fig.supylabel(r"$\log_{10}(M_*\,/\,M_\odot)$", color="white", fontsize=11, x=0.02)
    plt.tight_layout(rect=[0.04, 0.04, 0.99, 0.95])
    fig.savefig(FIG_DIR / "fig_diffusion_grid_mstar_sfr.png", dpi=220, facecolor="black")
    fig.savefig(FIG_DIR / "fig_diffusion_grid_mstar_sfr.pdf", facecolor="black")
    plt.close(fig)

    # 2. Multi-Band Conditioning Comparison (Optical vs JWST-SW vs JWST-LW from identical seed)
    cases = [
        (10.8, +0.6, 0.84, 0.45, "Massive Grand Spiral\n(M*=10.8, SFR=+0.6)"),
        (10.5, +0.8, 0.80, 0.75, "Star-Forming Spiral\n(M*=10.5, SFR=+0.8)"),
        (10.4, -0.5, 0.78, 0.60, "Barred / S0 Disk\n(M*=10.4, SFR=-0.5)"),
        (10.2, +0.5, 0.45, 0.70, "Tilted Dusty Disk\n(M*=10.2, b/a=0.45)"),
        (9.8, +0.5, 0.80, 1.15, "High-z Blue Spiral\n(M*=9.8, z=1.15)"),
        (9.4, +0.3, 0.78, 1.65, "High-z Clumpy Disk\n(M*=9.4, z=1.65)"),
    ]
    band_defs = [
        ("Optical SDSS+MaNGA\n(g, r, z)", [1.0, 0.0, 0.0], 0.024, "#60a5fa"),
        ("JWST NIRCam SW\n(F115W, F150W, F277W)", [0.0, 1.0, 0.0], None, "#38bdf8"),
        ("JWST NIRCam LW\n(F150W, F277W, F444W)", [0.0, 0.0, 1.0], None, "#fbbf24"),
    ]
    fig, axes = plt.subplots(len(cases), 3, figsize=(8.8, 15.5), facecolor="black")
    for c_idx, (b_title, b_oh, z_override, col_hex) in enumerate(band_defs):
        c_list = [[ms, sf, sf - ms, ba, z_override if z_override is not None else zv] + b_oh for ms, sf, ba, zv, _ in cases]
        c_n = (np.array(c_list, dtype=np.float32) - cond_mean) / cond_std
        z_lat = ema_model.sample_latents(torch.tensor(c_n, device=device), n_steps=50, cfg_scale=2.45, seed=2026)
        im_b = decode_latents(vae, z_lat)
        for r_idx in range(len(cases)):
            ax = axes[r_idx, c_idx]
            ax.imshow(np.clip(im_b[r_idx], 0, 1))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#222222")
            if r_idx == 0:
                ax.set_title(b_title, color=col_hex, fontsize=9.5, pad=6)
            if c_idx == 0:
                ax.set_ylabel(cases[r_idx][4], color="white", fontsize=8.0)
    fig.suptitle(
        "GalaxyFlow256 v2 (23M, 4-Field JWST + 4.5k Optical): Same Physical Galaxy Across Bands",
        color="white", fontsize=10.6, y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(FIG_DIR / "fig_multiband_comparison_256.png", dpi=190, facecolor="black")
    plt.close(fig)

    # 3. Real JWST (4-field) vs Generated JWST (SW & LW) at identical (z, M*, SFR, b/a)
    targets = [
        (10.7, +0.8, 0.82, 0.5, "Massive z~0.5 Spiral"),
        (10.5, +1.0, 0.80, 0.85, "Massive z~0.85 Spiral"),
        (10.3, +0.6, 0.45, 0.75, "Tilted z~0.75 Disk"),
        (10.0, +0.8, 0.80, 1.25, "Mid-Mass z~1.25"),
        (9.7, +0.6, 0.78, 1.65, "High-z z~1.65"),
        (9.4, +0.4, 0.76, 2.15, "Early z~2.15 Disk"),
    ]
    lm, lsfr, lssfr, ba, zz = (
        jwst_df["log_mstar"].to_numpy(), jwst_df["log_sfr"].to_numpy(),
        jwst_df["log_ssfr"].to_numpy(), jwst_df["ba"].to_numpy(), jwst_df["z"].to_numpy(),
    )
    picked = [
        int(np.argmin(((lm - tm) / 0.35) ** 2 + ((lsfr - ts) / 0.50) ** 2 + ((ba - tb) / 0.16) ** 2 + ((zz - tz) / 0.25) ** 2))
        for tm, ts, tb, tz, _ in targets
    ]
    c_sw = np.array([[lm[i], lsfr[i], lssfr[i], ba[i], zz[i], 0.0, 1.0, 0.0] for i in picked], dtype=np.float32)
    c_lw = np.array([[lm[i], lsfr[i], lssfr[i], ba[i], zz[i], 0.0, 0.0, 1.0] for i in picked], dtype=np.float32)
    g_sw = decode_latents(vae, ema_model.sample_latents(torch.tensor((c_sw - cond_mean) / cond_std, device=device), n_steps=50, cfg_scale=2.45, seed=99))
    g_lw = decode_latents(vae, ema_model.sample_latents(torch.tensor((c_lw - cond_mean) / cond_std, device=device), n_steps=50, cfg_scale=2.45, seed=99))

    fig, axes = plt.subplots(len(picked), 4, figsize=(9.4, 13.8), facecolor="black")
    titles = ["REAL JWST SW", "Gen JWST SW", "REAL JWST LW", "Gen JWST LW"]
    tcols = ["#38bdf8", "#4ade80", "#fbbf24", "#4ade80"]
    for r, idx in enumerate(picked):
        gid = jwst_df.at[idx, "gid"]
        r_sw = np.asarray(Image.open(JWST_SW_DIR / f"{gid}.png").convert("RGB"), dtype=np.float32) / 255.0
        r_lw = np.asarray(Image.open(JWST_LW_DIR / f"{gid}.png").convert("RGB"), dtype=np.float32) / 255.0
        for c, im in enumerate([r_sw, np.clip(g_sw[r], 0, 1), r_lw, np.clip(g_lw[r], 0, 1)]):
            ax = axes[r, c]
            ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#222222")
            if r == 0:
                ax.set_title(titles[c], color=tcols[c], fontsize=9.2, pad=5)
            if c == 0:
                ax.set_ylabel(f"{targets[r][4]}\n$z={zz[idx]:.2f}, M_*={lm[idx]:.1f}$\nSFR$={lsfr[idx]:+.1f}$", color="white", fontsize=7.6)
    fig.suptitle("GalaxyFlow256 v2: Real 4-Field JWST vs Generated JWST (256×256) at Identical $(z, M_*, \\mathrm{SFR}, b/a)$", color="white", fontsize=10.6, y=0.992)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(FIG_DIR / "fig_real_vs_generated_jwst_256.png", dpi=180, facecolor="black")
    plt.close(fig)
    print("Saved all v2 verification figures in", FIG_DIR, flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.2e-4)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    jwst_lat, jwst_cond, jwst_df = encode_multifield_jwst(device)
    opt_lat, opt_cond, sdss_df = load_combined_optical_latents()

    latents_all = np.concatenate([opt_lat, jwst_lat], axis=0)
    cond_raw_all = np.concatenate([opt_cond, jwst_cond], axis=0)

    cond_mean = np.zeros(8, dtype=np.float32)
    cond_std = np.ones(8, dtype=np.float32)
    cond_mean[:5] = cond_raw_all[:, :5].mean(axis=0)
    cond_std[:5] = np.maximum(cond_raw_all[:, :5].std(axis=0), 1e-4)
    cond_norm = (cond_raw_all - cond_mean) / cond_std

    ds = TensorDataset(
        torch.from_numpy(latents_all.astype(np.float32)),
        torch.from_numpy(cond_norm.astype(np.float32)),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    # Upgraded 23.1M-param LatentUNet32 (base_dim=128: 128 -> 256 -> 512)
    base_dim = 128
    unet = LatentUNet32(latent_ch=4, cond_in_dim=8, base_dim=base_dim)
    model = LatentFlowMatching256(unet).to(device)
    ema_model = copy.deepcopy(model).eval()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = len(loader) * args.epochs
    warmup_steps = min(600, total_steps // 12)

    def lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(max(warmup_steps, 1))
        prog = float(st - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_bf16 = device.type == "mps"
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"\nTraining GalaxyFlow256 v2 ({n_params:.1f}M params, base_dim={base_dim}, bf16={use_bf16}) on {device} | "
        f"N_views={len(ds):,} (Opt={len(opt_lat):,}, 4-field JWST={len(jwst_lat):,}) | "
        f"epochs={args.epochs} ({len(loader)} steps/ep, total {total_steps:,} steps)",
        flush=True,
    )
    t0 = time.time()
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for z, c in loader:
            z, c = z.to(device), c.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("mps", dtype=torch.bfloat16, enabled=use_bf16):
                loss = model.training_loss(z, c, p_uncond=0.12)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            decay = min(0.998, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(decay).add_(p, alpha=1.0 - decay)
            losses.append(float(loss.item()))

        if ep in (1, 3, 5) or ep % 5 == 0 or ep == args.epochs:
            print(
                f"  ep {ep:03d}/{args.epochs} (step {step}) | loss={np.mean(losses):.4f} | "
                f"lr={sched.get_last_lr()[0]:.2e} | {(time.time()-t0)/60:.1f} min",
                flush=True,
            )
        if ep in (15, 25) and ep < args.epochs:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "ema_state": {k: v.cpu() for k, v in ema_model.state_dict().items()},
                    "cond_mean": cond_mean, "cond_std": cond_std, "base_dim": base_dim, "cond_in_dim": 8,
                    "band_modes": ["optical_grz", "jwst_sw_115_150_277", "jwst_lw_150_277_444"],
                },
                OUT_CKPT,
            )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "ema_state": {k: v.cpu() for k, v in ema_model.state_dict().items()},
            "cond_mean": cond_mean, "cond_std": cond_std, "base_dim": base_dim, "cond_in_dim": 8,
            "band_modes": ["optical_grz", "jwst_sw_115_150_277", "jwst_lw_150_277_444"],
        },
        OUT_CKPT,
    )
    print(f"Saved GalaxyFlow256 v2 checkpoint -> {OUT_CKPT}", flush=True)

    vae_dec = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()
    save_all_v2_figures(ema_model, vae_dec, cond_mean, cond_std, sdss_df, jwst_df, device)


if __name__ == "__main__":
    main()
