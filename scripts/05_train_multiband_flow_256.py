#!/usr/bin/env python3
"""Train Unified Multi-Band / Multi-Survey 256x256 Conditional Latent Flow Matching:
Conditions on 8D vector:
  [log M*, log SFR, log sSFR, b/a, z, is_optical_grz, is_jwst_sw_115_150_277, is_jwst_lw_150_277_444]
Combines:
  - Ultra-nearby Optical SDSS DR17 + Legacy DR10/DR9 (g, r, z)
  - High-SNR JWST NIRCam CEERS Short-Wave (F115W, F150W, F277W)
  - High-SNR JWST NIRCam CEERS Long-Wave  (F150W, F277W, F444W)
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from diffusers import AutoencoderKL
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.latent_flow_256 import LatentFlowMatching256, LatentUNet32, VAE_SCALE

# Reuse pre-encoded Optical SDSS+DR10 latents from MergerTreeInfoLimit if present
OPT_DIR = Path("/Users/daiki/Desktop/研究/MergerTreeInfoLimit/data/derived/sdss_nearby_256")
OPT_NPZ = OPT_DIR / "sdss_nearby_256_latents.npz"
OPT_PARQUET = OPT_DIR / "sdss_nearby_clean.parquet"
INIT_CKPT = Path("/Users/daiki/Desktop/研究/MergerTreeInfoLimit/results/models/latent_flow_256_nearby.pt")

JWST_DIR = ROOT / "data" / "derived" / "jwst_ceers_256"
JWST_SW_DIR = JWST_DIR / "images_sw"
JWST_LW_DIR = JWST_DIR / "images_lw"
JWST_NPZ = JWST_DIR / "jwst_ceers_256_latents_sw_lw.npz"

MODELS_DIR = ROOT / "results" / "models"
FIG_DIR = ROOT / "figures"
OUT_CKPT = MODELS_DIR / "galaxy_flow_256_multiband.pt"


def encode_jwst_latents(device: torch.device) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    ok_df = pd.read_parquet(JWST_DIR / "jwst_ceers_ok.parquet")
    if JWST_NPZ.exists():
        d = np.load(JWST_NPZ)
        print(f"[cached] Loaded {len(d['latents']):,} JWST dual-band latents from {JWST_NPZ}", flush=True)
        return d["latents"], d["cond_raw"], ok_df

    print(f"Pre-encoding {len(ok_df):,} JWST CEERS galaxies × 2 palettes (SW & LW) × 4 views in FP16 on {device}...", flush=True)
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

    for idx, row in enumerate(ok_df.itertuples(index=False)):
        base_c = [row.log_mstar, row.log_sfr, row.log_ssfr, row.ba, row.z]
        for img_dir, band_oh in [(JWST_SW_DIR, [0.0, 1.0, 0.0]), (JWST_LW_DIR, [0.0, 0.0, 1.0])]:
            arr = np.asarray(Image.open(img_dir / f"{row.gid}.png").convert("RGB"), dtype=np.uint8)
            c = np.array(base_c + band_oh, dtype=np.float32)
            views = [arr, np.rot90(arr, 1).copy(), np.rot90(arr, 2).copy(), np.fliplr(arr).copy()]
            for v in views:
                batch_imgs.append(v)
                batch_conds.append(c)
                if len(batch_imgs) >= 32:
                    flush()
        if (idx + 1) % 300 == 0 or (idx + 1) == len(ok_df):
            print(f"  Encoded {idx+1}/{len(ok_df)} JWST galaxies ({time.time()-t0:.1f}s)", flush=True)
    flush()

    del vae_enc
    if device.type == "mps":
        torch.mps.empty_cache()

    latents = np.concatenate(lat_chunks, axis=0)
    cond_raw = np.concatenate(cond_chunks, axis=0)
    np.savez_compressed(JWST_NPZ, latents=latents, cond_raw=cond_raw)
    print(f"Saved {len(latents):,} JWST latents ({latents.nbytes/1e6:.1f} MB) -> {JWST_NPZ}", flush=True)
    return latents, cond_raw, ok_df


def load_optical_latents() -> tuple[np.ndarray, np.ndarray]:
    d = np.load(OPT_NPZ)
    opt_df = pd.read_parquet(OPT_PARQUET)
    z_med = float(opt_df["z"].median())
    c4 = d["cond_raw"].astype(np.float32)  # [log_mstar, log_sfr, log_ssfr, ba]
    n = len(c4)
    z_col = np.full((n, 1), z_med, dtype=np.float32)
    band_oh = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (n, 1))
    cond8 = np.concatenate([c4, z_col, band_oh], axis=1)
    print(f"[cached] Loaded {n:,} Optical SDSS+DR10 latents (median z={z_med:.3f})", flush=True)
    return d["latents"], cond8


def warm_start_from_4d(model: LatentFlowMatching256, ckpt_4d: Path, device: torch.device) -> None:
    if not ckpt_4d.exists():
        return
    ck = torch.load(ckpt_4d, map_location=device, weights_only=False)
    src = ck["ema_state"]
    dst = model.state_dict()
    loaded = 0
    for k, v in src.items():
        if k in dst and dst[k].shape == v.shape:
            dst[k].copy_(v)
            loaded += 1
        elif k == "unet.cond_mlp.0.weight":
            # Expand (384, 5) -> (384, 9): keep [mstar, sfr, ssfr, ba] and mask col, zero-init [z, b0, b1, b2]
            nn_w = dst[k].clone().zero_()
            nn_w[:, :4].copy_(v[:, :4])
            nn_w[:, 8:9].copy_(v[:, 4:5])
            dst[k].copy_(nn_w)
            loaded += 1
    model.load_state_dict(dst)
    print(f"Warm-started 8D multi-band model from {ckpt_4d.name} ({loaded} tensors transferred)", flush=True)


@torch.no_grad()
def decode_latents(vae: AutoencoderKL, z: torch.Tensor, batch_size: int = 8) -> np.ndarray:
    imgs = []
    for i in range(0, len(z), batch_size):
        zb = z[i : i + batch_size]
        x = vae.decode(zb / VAE_SCALE).sample
        x = ((x.clamp(-1.0, 1.0) + 1.0) * 0.5).cpu().numpy()
        imgs.append(np.transpose(x, (0, 2, 3, 1)))
    return np.concatenate(imgs, axis=0)


def save_multiband_verification(
    ema_model: LatentFlowMatching256,
    vae: AutoencoderKL,
    cond_mean: np.ndarray,
    cond_std: np.ndarray,
    jwst_df: pd.DataFrame,
    device: torch.device,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Band-Conditioned Comparison: Optical (g,r,z) vs JWST SW (F115W/150W/277W) vs JWST LW (F150W/277W/444W)
    cases = [
        (10.8, +0.6, 0.84, 0.4, "Massive Grand Spiral\n(M*=10.8, SFR=+0.6)"),
        (10.5, +0.8, 0.80, 0.8, "Star-Forming Spiral\n(M*=10.5, SFR=+0.8)"),
        (10.4, -0.5, 0.78, 0.6, "Barred / S0 Disk\n(M*=10.4, SFR=-0.5)"),
        (10.2, +0.5, 0.45, 0.7, "Tilted Dusty Disk\n(M*=10.2, b/a=0.45)"),
        (9.8, +0.4, 0.80, 1.2, "High-z Blue Spiral\n(M*=9.8, z=1.2)"),
        (9.3, +0.1, 0.78, 1.8, "High-z Clumpy Dwarf\n(M*=9.3, z=1.8)"),
    ]
    band_defs = [
        ("Optical SDSS+DR10\n(g, r, z)", [1.0, 0.0, 0.0], 0.02, "#60a5fa"),
        ("JWST NIRCam SW\n(F115W, F150W, F277W)", [0.0, 1.0, 0.0], None, "#38bdf8"),
        ("JWST NIRCam LW\n(F150W, F277W, F444W)", [0.0, 0.0, 1.0], None, "#fbbf24"),
    ]

    fig, axes = plt.subplots(len(cases), 3, figsize=(8.8, 15.5), facecolor="black")
    for c_idx, (b_title, b_oh, z_override, col_hex) in enumerate(band_defs):
        conds = []
        for ms, sf, ba, zval, _ in cases:
            zv = z_override if z_override is not None else zval
            conds.append([ms, sf, sf - ms, ba, zv] + b_oh)
        c_norm = (np.array(conds, dtype=np.float32) - cond_mean) / cond_std
        # Same seed across all 3 band modes -> direct visual band translation!
        z_lat = ema_model.sample_latents(torch.tensor(c_norm, device=device), n_steps=50, cfg_scale=2.4, seed=2026)
        imgs = decode_latents(vae, z_lat)
        for r_idx in range(len(cases)):
            ax = axes[r_idx, c_idx]
            ax.imshow(np.clip(imgs[r_idx], 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#222222")
            if r_idx == 0:
                ax.set_title(b_title, color=col_hex, fontsize=9.5, pad=6)
            if c_idx == 0:
                ax.set_ylabel(cases[r_idx][4], color="white", fontsize=8.0)

    fig.suptitle(
        "GalaxyFlow256 Multi-Band Conditioning: Same Physical Galaxy Across Optical & JWST NIRCam Bands",
        color="white",
        fontsize=11.0,
        y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(FIG_DIR / "fig_multiband_comparison_256.png", dpi=190, facecolor="black")
    plt.close(fig)
    print(f"Saved multi-band comparison -> {FIG_DIR / 'fig_multiband_comparison_256.png'}", flush=True)

    # 2. Real JWST CEERS vs Generated JWST (SW & LW) at identical (z, M*, SFR, b/a)
    targets = [
        (10.6, +0.8, 0.80, 0.5, "Massive z~0.5 Spiral"),
        (10.4, +1.0, 0.78, 0.9, "Massive z~0.9 Disk"),
        (10.2, +0.6, 0.45, 0.8, "Tilted z~0.8 Disk"),
        (9.9, +0.7, 0.80, 1.3, "Mid-Mass z~1.3"),
        (9.6, +0.5, 0.78, 1.8, "High-z z~1.8"),
        (9.3, +0.2, 0.75, 2.3, "Early z~2.3 Dwarf"),
    ]
    lm = jwst_df["log_mstar"].to_numpy()
    lsfr = jwst_df["log_sfr"].to_numpy()
    lssfr = jwst_df["log_ssfr"].to_numpy()
    ba = jwst_df["ba"].to_numpy()
    zz = jwst_df["z"].to_numpy()

    picked = []
    for tm, ts, tb, tz, _ in targets:
        dist = ((lm - tm) / 0.35) ** 2 + ((lsfr - ts) / 0.50) ** 2 + ((ba - tb) / 0.18) ** 2 + ((zz - tz) / 0.25) ** 2
        picked.append(int(np.argmin(dist)))

    fig, axes = plt.subplots(len(picked), 4, figsize=(9.4, 13.8), facecolor="black")
    c_sw = np.array([[lm[i], lsfr[i], lssfr[i], ba[i], zz[i], 0.0, 1.0, 0.0] for i in picked], dtype=np.float32)
    c_lw = np.array([[lm[i], lsfr[i], lssfr[i], ba[i], zz[i], 0.0, 0.0, 1.0] for i in picked], dtype=np.float32)
    z_sw = ema_model.sample_latents(torch.tensor((c_sw - cond_mean) / cond_std, device=device), n_steps=50, cfg_scale=2.4, seed=99)
    z_lw = ema_model.sample_latents(torch.tensor((c_lw - cond_mean) / cond_std, device=device), n_steps=50, cfg_scale=2.4, seed=99)
    g_sw = decode_latents(vae, z_sw)
    g_lw = decode_latents(vae, z_lw)

    titles = ["REAL JWST SW", "Gen JWST SW", "REAL JWST LW", "Gen JWST LW"]
    tcols = ["#38bdf8", "#4ade80", "#fbbf24", "#4ade80"]
    for r, idx in enumerate(picked):
        gid = jwst_df.at[idx, "gid"]
        r_sw = np.asarray(Image.open(JWST_SW_DIR / f"{gid}.png").convert("RGB"), dtype=np.float32) / 255.0
        r_lw = np.asarray(Image.open(JWST_LW_DIR / f"{gid}.png").convert("RGB"), dtype=np.float32) / 255.0
        imgs_row = [r_sw, np.clip(g_sw[r], 0, 1), r_lw, np.clip(g_lw[r], 0, 1)]
        for c in range(4):
            ax = axes[r, c]
            ax.imshow(imgs_row[c])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#222222")
            if r == 0:
                ax.set_title(titles[c], color=tcols[c], fontsize=9.2, pad=5)
            if c == 0:
                ax.set_ylabel(
                    f"{targets[r][4]}\n$z={zz[idx]:.2f}, M_*={lm[idx]:.1f}$\nSFR$={lsfr[idx]:+.1f}$",
                    color="white",
                    fontsize=7.6,
                )

    fig.suptitle(
        "Real JWST CEERS vs Generated JWST (256×256) at Identical $(z, M_*, \\mathrm{SFR}, b/a)$",
        color="white",
        fontsize=11.0,
        y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(FIG_DIR / "fig_real_vs_generated_jwst_256.png", dpi=180, facecolor="black")
    plt.close(fig)
    print(f"Saved Real vs Gen JWST comparison -> {FIG_DIR / 'fig_real_vs_generated_jwst_256.png'}", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    jwst_lat, jwst_cond, jwst_df = encode_jwst_latents(device)
    opt_lat, opt_cond = load_optical_latents()

    latents_all = np.concatenate([opt_lat, jwst_lat], axis=0)
    cond_raw_all = np.concatenate([opt_cond, jwst_cond], axis=0)

    # Normalize continuous 5D features; keep 3D one-hot band flags in {0, 1}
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

    base_dim = 96
    unet = LatentUNet32(latent_ch=4, cond_in_dim=8, base_dim=base_dim)
    model = LatentFlowMatching256(unet).to(device)
    warm_start_from_4d(model, INIT_CKPT, device)
    ema_model = copy.deepcopy(model).eval()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    use_bf16 = device.type == "mps"
    print(
        f"\nTraining Unified Multi-Band (Optical + JWST SW + JWST LW) 256x256 Latent Flow on {device} | "
        f"N_views={len(ds):,} (Opt={len(opt_lat):,}, JWST={len(jwst_lat):,}) | epochs={args.epochs} ({len(loader)} steps/ep)",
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
            step += 1
            decay = min(0.996, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(decay).add_(p, alpha=1.0 - decay)
            losses.append(float(loss.item()))
        sched.step()
        if ep in (1, 5, 10) or ep % 5 == 0 or ep == args.epochs:
            print(f"  ep {ep:03d}/{args.epochs} (step {step}) | loss={np.mean(losses):.4f} | {(time.time()-t0)/60:.1f} min", flush=True)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "ema_state": {k: v.cpu() for k, v in ema_model.state_dict().items()},
            "cond_mean": cond_mean,
            "cond_std": cond_std,
            "base_dim": base_dim,
            "cond_in_dim": 8,
            "band_modes": ["optical_grz", "jwst_sw_115_150_277", "jwst_lw_150_277_444"],
        },
        OUT_CKPT,
    )
    print(f"Saved multi-band checkpoint -> {OUT_CKPT}", flush=True)

    vae_dec = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()
    save_multiband_verification(ema_model, vae_dec, cond_mean, cond_std, jwst_df, device)


if __name__ == "__main__":
    main()
