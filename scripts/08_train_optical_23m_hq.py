#!/usr/bin/env python3
"""Train dedicated high-capacity (23.1M params, base_dim=128) Optical-only 256x256
Conditional Latent Flow Matching model on 4,509 crisp nearby galaxies (19,212 views):
  - 2,502 ultra-nearby SDSS DR17 + Legacy Survey DR10/DR9 (Re >= 7.5")
  - 2,007 tightly-framed nearby MaNGA DR17 + Legacy Survey DR9 (Re >= 6.8", MPA-JHU SFR aligned)
Conditioning (4D): [log M*, log SFR, log sSFR, b/a]
Warm-starts convolutional & attention backbone from v2 23.1M checkpoint for ultra-fast, razor-sharp convergence.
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

SDSS_DIR = Path("/Users/daiki/Desktop/研究/MergerTreeInfoLimit/data/derived/sdss_nearby_256")
SDSS_IMG_DIR = SDSS_DIR / "images"
SDSS_NPZ = SDSS_DIR / "sdss_nearby_256_latents.npz"
SDSS_PQ = SDSS_DIR / "sdss_nearby_clean.parquet"

MANGA_DIR = Path("/Users/daiki/Desktop/研究/MergerTreeInfoLimit/data/derived/manga_crisp_256")
MANGA_NPZ = MANGA_DIR / "manga_crisp_256_latents_4x.npz"

MODELS_DIR = ROOT / "results" / "models"
FIG_DIR = ROOT / "figures"
WARM_CKPT = MODELS_DIR / "galaxy_flow_256_multiband.pt"
OUT_CKPT = MODELS_DIR / "galaxy_flow_256_optical.pt"


def quantile_map(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    order = np.argsort(src)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = (np.arange(len(src)) + 0.5) / len(src)
    q = np.clip(ranks, 0.005, 0.995)
    return np.quantile(ref, q).astype(np.float32)


def load_optical_4d() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    d_sdss = np.load(SDSS_NPZ)
    df_sdss = pd.read_parquet(SDSS_PQ)
    c4_s = d_sdss["cond_raw"].astype(np.float32)

    d_manga = np.load(MANGA_NPZ)
    c4_m = d_manga["cond_raw"].astype(np.float32).copy()
    # Unify MaNGA fiber SFR to SDSS MPA-JHU total SFR distribution
    c4_m[:, 1] = quantile_map(c4_m[:, 1], c4_s[:, 1])
    c4_m[:, 2] = c4_m[:, 1] - c4_m[:, 0]

    latents = np.concatenate([d_sdss["latents"], d_manga["latents"]], axis=0)
    cond4 = np.concatenate([c4_s, c4_m], axis=0)
    print(f"Loaded {len(latents):,} crisp Optical views (SDSS={len(c4_s):,} + MaNGA={len(c4_m):,})", flush=True)
    return latents, cond4, df_sdss


def warm_start_optical_from_8d(model: LatentFlowMatching256, ckpt_8d: Path, device: torch.device) -> None:
    if not ckpt_8d.exists():
        return
    ck = torch.load(ckpt_8d, map_location=device, weights_only=False)
    if int(ck.get("base_dim", 0)) != 128:
        return
    src = ck["ema_state"]
    dst = model.state_dict()
    loaded = 0
    for k, v in src.items():
        if k in dst and dst[k].shape == v.shape:
            dst[k].copy_(v)
            loaded += 1
        elif k == "unet.cond_mlp.0.weight":
            # Slice (512, 9) -> (512, 5): keep [log M*, log SFR, log sSFR, b/a] and cond_mask
            w5 = dst[k].clone().zero_()
            w5[:, :4].copy_(v[:, :4])
            w5[:, 4:5].copy_(v[:, 8:9])
            dst[k].copy_(w5)
            loaded += 1
    model.load_state_dict(dst)
    print(f"Warm-started 23.1M Optical-only model from {ckpt_8d.name} ({loaded} tensors transferred)", flush=True)


@torch.no_grad()
def decode_latents(vae: AutoencoderKL, z: torch.Tensor, batch_size: int = 8) -> np.ndarray:
    imgs = []
    for i in range(0, len(z), batch_size):
        zb = z[i : i + batch_size]
        x = vae.decode(zb / VAE_SCALE).sample
        x = ((x.clamp(-1.0, 1.0) + 1.0) * 0.5).cpu().numpy()
        imgs.append(np.transpose(x, (0, 2, 3, 1)))
    return np.concatenate(imgs, axis=0)


def save_optical_verification(
    ema_model: LatentFlowMatching256,
    vae: AutoencoderKL,
    cond_mean: np.ndarray,
    cond_std: np.ndarray,
    sdss_df: pd.DataFrame,
    device: torch.device,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 5x5 Face-on (b/a=0.82) Conditioning Grid
    mstars = [9.2, 9.7, 10.2, 10.6, 11.0]
    sfrs = [-1.8, -1.0, -0.3, +0.3, +0.8]
    conds = [[ms, sf, sf - ms, 0.82] for ms in reversed(mstars) for sf in sfrs]
    c_norm = (np.array(conds, dtype=np.float32) - cond_mean) / cond_std
    z = ema_model.sample_latents(torch.tensor(c_norm, device=device), n_steps=60, cfg_scale=2.4, seed=42)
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
        "GalaxyFlow256 Optical-Only (23.1M, b/a=0.82): $\\log_{10}(M_*/M_\\odot)$ vs $\\log_{10}(\\mathrm{SFR})$",
        color="white", fontsize=11.0, y=0.98,
    )
    fig.supxlabel(r"Total $\log_{10}(\mathrm{SFR}\,/\,M_\odot\,\mathrm{yr}^{-1})$", color="white", fontsize=11, y=0.02)
    fig.supylabel(r"$\log_{10}(M_*\,/\,M_\odot)$", color="white", fontsize=11, x=0.02)
    plt.tight_layout(rect=[0.04, 0.04, 0.99, 0.95])
    fig.savefig(FIG_DIR / "fig_diffusion_grid_mstar_sfr.png", dpi=220, facecolor="black")
    fig.savefig(FIG_DIR / "fig_diffusion_grid_mstar_sfr.pdf", facecolor="black")
    plt.close(fig)

    # 2. Direct Real vs Generated 256x256 Side-by-Side Comparison (8 morphologies x 3 samples)
    targets = [
        (10.8, -1.5, 0.78, "Massive Quenched"),
        (10.6, +0.2, 0.45, "Massive Tilted Spiral"),
        (10.6, +0.6, 0.84, "Massive Grand Spiral"),
        (10.2, -0.3, 0.78, "Mid-Mass Barred Spiral"),
        (10.2, +0.5, 0.84, "Mid-Mass Blue Spiral"),
        (9.7, -0.3, 0.42, "Low-Mass Tilted Disk"),
        (9.6, +0.1, 0.82, "Blue Face-on Spiral"),
        (9.1, -0.4, 0.80, "Blue Dwarf"),
    ]
    lm = sdss_df["log_mstar"].to_numpy()
    lsfr = sdss_df["log_sfr"].to_numpy()
    lssfr = sdss_df["log_ssfr"].to_numpy()
    ba = sdss_df["ba"].to_numpy()
    re = sdss_df["re_arcsec"].to_numpy()

    # Filter out SDSS petroR50_r measurement outliers (tiny zoomed-out dots) for fair Real vs Gen comparison
    valid_real = []
    for i in range(len(sdss_df)):
        if re[i] > 16.0:
            continue
        im_tmp = np.asarray(Image.open(SDSS_IMG_DIR / f"{sdss_df.at[i,'objid']}.png").convert("RGB"), dtype=np.float32) / 255.0
        lum_tmp = 0.299 * im_tmp[:, :, 0] + 0.587 * im_tmp[:, :, 1] + 0.114 * im_tmp[:, :, 2]
        fill = float(np.mean(lum_tmp > 0.10))
        if 0.16 <= fill <= 0.78:
            valid_real.append(i)
    valid_real = np.array(valid_real, dtype=int)

    picked = []
    for tm, ts, tb, _ in targets:
        d = (
            ((lm[valid_real] - tm) / 0.25) ** 2
            + ((lsfr[valid_real] - ts) / 0.35) ** 2
            + ((ba[valid_real] - tb) / 0.12) ** 2
        )
        picked.append(int(valid_real[int(np.argmin(d))]))
    c_sel = np.stack([lm[picked], lsfr[picked], lssfr[picked], ba[picked]], axis=1).astype(np.float32)
    c_rep = (np.repeat(c_sel, 3, axis=0) - cond_mean) / cond_std
    z_gen = ema_model.sample_latents(torch.tensor(c_rep, device=device), n_steps=60, cfg_scale=2.3, seed=123)
    g_imgs = decode_latents(vae, z_gen).reshape(8, 3, 256, 256, 3)

    def sharp(im):
        gr = 0.299 * im[36:220, 36:220, 0] + 0.587 * im[36:220, 36:220, 1] + 0.114 * im[36:220, 36:220, 2]
        return float(np.mean(laplace(gr) ** 2))

    r_sh, g_sh = [], []
    fig, axes = plt.subplots(8, 4, figsize=(8.8, 17.0), facecolor="black")
    for r, idx in enumerate(picked):
        r_im = np.asarray(Image.open(SDSS_IMG_DIR / f"{sdss_df.at[idx,'objid']}.png").convert("RGB"), dtype=np.float32) / 255.0
        r_sh.append(sharp(r_im))
        axes[r, 0].imshow(r_im)
        axes[r, 0].set_ylabel(
            f"{targets[r][3]}\n$M_*={lm[idx]:.2f}$\nSFR$={lsfr[idx]:+.2f}$\n$b/a={ba[idx]:.2f}$",
            color="white", fontsize=8.0,
        )
        if r == 0:
            axes[r, 0].set_title("REAL SDSS+DR10 (256×256)", color="#60a5fa", fontsize=9.0, pad=6)
        for c in range(3):
            g_im = np.clip(g_imgs[r, c], 0, 1)
            g_sh.append(sharp(g_im))
            axes[r, c + 1].imshow(g_im)
            if r == 0:
                axes[r, c + 1].set_title(f"Generated #{c+1}", color="#4ade80", fontsize=9.5, pad=6)
        for col in range(4):
            axes[r, col].set_xticks([]); axes[r, col].set_yticks([])
            for sp in axes[r, col].spines.values():
                sp.set_edgecolor("#222222")

    fig.suptitle(
        "GalaxyFlow256 Optical-Only (23.1M): Real vs Generated at Identical $(M_*, \\mathrm{SFR}, b/a)$",
        color="white", fontsize=10.8, y=0.994,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.978])
    fig.savefig(FIG_DIR / "fig_real_vs_generated_256.png", dpi=180, facecolor="black")
    plt.close(fig)
    print(f"Saved Optical-only 23.1M verification figures -> {FIG_DIR}", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.6e-4)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if args.eval_only:
        sdss_df = pd.read_parquet(SDSS_PQ)
        ck = torch.load(OUT_CKPT, map_location=device, weights_only=False)
        ema_model = LatentFlowMatching256(LatentUNet32(latent_ch=4, cond_in_dim=4, base_dim=int(ck["base_dim"]))).to(device)
        ema_model.load_state_dict(ck["ema_state"])
        ema_model.eval()
        vae_dec = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()
        save_optical_verification(ema_model, vae_dec, ck["cond_mean"], ck["cond_std"], sdss_df, device)
        return
    latents_f16, cond_raw, sdss_df = load_optical_4d()
    cond_mean = cond_raw.mean(axis=0)
    cond_std = np.maximum(cond_raw.std(axis=0), 1e-4)
    cond_norm = (cond_raw - cond_mean) / cond_std

    ds = TensorDataset(
        torch.from_numpy(latents_f16.astype(np.float32)),
        torch.from_numpy(cond_norm.astype(np.float32)),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    base_dim = 128
    unet = LatentUNet32(latent_ch=4, cond_in_dim=4, base_dim=base_dim)
    model = LatentFlowMatching256(unet).to(device)
    warm_start_optical_from_8d(model, WARM_CKPT, device)
    ema_model = copy.deepcopy(model).eval()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = len(loader) * args.epochs
    warmup_steps = min(300, total_steps // 15)

    def lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(max(warmup_steps, 1))
        prog = float(st - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_bf16 = device.type == "mps"
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"\nTraining Dedicated Optical-Only GalaxyFlow256 ({n_params:.1f}M params, base_dim={base_dim}, bf16={use_bf16}) on {device} | "
        f"N_views={len(ds):,} | epochs={args.epochs} ({len(loader)} steps/ep, total {total_steps:,} steps)",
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

        if ep in (1, 5, 10) or ep % 5 == 0 or ep == args.epochs:
            print(
                f"  ep {ep:03d}/{args.epochs} (step {step}) | loss={np.mean(losses):.4f} | "
                f"lr={sched.get_last_lr()[0]:.2e} | {(time.time()-t0)/60:.1f} min",
                flush=True,
            )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"ema_state": {k: v.cpu() for k, v in ema_model.state_dict().items()}, "cond_mean": cond_mean, "cond_std": cond_std, "base_dim": base_dim, "cond_in_dim": 4},
        OUT_CKPT,
    )
    print(f"Saved Optical-only 23.1M checkpoint -> {OUT_CKPT}", flush=True)

    vae_dec = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()
    save_optical_verification(ema_model, vae_dec, cond_mean, cond_std, sdss_df, device)


if __name__ == "__main__":
    main()
