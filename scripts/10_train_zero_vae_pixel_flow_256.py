#!/usr/bin/env python3
"""Train Zero-VAE 256x256 Pixel-Space Conditional Flow Matching (PixelFlowUNet256)
on ~7,000-10,000 ultra-clean nearby SDSS DR17 + Legacy DR10/DR9 galaxies conditioned on
5D physical observables: [log M*, log SFR, log sSFR, b/a, concentration C = R90/R50].
Uses on-the-fly 8-fold dihedral augmentation, SD3/Simple-Diffusion shifted schedule (shift=3.0),
and direct pixel-space spatial-gradient sharpness loss (ZERO VAE compression!)."""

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
from PIL import Image
from scipy.ndimage import laplace
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pixel_flow_256 import PixelFlowUNet256, ZeroVAEPixelFlow256

DATA_DIR = ROOT / "data" / "derived" / "sdss_12k_clean"
IMG_DIR = DATA_DIR / "images"
MODELS_DIR = ROOT / "results" / "models"
FIG_DIR = ROOT / "figures"
OUT_CKPT = MODELS_DIR / "galaxy_pixel_flow_256.pt"


class CleanGalaxyPixelDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cond_norm: np.ndarray, img_dir: Path):
        self.objids = df["objid"].tolist()
        self.cond_norm = cond_norm.astype(np.float32)
        self.img_dir = img_dir

    def __len__(self) -> int:
        return len(self.objids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        arr = np.asarray(Image.open(self.img_dir / f"{self.objids[idx]}.png").convert("RGB"), dtype=np.uint8)
        # On-the-fly exact 8-fold dihedral symmetry augmentation (0, 90, 180, 270 deg x flip)
        k = int(torch.randint(0, 4, (1,)).item())
        if k > 0:
            arr = np.rot90(arr, k)
        if int(torch.randint(0, 2, (1,)).item()) == 1:
            arr = np.fliplr(arr)
        x = torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 127.5 - 1.0
        return x, torch.from_numpy(self.cond_norm[idx])


def save_pixel_verification(
    ema_model: ZeroVAEPixelFlow256,
    cond_mean: np.ndarray,
    cond_std: np.ndarray,
    ok_df: pd.DataFrame,
    device: torch.device,
    tag: str = "",
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 5x5 Face-on (b/a=0.82) Conditioning Grid with physically realistic concentration C(M*, SFR)
    mstars = [9.2, 9.7, 10.2, 10.6, 11.0]
    sfrs = [-1.8, -1.0, -0.3, +0.3, +0.8]
    conds = []
    for ms in reversed(mstars):
        for sf in sfrs:
            ssfr = sf - ms
            # Smoothly link typical concentration C to sSFR (quenched -> C~2.95, star-forming -> C~2.15)
            conc = float(np.clip(2.15 + 0.55 * ((-10.2 - ssfr) / 1.8), 1.95, 3.15))
            conds.append([ms, sf, ssfr, 0.82, conc])
    c_norm = (np.array(conds, dtype=np.float32) - cond_mean) / cond_std
    imgs = ema_model.sample(torch.tensor(c_norm, device=device), n_steps=60, cfg_scale=2.4, seed=42)
    imgs = imgs.permute(0, 2, 3, 1).cpu().numpy()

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
        "Zero-VAE 256×256 Pixel-Space Flow Matching ($b/a=0.82$): $\\log_{10}(M_*/M_\\odot)$ vs $\\log_{10}(\\mathrm{SFR})$",
        color="white", fontsize=10.8, y=0.98,
    )
    fig.supxlabel(r"Total $\log_{10}(\mathrm{SFR}\,/\,M_\odot\,\mathrm{yr}^{-1})$", color="white", fontsize=11, y=0.02)
    fig.supylabel(r"$\log_{10}(M_*\,/\,M_\odot)$", color="white", fontsize=11, x=0.02)
    plt.tight_layout(rect=[0.04, 0.04, 0.99, 0.95])
    stem = f"fig_pixel_flow_grid_256{tag}"
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, facecolor="black")
    if tag == "":
        fig.savefig(FIG_DIR / "fig_diffusion_grid_mstar_sfr.png", dpi=220, facecolor="black")
        fig.savefig(FIG_DIR / "fig_diffusion_grid_mstar_sfr.pdf", facecolor="black")
    plt.close(fig)
    print(f"Saved Zero-VAE pixel-space grid -> {FIG_DIR / (stem + '.png')}", flush=True)

    if tag != "":
        return

    # 2. Direct Real vs Generated 256x256 Comparison at Identical (M*, SFR, b/a, C)
    targets = [
        (10.8, -1.5, 0.78, 2.95, "Massive Quenched"),
        (10.6, +0.2, 0.45, 2.35, "Massive Tilted Spiral"),
        (10.6, +0.6, 0.84, 2.25, "Massive Grand Spiral"),
        (10.2, -0.3, 0.78, 2.40, "Mid-Mass Barred Spiral"),
        (10.2, +0.5, 0.84, 2.15, "Mid-Mass Blue Spiral"),
        (9.7, -0.3, 0.42, 2.20, "Low-Mass Tilted Disk"),
        (9.6, +0.1, 0.82, 2.10, "Blue Face-on Spiral"),
        (9.1, -0.4, 0.80, 2.05, "Blue Dwarf"),
    ]
    lm = ok_df["log_mstar"].to_numpy()
    lsfr = ok_df["log_sfr"].to_numpy()
    lssfr = ok_df["log_ssfr"].to_numpy()
    ba = ok_df["ba"].to_numpy()
    cc = ok_df["conc"].to_numpy()

    picked = [
        int(np.argmin(((lm - tm) / 0.25) ** 2 + ((lsfr - ts) / 0.35) ** 2 + ((ba - tb) / 0.12) ** 2 + ((cc - tc) / 0.30) ** 2))
        for tm, ts, tb, tc, _ in targets
    ]
    c_sel = np.stack([lm[picked], lsfr[picked], lssfr[picked], ba[picked], cc[picked]], axis=1).astype(np.float32)
    c_rep = (np.repeat(c_sel, 3, axis=0) - cond_mean) / cond_std
    g_imgs = ema_model.sample(torch.tensor(c_rep, device=device), n_steps=60, cfg_scale=2.4, seed=123)
    g_imgs = g_imgs.permute(0, 2, 3, 1).cpu().numpy().reshape(8, 3, 256, 256, 3)

    def sharp(im):
        gr = 0.299 * im[36:220, 36:220, 0] + 0.587 * im[36:220, 36:220, 1] + 0.114 * im[36:220, 36:220, 2]
        return float(np.mean(laplace(gr) ** 2))

    r_sh, g_sh = [], []
    fig, axes = plt.subplots(8, 4, figsize=(8.8, 17.0), facecolor="black")
    for r, idx in enumerate(picked):
        r_im = np.asarray(Image.open(IMG_DIR / f"{ok_df.at[idx,'objid']}.png").convert("RGB"), dtype=np.float32) / 255.0
        r_sh.append(sharp(r_im))
        axes[r, 0].imshow(r_im)
        axes[r, 0].set_ylabel(
            f"{targets[r][4]}\n$M_*={lm[idx]:.2f}$, SFR$={lsfr[idx]:+.2f}$\n$b/a={ba[idx]:.2f}$, $C={cc[idx]:.2f}$",
            color="white", fontsize=7.6,
        )
        if r == 0:
            axes[r, 0].set_title("REAL SDSS+DR10 (256×256)", color="#60a5fa", fontsize=9.0, pad=6)
        for c in range(3):
            g_im = np.clip(g_imgs[r, c], 0, 1)
            g_sh.append(sharp(g_im))
            axes[r, c + 1].imshow(g_im)
            if r == 0:
                axes[r, c + 1].set_title(f"Zero-VAE Gen #{c+1}", color="#4ade80", fontsize=9.2, pad=6)
        for col in range(4):
            axes[r, col].set_xticks([]); axes[r, col].set_yticks([])
            for sp in axes[r, col].spines.values():
                sp.set_edgecolor("#222222")

    fig.suptitle(
        f"Zero-VAE 256×256 Pixel-Space Flow Matching: Real vs Generated at Identical $(M_*, \\mathrm{{SFR}}, b/a, C)$\n"
        f"Laplacian Sharpness: Real={np.mean(r_sh):.5f} vs Gen={np.mean(g_sh):.5f} (Ratio={np.mean(g_sh)/np.mean(r_sh):.2f})",
        color="white", fontsize=10.2, y=0.994,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(FIG_DIR / "fig_real_vs_generated_256.png", dpi=180, facecolor="black")
    plt.close(fig)
    print(f"Zero-VAE Sharpness: Real={np.mean(r_sh):.6f} | Gen={np.mean(g_sh):.6f} | Ratio={np.mean(g_sh)/np.mean(r_sh):.3f}", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--base-dim", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2.2e-4)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ok_df = pd.read_parquet(DATA_DIR / "sdss_12k_ok.parquet")
    cond_raw = ok_df[["log_mstar", "log_sfr", "log_ssfr", "ba", "conc"]].to_numpy(dtype=np.float32)
    cond_mean = cond_raw.mean(axis=0)
    cond_std = np.maximum(cond_raw.std(axis=0), 1e-4)
    cond_norm = (cond_raw - cond_mean) / cond_std

    ds = CleanGalaxyPixelDataset(ok_df, cond_norm, IMG_DIR)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, persistent_workers=True)

    unet = PixelFlowUNet256(cond_in_dim=5, base_dim=args.base_dim)
    model = ZeroVAEPixelFlow256(unet, time_shift=3.0).to(device)
    ema_model = copy.deepcopy(model).eval()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = len(loader) * args.epochs
    warmup_steps = min(500, total_steps // 15)

    def lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(max(warmup_steps, 1))
        prog = float(st - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_bf16 = device.type == "mps"
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"\nTraining ZERO-VAE 256x256 Pixel-Space Flow Matching ({n_params:.1f}M params, shift=3.0, bf16={use_bf16}) on {device} | "
        f"N_galaxies={len(ds):,} (on-the-fly 8x dihedral) | epochs={args.epochs} ({len(loader)} steps/ep, total {total_steps:,} steps)",
        flush=True,
    )
    t0 = time.time()
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, c in loader:
            x, c = x.to(device), c.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("mps", dtype=torch.bfloat16, enabled=use_bf16):
                loss = model.training_loss(x, c, p_uncond=0.12)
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
        if ep in (40, 80) and ep < args.epochs:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"ema_state": {k: v.cpu() for k, v in ema_model.state_dict().items()}, "cond_mean": cond_mean, "cond_std": cond_std, "base_dim": args.base_dim, "cond_in_dim": 5, "time_shift": 3.0},
                OUT_CKPT,
            )
            save_pixel_verification(ema_model, cond_mean, cond_std, ok_df, device, tag=f"_ep{ep}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"ema_state": {k: v.cpu() for k, v in ema_model.state_dict().items()}, "cond_mean": cond_mean, "cond_std": cond_std, "base_dim": args.base_dim, "cond_in_dim": 5, "time_shift": 3.0},
        OUT_CKPT,
    )
    print(f"Saved Zero-VAE Pixel-Space checkpoint -> {OUT_CKPT}", flush=True)
    save_pixel_verification(ema_model, cond_mean, cond_std, ok_df, device, tag="")


if __name__ == "__main__":
    main()
