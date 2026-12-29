#!/usr/bin/env python3
"""Sample 256x256 realistic galaxy images conditioned on (log M*, log SFR, axis_ratio b/a)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.latent_flow_256 import LatentFlowMatching256, LatentUNet32, VAE_SCALE


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 256x256 galaxy images from (log M*, log SFR, b/a).")
    parser.add_argument("--ckpt", type=Path, default=ROOT / "results/models/galaxy_flow_256_optical.pt")
    parser.add_argument("--log-mstar", type=float, default=10.6, help="log10(M* / Msun)")
    parser.add_argument("--log-sfr", type=float, default=0.5, help="log10(SFR / (Msun/yr))")
    parser.add_argument("--ba", type=float, default=0.82, help="Axis ratio b/a in [0.15, 1.0]")
    parser.add_argument("--n-samples", type=int, default=4)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg-scale", type=float, default=2.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "samples")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)

    model = LatentFlowMatching256(LatentUNet32(latent_ch=4, cond_in_dim=4, base_dim=int(ck["base_dim"]))).to(device)
    model.load_state_dict(ck["ema_state"])
    model.eval()
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()

    log_ssfr = args.log_sfr - args.log_mstar
    cond_raw = np.tile(np.array([[args.log_mstar, args.log_sfr, log_ssfr, args.ba]], dtype=np.float32), (args.n_samples, 1))
    cond_norm = (cond_raw - ck["cond_mean"]) / ck["cond_std"]

    z = model.sample_latents(
        torch.tensor(cond_norm, dtype=torch.float32, device=device),
        n_steps=args.steps,
        cfg_scale=args.cfg_scale,
        seed=args.seed,
    )
    x = vae.decode(z / VAE_SCALE).sample
    imgs = ((x.clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for i, arr in enumerate(imgs):
        dest = args.out_dir / f"galaxy_M{args.log_mstar:.2f}_SFR{args.log_sfr:+.2f}_ba{args.ba:.2f}_{i:02d}.png"
        Image.fromarray(arr).save(dest)
        print(f"Saved {dest}")


if __name__ == "__main__":
    main()
