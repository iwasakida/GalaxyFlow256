# GalaxyFlow256

**256×256 Conditional Latent Flow Matching for Realistic Nearby Galaxy Synthesis from Physical Observables $(M_\star, \mathrm{SFR}, \mathrm{sSFR}, b/a)$**

**English** | [日本語 (Japanese)](README.ja.md)

> Used as the conditional galaxy-image generator for the cosmic merger-tree visualization in [**MergerTreeInfoLimit**](https://github.com/iwasakida/MergerTreeInfoLimit).

![Multi-Band Conditioning: Same Physical Galaxy Across Optical & JWST NIRCam Bands](figures/fig_multiband_comparison_256.png)

---

## Overview

`GalaxyFlow256` trains a **256×256 Multi-Band Conditional Latent Flow Matching** model (Rectified Flow + SD3 logit-normal timestep sampling + Heun 2nd-order CFG ODE sampler) inside the pretrained `stabilityai/sd-vae-ft-mse` latent space (`32×32×4`) conditioned on **physical observables, redshift, and telescope/filter band palette**:

- $\log_{10}(M_\star / M_\odot)$ — Stellar mass
- $\log_{10}(\mathrm{SFR} / M_\odot\,\mathrm{yr}^{-1})$ — Total star formation rate
- $\log_{10}(\mathrm{sSFR} / \mathrm{yr}^{-1})$ — Specific star formation rate
- $b/a$ — Projected minor-to-major axis ratio
- $z$ — Redshift ($z \in [0.001, 3.5]$)
- **Band / Survey Mode** (3-way one-hot):
  1. `optical_grz`: Ultra-nearby Optical SDSS DR17 + Legacy Survey DR10 (`g, r, z`)
  2. `jwst_sw_115_150_277`: **JWST NIRCam Short-Wave** (`F115W, F150W, F277W`) from CEERS (DJA v7.2)
  3. `jwst_lw_150_277_444`: **JWST NIRCam Long-Wave** (`F150W, F277W, F444W`) from CEERS (DJA v7.2)

![Real JWST CEERS vs Generated JWST 256x256 galaxies](figures/fig_real_vs_generated_jwst_256.png)

### JWST NIRCam Multi-Band Findings & Discussion

- **Cross-Band Translation (`fig_multiband_comparison_256.png`)**: Conditioning on `[log M*, log SFR, log sSFR, b/a, z, band_mode]` with a fixed latent seed cleanly translates the same physical galaxy between crisp local Optical spirals (`g, r, z`), JWST Short-Wave (`F115W/F150W/F277W`, tracing rest-frame UV/optical star-forming clumps), and JWST Long-Wave (`F150W/F277W/F444W`, tracing the smooth stellar-mass backbone and dusty cores).
- **Redshift Fidelity vs. Surface-Brightness Noise (`fig_real_vs_generated_jwst_256.png`)**: Across $z \approx 0.5\text{--}1.3$, generated JWST galaxies match real CEERS NIRCam galaxies in morphology, bar/spiral structure, and color. At higher redshifts ($z \gtrsim 1.8$), the model faithfully reproduces both compact/clumpy high-$z$ morphologies and the real CEERS low-surface-brightness background pixel noise.
- **Practical Takeaway for Visualization**: For clean, poster-grade merger-tree illustrations (as used in `MergerTreeInfoLimit`), the ultra-nearby Optical SDSS+DR10 mode ($R_e \ge 7.5''$) provides higher signal-to-noise spiral contrast without high-$z$ sky-noise speckle, whereas the JWST NIRCam modes are ideal for studying survey/band domain shifts and realistic high-$z$ appearance.

![256x256 Conditional Galaxy Generation Grid across Stellar Mass and SFR](figures/fig_diffusion_grid_mstar_sfr.png)

## Dataset & Preprocessing Pipeline

1. **Ultra-nearby SDSS DR17 catalog** ([`scripts/01_fetch_sdss_nearby_dr10.py`](scripts/01_fetch_sdss_nearby_dr10.py)): Queries SDSS DR17 (`SpecObj` × `galSpecExtra` × `PhotoObj`) for nearby, large-angular-size galaxies ($0.001 \le z \le 0.045$, $7.5'' \le R_{50,r} \le 120''$) with exact MPA-JHU total $(M_\star, \mathrm{SFR})$ and $b/a$.
2. **Legacy Survey DR10 / DR9 256×256 cutouts & cleaning**:
   - Tightly framed to $\mathrm{FOV} \approx 4.6\,R_{50}$ so spiral arms and dust lanes occupy ~75–80% of the 256×256 image (~24×24 latent pixels).
   - Sky-floor subtraction + connected-component central-galaxy isolation to remove stray foreground stars and distant background galaxies.
   - Automatic filtering of saturated foreground-star artifacts and missing-band (purple) DR10 tiles, yielding **2,502 color-verified, crisp nearby galaxies** (oversampled to **11,184 views** with 8-fold dihedral symmetry for $R_e \ge 10.5''$ and 4-fold for $7.5'' \le R_e < 10.5''$).

![Real vs Generated 256x256 galaxies at identical physical observables](figures/fig_real_vs_generated_256.png)

## Model Architecture

- **Encoder / Decoder**: Pretrained `stabilityai/sd-vae-ft-mse` (`(B, 3, 256, 256) <-> (B, 4, 32, 32)`).
- **Velocity Network (`LatentUNet32`, 13.0M params)** ([`src/latent_flow_256.py`](src/latent_flow_256.py)):
  - `96 → 192 → 384` residual U-Net with GroupNorm + SiLU, FiLM conditioning on `[t, log M*, log SFR, log sSFR, b/a]`, and multi-head Self-Attention at `16×16` and `8×8`.
  - Trained with Conditional Rectified Flow (`bf16` on Apple Silicon MPS / CUDA) and Classifier-Free Guidance (`p_uncond = 0.12`).

## Quickstart

```sh
uv sync --python 3.12

# 1. Fetch & preprocess ultra-nearby SDSS DR17 + Legacy Survey DR10/DR9 256x256 galaxies
uv run python scripts/01_fetch_sdss_nearby_dr10.py

# 2. Pre-encode SD-VAE latents and train 256x256 Conditional Latent Flow Matching
uv run python scripts/02_train_latent_flow_256.py --epochs 60 --batch-size 64 --lr 2e-4

# 3. Sample 256x256 galaxies for custom (log M*, log SFR, b/a)
uv run python scripts/03_sample_galaxies.py --log-mstar 10.6 --log-sfr 0.5 --ba 0.82 --n-samples 4
```

## Repository Structure

| Path | Description |
| --- | --- |
| [`src/latent_flow_256.py`](src/latent_flow_256.py) | `LatentUNet32` + `LatentFlowMatching256` (Rectified Flow + Heun CFG ODE sampler) |
| [`scripts/01_fetch_sdss_nearby_dr10.py`](scripts/01_fetch_sdss_nearby_dr10.py) | SDSS DR17 query + Legacy Survey DR10/DR9 cutout fetch, tight framing, & star-removal preprocessing |
| [`scripts/02_train_latent_flow_256.py`](scripts/02_train_latent_flow_256.py) | Color/size QC, FP16 SD-VAE pre-encoding, BF16 Latent Flow training, & real-vs-generated evaluation |
| [`scripts/03_sample_galaxies.py`](scripts/03_sample_galaxies.py) | Standalone CLI for sampling 256×256 galaxies from arbitrary `(log M*, log SFR, b/a)` |
| [`scripts/04_fetch_jwst_ceers.py`](scripts/04_fetch_jwst_ceers.py) | DAWN JWST Archive (DJA v7.2) CEERS 4-band NIRCam mosaic fetch & dual-palette (SW/LW) 256×256 cutout pipeline |
| [`scripts/05_train_multiband_flow_256.py`](scripts/05_train_multiband_flow_256.py) | Unified 8D Optical + JWST SW + JWST LW Latent Flow Matching trainer & multi-band verification |
| [`figures/`](figures/) | Verification plots: `fig_multiband_comparison_256.png`, `fig_real_vs_generated_jwst_256.png`, `fig_real_vs_generated_256.png`, `fig_diffusion_grid_mstar_sfr.png/.pdf` |
