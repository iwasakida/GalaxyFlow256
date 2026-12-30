# GalaxyFlow256

**256×256 Conditional Latent Flow Matching for Realistic Nearby Galaxy Synthesis from Physical Observables $(M_\star, \mathrm{SFR}, \mathrm{sSFR}, b/a)$**

**English** | [日本語 (Japanese)](README.ja.md)

> Used as the conditional galaxy-image generator for the cosmic merger-tree visualization in [**MergerTreeInfoLimit**](https://github.com/iwasakida/MergerTreeInfoLimit).

![Zero-VAE 256x256 Pixel-Space Conditional Galaxy Generation Grid across Stellar Mass and SFR](figures/fig_pixel_flow_grid_256.png)

---

## Published Model Patterns & Honest Current Status

`GalaxyFlow256` provides **three model variants** (led by our **Zero-VAE 256×256 Pixel-Space** flagship) for conditional 256×256 galaxy synthesis:

| Pattern | Checkpoint / Script | Architecture & Conditioning | Training Data | Status |
| :--- | :--- | :--- | :--- | :--- |
| **1. Zero-VAE Pixel-Space Optical (Flagship)** | `galaxy_pixel_flow_256.pt` ([`src/pixel_flow_256.py`](src/pixel_flow_256.py), [`scripts/10_train_zero_vae_pixel_flow_256.py`](scripts/10_train_zero_vae_pixel_flow_256.py)) | **Zero-VAE** lossless 4×4 `PixelUnshuffle` U-Net (`22.3M`, Simple Diffusion `shift=3.0` + Sobel edge loss), **5D** `[log M*, log SFR, log sSFR, b/a, C=R90/R50]` | **3,800** strictly-cleaned nearby SDSS DR17 + Legacy DR10/DR9 galaxies (filtered from 14,000 candidates; zero purple tiles/outliers; 8× on-the-fly dihedral) | **Best Texture & Realism** — eliminates VAE smoothing; preserves crisp dust lanes, pinpoint HII knots, and natural telescope grain |
| **2. Latent Optical-Only** | `galaxy_flow_256_optical.pt` ([`scripts/08_train_optical_23m_hq.py`](scripts/08_train_optical_23m_hq.py)) | `sd-vae-ft-mse` + `23.1M` `LatentUNet32`, 4D `[log M*, log SFR, log sSFR, b/a]` | 4,509 nearby Optical galaxies (SDSS + MaNGA, 19,212 views) | **Production-ready** — fast sampling & smooth grand-design spirals |
| **3. Multi-Band Optical + JWST (Experimental)** | `galaxy_flow_256_multiband.pt` ([`scripts/07_train_v2_23m_multiband.py`](scripts/07_train_v2_23m_multiband.py)) | `sd-vae-ft-mse` + `23.1M` `LatentUNet32`, 8D `[..., z, Optical, JWST-SW, JWST-LW]` | 4,509 Optical + 1,735 4-field JWST galaxies (42,964 views) | **Early PoC / WIP** — band-switching works qualitatively, but non-Optical (JWST) fidelity still trails Optical |

### Pattern 1: Zero-VAE 256×256 Pixel-Space Flow Matching (Flagship)

![Real vs Generated 256x256 Zero-VAE Pixel-Space Optical galaxies at identical physical observables](figures/fig_real_vs_generated_256.png)

### Pattern 2: Multi-Band Optical + JWST NIRCam Extension (Experimental / WIP)

> [!NOTE]
> **Honest Assessment (Non-Optical / JWST Limitations):** While the Optical-only model produces sharp, realistic nearby galaxies, **the non-Optical (JWST NIRCam SW/LW) modes are still far from complete**. Compared to Optical spirals, generated JWST galaxies currently appear noticeably softer/rounder, occasionally exhibit small bright-core color saturation artifacts (e.g., bright LW nuclei), and suffer from a disjoint redshift domain (Optical $z \approx 0.02$ vs. JWST $z \ge 0.12$) as well as upsampling blur from compact 40–80 px high-$z$ JWST cutouts. Improving non-Optical fidelity (e.g., restricting JWST training to large angular-size $z < 1.2$ galaxies + perceptual/LPIPS refinement) remains future work.

![Multi-Band Conditioning: Same Physical Galaxy Across Optical & JWST NIRCam Bands](figures/fig_multiband_comparison_256.png)

![Real JWST CEERS vs Generated JWST 256x256 galaxies](figures/fig_real_vs_generated_jwst_256.png)

### JWST NIRCam Multi-Band Findings & Discussion

- **Cross-Band Translation (`fig_multiband_comparison_256.png`)**: Conditioning on `[log M*, log SFR, log sSFR, b/a, z, band_mode]` with a fixed latent seed cleanly translates the same physical galaxy between crisp local Optical spirals (`g, r, z`), JWST Short-Wave (`F115W/F150W/F277W`, tracing rest-frame UV/optical star-forming clumps), and JWST Long-Wave (`F150W/F277W/F444W`, tracing the smooth stellar-mass backbone and dusty cores).
- **Redshift Fidelity vs. Surface-Brightness Noise (`fig_real_vs_generated_jwst_256.png`)**: Across $z \approx 0.5\text{--}1.3$, generated JWST galaxies match real CEERS NIRCam galaxies in morphology, bar/spiral structure, and color. At higher redshifts ($z \gtrsim 1.8$), the model faithfully reproduces both compact/clumpy high-$z$ morphologies and the real CEERS low-surface-brightness background pixel noise.
- **Practical Takeaway for Visualization**: For clean, poster-grade merger-tree illustrations (as used in `MergerTreeInfoLimit`), the ultra-nearby Optical SDSS+DR10 mode ($R_e \ge 7.5''$) provides higher signal-to-noise spiral contrast without high-$z$ sky-noise speckle, whereas the JWST NIRCam modes are ideal for studying survey/band domain shifts and realistic high-$z$ appearance.

![256x256 Conditional Galaxy Generation Grid across Stellar Mass and SFR](figures/fig_diffusion_grid_mstar_sfr.png)

## Dataset & Preprocessing Pipeline (v2 — 42,964 Clean Views)

1. **Optical (`4,509` crisp nearby galaxies → `19,212` views)**:
   - **2,502** ultra-nearby SDSS DR17 + Legacy Survey DR10/DR9 galaxies ($R_{50,r} \ge 7.5''$, MPA-JHU total $M_\star$, SFR, $b/a$) + **2,007** tightly-framed nearby MaNGA DR17 + DR9 galaxies ($R_e \ge 6.8''$, quantile-aligned to MPA-JHU total SFR).
   - Tightly framed to $\mathrm{FOV} \approx 4.6\,R_{50}$ (~24×24 SD-VAE latent pixels), sky-subtracted, connected-component star-cleaned, and color-verified.
2. **JWST NIRCam 4-Field Deep Survey (`1,735` ultra-clean SNR ≥ 30 galaxies × 2 palettes → `23,752` views)** ([`scripts/06_fetch_jwst_multifield.py`](scripts/06_fetch_jwst_multifield.py)):
   - Extracted across **4 independent DJA v7 deep fields**: **CEERS** (497), **GOODS-South / JADES** (507), **PRIMER-COSMOS-East** (371), and **PRIMER-UDS-North** (360), spanning $z = 0.12\text{--}3.2$.
   - Strict `SNR >= 30` across all 4 NIRCam bands (`F115W, F150W, F277W, F444W`), physical-flux NASA/STScI Lupton asinh RGB stretch, saturated foreground-star rejection, and outer-sky noise suppression (eliminating high-$z$ RGB sky-confetti noise).
3. **Model Architecture (`v2`, 23.1M params)** ([`scripts/07_train_v2_23m_multiband.py`](scripts/07_train_v2_23m_multiband.py)):
   - Upgraded `LatentUNet32(base_dim=128)` (`128 → 256 → 512`, Self-Attention at `16×16` and `8×8`, 8D FiLM conditioning), trained for 20,130 steps with linear warmup + cosine LR + EMA `0.998` (velocity MSE loss reduced from `0.5802` in v1 to **`0.4854`**).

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
| [`scripts/05_train_multiband_flow_256.py`](scripts/05_train_multiband_flow_256.py) | v1 13M-param Optical + CEERS multi-band Latent Flow trainer |
| [`scripts/06_fetch_jwst_multifield.py`](scripts/06_fetch_jwst_multifield.py) | 4-field JWST NIRCam (CEERS + GOODS-S + PRIMER-COSMOS + PRIMER-UDS) high-SNR (≥30) extractor |
| [`scripts/07_train_v2_23m_multiband.py`](scripts/07_train_v2_23m_multiband.py) | 23.1M-param multi-band (Optical + 4-field JWST) trainer (42,964 views) |
| [`src/pixel_flow_256.py`](src/pixel_flow_256.py) | **Zero-VAE** `PixelFlowUNet256` + `ZeroVAEPixelFlow256` (lossless 4×4 `PixelUnshuffle`, `shift=3.0`, Sobel edge loss) |
| [`scripts/09_fetch_sdss_12k_clean.py`](scripts/09_fetch_sdss_12k_clean.py) | 14,000-candidate SDSS DR17 + DR10 strict zero-purple / zero-outlier fetcher with concentration $C=R_{90}/R_{50}$ |
| [`scripts/10_train_zero_vae_pixel_flow_256.py`](scripts/10_train_zero_vae_pixel_flow_256.py) | **Flagship Zero-VAE 256×256 Pixel-Space Flow Matching trainer** |
| [`scripts/08_train_optical_23m_hq.py`](scripts/08_train_optical_23m_hq.py) | 23.1M-param Latent Optical-only trainer (4,509 galaxies, 19,212 views, 4D conditioning) |
| [`figures/`](figures/) | Verification plots: `fig_multiband_comparison_256.png`, `fig_real_vs_generated_jwst_256.png`, `fig_real_vs_generated_256.png`, `fig_diffusion_grid_mstar_sfr.png/.pdf` |
