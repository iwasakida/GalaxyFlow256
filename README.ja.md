# GalaxyFlow256

**物理観測量 $(M_\star, \mathrm{SFR}, \mathrm{sSFR}, b/a)$ を条件とした 256×256 高解像度・近傍銀河画像生成モデル（Conditional Latent Flow Matching）**

[English](README.md) | **日本語 (Japanese)**

> [**MergerTreeInfoLimit**](https://github.com/iwasakida/MergerTreeInfoLimit) における条件付き Tree-GNN マージャーツリーの銀河画像可視化モジュールとして構築・分離したリポジトリです。

![同一物理量の銀河に対する Optical / JWST-SW / JWST-LW マルチバンド条件付き生成比較](figures/fig_multiband_comparison_256.png)

---

## 概要

事前学習済み `stabilityai/sd-vae-ft-mse` の潜在空間（`32×32×4`）上で **Conditional Rectified Flow（Flow Matching）** を学習し、物理観測量・赤方偏移・望遠鏡／フィルタバンドを条件として 256×256 のリアルな銀河画像を生成します。

- 物理量：$\log_{10}(M_\star / M_\odot)$, $\log_{10}(\mathrm{SFR})$, $\log_{10}(\mathrm{sSFR})$, 軸比 $b/a$, 赤方偏移 $z$
- **バンド／望遠鏡条件（3モード）**：
  1. `optical_grz`：近傍可視光 SDSS DR17 + Legacy Survey DR10（`g, r, z`）
  2. `jwst_sw_115_150_277`：**JWST NIRCam 短波長**（`F115W, F150W, F277W`、CEERS DJA v7.2）
  3. `jwst_lw_150_277_444`：**JWST NIRCam 長波長**（`F150W, F277W, F444W`、CEERS DJA v7.2）

![実JWST CEERS銀河と生成JWST 256x256銀河の直接比較](figures/fig_real_vs_generated_jwst_256.png)

### JWST NIRCam マルチバンド生成の考察

- **同一物理量でのバンド切替（`fig_multiband_comparison_256.png`）**: 同じ乱数シードと物理量 $(M_\star, \mathrm{SFR}, b/a)$ のまま、近傍可視光（`g, r, z` のグランドデザイン渦巻）↔ JWST 短波長（`F115W/150W/277W` の星形成クランプ構造）↔ JWST 長波長（`F150W/277W/444W` の滑らかな恒星質量骨格・ダストコア）を連続的に切り替えて生成できることを確認しました。
- **赤方偏移による再現精度と背景ノイズ（`fig_real_vs_generated_jwst_256.png`）**: $z \approx 0.5\text{--}1.3$ 帯では実 CEERS 観測と極めて近い形態・色・渦巻構造を再現します。一方 $z \gtrsim 1.8$ では、高赤方偏移特有のコンパクト・クランピー形態と同時に、実データ由来の低表面輝度ピクセルノイズも忠実に再現されます。
- **可視化用途での使い分け**: `MergerTreeInfoLimit` のポスター用マージャーツリー図のように全ノードで高S/N・高コントラストな渦巻構造を見せる用途では近傍可視光モード（$R_e \ge 7.5''$）が最もクリーンであり、JWST モードは望遠鏡・バンド間の見た目変換や高赤方偏移銀河のリアルな観測再現の検証に適しています。

![星質量と星形成率に対する 256x256 条件付き生成銀河グリッド](figures/fig_diffusion_grid_mstar_sfr.png)

## データセットと前処理パイプライン（v2：計 42,964 クリーンビュー）

1. **可視光 Optical（4,509 近傍銀河 → 19,212 ビュー）**：
   - 超近傍 SDSS DR17 + Legacy Survey DR10/DR9 の **2,502 銀河**（$R_{50,r} \ge 7.5''$）に、タイト・トリミング済み近傍 MaNGA DR17 + DR9 の **2,007 銀河**（$R_e \ge 6.8''$、MPA-JHU 総SFRスケールへ整合）を統合。
2. **JWST NIRCam 4大ディープフィールド（SNR ≥ 30 の 1,735 銀河 × 2パレット → 23,752 ビュー）**（[`scripts/06_fetch_jwst_multifield.py`](scripts/06_fetch_jwst_multifield.py)）：
   - **CEERS**（497）・**GOODS-S / JADES**（507）・**PRIMER-COSMOS**（371）・**PRIMER-UDS**（360）の4領域から、4バンドすべてで `SNR >= 30`・背景色ノイズ厳格除外・飽和前景星除去を満たす超クリーン銀河のみを抽出。
3. **モデル大型化と追加学習（v2：23.1M パラメータ）**（[`scripts/07_train_v2_23m_multiband.py`](scripts/07_train_v2_23m_multiband.py)）：
   - `LatentUNet32(base_dim=128)`（`128→256→512`）へ拡張し、線形ウォームアップ＋コサイン学習率減衰＋EMA `0.998` で 20,130 ステップ学習（loss は v1 の `0.5802` から **`0.4854`** へ大幅改善し、$z \sim 2$ 帯まで背景ノイズの少ない鮮明な JWST 生成を実現）。

![同一物理量における実SDSS+DR10銀河と256x256生成銀河の直接比較](figures/fig_real_vs_generated_256.png)

## 再現手順

```sh
uv sync --python 3.12

# 1. 超近傍 SDSS DR17 + Legacy Survey DR10/DR9 の 256x256 画像取得・前処理
uv run python scripts/01_fetch_sdss_nearby_dr10.py

# 2. SD-VAE 事前エンコードと 256x256 Latent Flow Matching の学習
uv run python scripts/02_train_latent_flow_256.py --epochs 60 --batch-size 64 --lr 2e-4

# 3. 任意の (log M*, log SFR, b/a) から 256x256 銀河画像を生成
uv run python scripts/03_sample_galaxies.py --log-mstar 10.6 --log-sfr 0.5 --ba 0.82 --n-samples 4
```
