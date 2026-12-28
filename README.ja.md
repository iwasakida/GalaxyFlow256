# GalaxyFlow256

**物理観測量 $(M_\star, \mathrm{SFR}, \mathrm{sSFR}, b/a)$ を条件とした 256×256 高解像度・近傍銀河画像生成モデル（Conditional Latent Flow Matching）**

[English](README.md) | **日本語 (Japanese)**

> [**MergerTreeInfoLimit**](https://github.com/iwasakida/MergerTreeInfoLimit) における条件付き Tree-GNN マージャーツリーの銀河画像可視化モジュールとして構築・分離したリポジトリです。

![星質量と星形成率に対する 256x256 条件付き生成銀河グリッド](figures/fig_diffusion_grid_mstar_sfr.png)

---

## 概要

事前学習済み `stabilityai/sd-vae-ft-mse` の潜在空間（`32×32×4`）上で **Conditional Rectified Flow（Flow Matching）** を学習し、以下の4つの物理量から 256×256 のリアルな銀河画像を生成します。

- $\log_{10}(M_\star / M_\odot)$：総星質量（MPA-JHU）
- $\log_{10}(\mathrm{SFR} / M_\odot\,\mathrm{yr}^{-1})$：総星形成率（MPA-JHU）
- $\log_{10}(\mathrm{sSFR} / \mathrm{yr}^{-1})$：比星形成率
- $b/a$：見かけの軸比（正面視とエッジオン円盤の混在によるぼやけを防止）

## データセットと前処理パイプライン

1. **超近傍 SDSS DR17 カタログ抽出**（[`scripts/01_fetch_sdss_nearby_dr10.py`](scripts/01_fetch_sdss_nearby_dr10.py)）：$0.001 \le z \le 0.045$・視半径 $7.5'' \le R_{50,r} \le 120''$ の大視半径近傍銀河を抽出し、MPA-JHU の正確な $(M_\star, \mathrm{SFR})$ と軸比 $b/a$ を紐付け。
2. **Legacy Survey DR10 / DR9 256×256 カットアウト取得と前処理**：
   - 視野角 $\mathrm{FOV} \approx 4.6\,R_{50}$ のタイト・トリミングにより、渦巻腕やダストレーンが 256×256 画像の 75–80%（潜在空間で 24×24 ピクセル）を占めるよう最適化。
   - 背景スカイ減算＋連結成分マスクにより、周辺の前景色星や無関係な背景銀河を除去。
   - 飽和星やバンド欠損（紫色タイル）を自動除外した **2,502 天体**（$R_e \ge 10.5''$ は 8 ビュー、それ以外は 4 ビューの計 **11,184 ビュー**）で学習。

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
