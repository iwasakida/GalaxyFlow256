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
