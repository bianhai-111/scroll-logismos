# ScrollLOGISMOS v4.0 + `RectoLock-Open v1.0`

**Pure-Physics C++17 Multi-Sheet Surface Refinement + Open Recto-Locked Surface Corpus (`16/16` Segments Across `11` Scrolls, `59.72M px`, `-97.2%` Severe Drift) + Zero-Circularity Controlled A/B 3D Surface-Detection Proof Evaluated on `120` Independent `Qualzz20/ATLAS-15k` Patches (`6/6` Unseen Scrolls Won Every Metric, `4.94×` Sharper Recto Crests `119/120`, `-21.3%` Error `106/120`, `+17.6%` Surface F1 `112/120`, Wilcoxon `p < 1e-12`) + `28/28` Zero-Shot `ATLAS-15k` Sub-Voxel Polish + Nine Zero-Collision Upstream `ScrollPrize/villa` PRs**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bianhai-111/scroll-logismos/blob/main/colab/ScrollLOGISMOS_1Click_Refine.ipynb)
[![RectoLock-Open v1.0 Assets](https://img.shields.io/badge/Release_v4.0.0-16_Surfaces_%2B_3D_UNet_Weights-orange)](https://github.com/bianhai-111/scroll-logismos/releases/tag/v4.0.0)
[![ATLAS-15k A/B Proof](https://img.shields.io/badge/ATLAS--15k_A%2FB-4.94x_Crest_%7C_p%3C1e--12-red)](#0a-rectolock-open-v10--controlled-ab-3d-surface-detection-proof-on-120-independent-atlas-15k-patches-v40)
[![C++17 Zero-Dep](https://img.shields.io/badge/C%2B%2B17-Zero%20External%20Deps-blue)](#7-quickstart)
[![Zero Hallucination](https://img.shields.io/badge/Ink%20Policy-100%25%20Physical%20CT%20Only-brightgreen)](#6-architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

`ScrollLOGISMOS v4.0` + `RectoLock-Open v1.0` is a drop-in, CPU-only C++17 + Python toolkit and open refined surface dataset built directly for **Volume Cartographer 3D (VC3D)** `.tifxyz` surfaces, `Qualzz20/ATLAS-15k`, and `ScrollPrize/villa`. It addresses both **downstream surface-model training label localization** (Vesuvius Challenge Open Problems Callouts #1 & #5) and **production multi-column surface refinement** across Herculaneum scrolls (`2.40 µm` to `9.37 µm`, `53 keV` to `116 keV`) without ever inventing or hallucinating ink pixels:

1. **CT-Guided Curved Bridging & Recto Locking (`recto-snap`)**: Repairs wide missing stripes (including 180° curved U-turns), fold tears, sheet-jumps, and off-recto depth wobble using exact bilinear-blended Coons / inextensible $C^1$ Hermite bridging + exact **Wu & Chen (2002) / Li-Wu-Chen-Sonka (TPAMI 2006) Minimum-Closure Dinic $s\text{-}t$ Min-Cut** with an **$O(L)$ Directional Air-Valley Wrap-Jump Barrier** on percentile-adaptive synchrotron CT volumes (`53 keV` to `116 keV`, Paganin, raw zero-Paganin `pag0`, ultra-high-res `2.403 µm`, and Dec 2026 `vctomo-pag80`).
2. **Overlap-Add Streaming Tiled Whole-Surface & Steep Crinkle-Tracking Refinement (`tile-snap --upsample 2/4 --crinkle --passes 2`)**: Streams OME-Zarr chunks directly from anonymous AWS S3 over HTTP Keep-Alive (`urllib3.PoolManager`, `--cache-dir none` pure in-memory LRU, `0` bytes SSD footprint, up to `4.4 MB/s`) with raised-cosine tile feathering (`0` tile seams, `0` boundary jumps), collapsing independent neural autofocus error `|dz|` by `-56.8%` across 10 strictly held-out scrolls!
3. **True Coupled $K \ge 2$ Multi-Wrap Non-Crossing Un-Crossing (`coupled-repair`) & Global Z3 Winding Audit (`winding-audit`)**: Simultaneously optimizes $K$ adjacent papyrus wraps with hard non-crossing separation constraints (`147 -> 0` on `PHerc0139` and `30 -> 0` interior crossings on `PHerc1447` adversarial collision tests on real meshes), paired with a Bombe BFS + Z3 MaxSMT global winding auditor that detects duplicate wraps (e.g., `PHerc0139 w045 == w046`) and emits contradiction-free `relative_windings` JSON for `spiral-fitting`.
4. **Nine Zero-Collision Upstream `ScrollPrize/villa` PRs** (3 live OPEN PRs `#3167–#3169` independently verified & recommended for merge by `@villa-review`, plus 6 zero-conflict branches pushed & ready on `bianhai-111/villa` respecting the 3-open-PR cap):
   - **PR #3167** ([`ScrollPrize/villa#3167`](https://github.com/ScrollPrize/villa/pull/3167) · [`upstream_pr/`](upstream_pr/)): Fixes 3 bugs in `volume-cartographer/core/src/InpaintSurface.cpp` — anisotropic `medianKnownSpacing()` collapse (`-49.3%` to `-83.9%` exact `DistLoss+StraightLoss` RMSE drop on our real `PHerc0139`/`PHerc1447` cutouts; independently verified by `@villa-review` across 32 random windows/scroll with pooled real-Ceres RMSE `3.42 -> 1.88 vox` on `PHerc0139 w025` and `4.55 -> 4.11 vox` on `PHerc1447 w062`, and `25.5 -> 0.037 vox` on the anisotropic plane doctest), outer-padding Ceres DOF leak (up to `0.67 vox` shift eliminated), and 64-iteration `diffuseFill` `(0,0,0)` seeding cap (`144 -> 0` unseeded diffusion cells, zero `cv::Mat` clones).
   - **PR #3168** ([`ScrollPrize/villa#3168`](https://github.com/ScrollPrize/villa/pull/3168) · [`upstream_pr_2/`](upstream_pr_2/)): Replaces `vc_reader/src/cpp/thinning/skeleton.cpp` (backing `vc_reader.thinning.skeletonize` & `transforms.MedialSurface`) with 64-pixel bit-parallel SWAR Zhang–Suen / Guo–Hall thinning, word-level dirty frontiers, and `StaticPool` slice parallelism — **`6.4–6.7×` faster 1T (`4096²`)**, **`22.5–46.4×` faster on `128×512×512` 3D scroll CT masks**, **`-92%` to `-95%` per-slice workspace RAM**, **100% bit-identical** (independently verified on Linux x86-64 GCC 15.2 by `@villa-review`: `208.1 -> 30.3 ms` = `6.9×` 1T, `96 -> 2.16 MiB` peak heap, `353.3 -> 18.5 ms` = `19.1×` on 4 CPUs; includes `@villa-review`'s partial-overlap `memmove` & single-thread reference benchmark fixes).
   - **PR #3169** ([`ScrollPrize/villa#3169`](https://github.com/ScrollPrize/villa/pull/3169) · [`upstream_pr_3/`](upstream_pr_3/)): Pure-1T CPU fast paths (CUDA-safe, `VCR_TARGET_CLONES`) for `vc_reader/src/cpp/transforms/cpu/{oriented_blur,motion_blur,zoom_blur}.hpp` — **`13.7–20.0×`** on `OrientedBlur`, **`14.7–18.6×`** on `MotionBlur`, **`6.1–8.0×`** on 3D `ZoomBlur` (independently verified on Linux x86-64 Clang 21.1 by `@villa-review`: `13.6× / 18.5× / 11.0×` byte-identical; byte-identical under default Clang/GCC and `-ffp-contract=off`, within `<= 4 ULP` under GCC `-march=x86-64-v3` FMA contraction).
   - **PR #4 Branch Ready** ([`compare`](https://github.com/ScrollPrize/villa/compare/main...bianhai-111:villa:perf/vc-reader-spatial-resample) · [`upstream_pr_4/`](upstream_pr_4/)): Pure-1T CPU fast paths (byte-identical under default builds & `-ffp-contract=off`, CUDA-safe, `VCR_TARGET_CLONES`) for `vc_reader/src/cpp/transforms/cpu/spatial.hpp` (`Affine` & `Elastic` 2D/3D) — **`1.8–5.5×`** across `float32` CT images and `uint8` `C=1/C=3` label stacks (`1,377/1,377` adversarial + ASan/UBSan cases passing).
   - **PR #5 Branch Ready** ([`compare`](https://github.com/ScrollPrize/villa/compare/main...bianhai-111:villa:perf/vc-reader-fast-fft) · [`upstream_pr_5/`](upstream_pr_5/)): Zero-dependency mixed-radix (`4/2/3/5`) Stockham auto-sort R2C/C2R pruned 3D/2D FFT + linear `FDA` residual for `vc_reader/src/cpp/transforms/{shared/fourier.hpp,cpu/gibbs_ringing.hpp,cpu/fourier_domain_adaptation.hpp}` (CUDA `cuFFT` untouched, `VCR_TARGET_CLONES`, zero-alloc Bluestein fallback for prime lengths) — **`61.3–77.0×`** on default `FDA(fraction=0.1)` (`1,503 -> 19.5 ms`), **`28.8–51.3×`** on `GibbsRinging`, **`20.0–29.4×`** even on full-spectrum `FDA(fraction=1.0)`, and **`9.6–11.1×`** on prime `67³` (`701/701` adversarial + ASan/UBSan + `-ffp-contract=off` passing, `worst_f32 = 1.19e-6`, `worst_f64 = 1.11e-14`).
   - **PR #6 Branch Ready** ([`compare`](https://github.com/ScrollPrize/villa/compare/main...bianhai-111:villa:perf/vc-reader-fast-median) · [`upstream_pr_6/`](upstream_pr_6/)): Pure-1T 0-ULP bit-identical `MedianFilter` acceleration + **fixes an ASan-verified upstream heap-buffer-overflow in `shared/median.hpp:189`** (`median3_rows` OOB read past `ix` whenever `nx % lanes == 1`, e.g., `nx = 1, 33, 65, 129`) via a 0–1-principle-proven 3-stage separable `3×3×3` network (`median27_volume`) and exact 256-quantile lazy two-level Perreault–Hébert refinement (`median_quantile_exact`) — **`9.2–15.6×`** on `uint8 k=3`, **`3.8–9.6×`** on `float32 k=3`, **`8.7–14.2×`** on exact continuous `float32 k=5/7` (`796/796` 0-ULP bit-identical + `318/318` ASan/UBSan passing).
   - **PR #7 Branch Ready** ([`compare`](https://github.com/ScrollPrize/villa/compare/main...bianhai-111:villa:fix/lasagna-pred-dt-uint8-mask) · [`upstream_pr_7/`](upstream_pr_7/)): Fixes Issue `#3069` (`lasagna/preprocess_cos_omezarr.py` `uint8` bitwise `~mask` freezing off-surface EDT at constant `80` on `96.9%` of voxels) + CPU regression test (`PredDtSlabEncodingTests`).
   - **PR #8 Branch Ready** ([`compare`](https://github.com/ScrollPrize/villa/compare/main...bianhai-111:villa:fix/spiral-fitting-track-exclusion-split) · [`upstream_pr_8/`](upstream_pr_8/)): Fixes Issue `#3174` (`spiral-fitting/tracks.py` & `track_graph.py` `track_exclusion_radius > 0` silent cross-gap chord corruption, orphan chords, and stale arc lengths) with vectorized `O(N)` contiguous-run splitting + regression test (`TrackExclusionSplittingTests`).
   - **PR #9 Branch Ready** ([`compare`](https://github.com/ScrollPrize/villa/compare/main...bianhai-111:villa:perf/vc-reader-fast-defocus) · [`upstream_pr_9/`](upstream_pr_9/)): Pure-1T bit-exact (`max_rel = 0.00e+00`) Z-symmetric folded + hybrid 1D/2D SAT acceleration for `vc_reader/src/cpp/transforms/cpu/defocus.hpp` — **`3.1–59.7×`** on 3D `128³` CT `f32` (`r=12.0`: `4.7–5.6 s -> 94–110 ms`) and **`3.2–43.0×`** on 2D `512²` (`190/190` correctness + `168/168` ASan/UBSan tests, C++23 `-Werror` clean).

---

## 0A. `RectoLock-Open v1.0` & Controlled A/B 3D Surface-Detection Proof on `120` Independent `ATLAS-15k` Patches (`v4.0`)

Directly testing Vesuvius Challenge Open Problems **Callout #1** (*"Create datasets with labels better localized on the papyrus' recto"*) and **Callout #5** (*"The next major gains in unrolling may come from better labels rather than simply larger models"*), we:
1. **Refined and packaged `16` public multi-column `.tifxyz` surfaces across `11` scrolls (`59.72M` pixels, `16/16` `3DINK_PRIZE_ALLOWED=True`)** — downloadable ready-to-drop-in for VC3D from [`v4.0.0` Release Assets](https://github.com/bianhai-111/scroll-logismos/releases/tag/v4.0.0) (`RectoLock-Open_v1_16_Surfaces_11Scrolls.zip`, zero C++ compilation required!). Across all `16/16` segments, pure-physics `ScrollLOGISMOS` cuts severe `>2.0 vox` off-sheet drift **`26.25% → 0.73%` (`-97.2%`, `16/16` wins)**, slashes V5 4-pass TTA `|dz|` **`1.401 → 0.534 vox` (`-61.9%`, `16/16` wins)**, lifts CT contrast **`+72.6%` (`16/16` wins)**, and raises V5 4-pass TTA ink SNR on **`14/16` segments**.
2. **Ran a strictly zero-leakage, zero-circularity Controlled A/B 3D Surface-Detection Training Experiment**:
   - **Train split (`6` scrolls: `PHerc0009B`, `PHerc0139`, `PHerc0343P`, `PHerc0814`, `PHerc0841`, `PHerc0211`)**: `308` paired `96³` CT cubes supervised strictly inside the identical `±5.5 vox` single-sheet corridor. Two **identical `RectoNet3D` (5.2M params, seed `42`, identical augmentations & optimizer)** models were trained — **Model A** on official `.tifxyz` labels vs **Model B** on `ScrollLOGISMOS`-locked `.tifxyz` labels (1-vox mask IoU between raw and locked labels = only `0.118`). Both checkpoints are attached to [`v4.0.0`](https://github.com/bianhai-111/scroll-logismos/releases/tag/v4.0.0).
   - **Independent External Test (`120` `Qualzz20/ATLAS-15k` expert recto patches across `6` strictly never-seen scrolls — including three 0-segment GP-2027 scrolls `PHerc0125`, `PHerc1218`, `PHerc1545`)**: Neither model ever saw `ATLAS-15k` or any test scroll!

| Independent `ATLAS-15k` Metric (`N = 120` Patches, `6` Unseen Scrolls) | Model A (Official `.tifxyz` Labels) | **Model B (`RectoLock` Labels)** | Change | Patch Wins | Scroll Wins | Exact Wilcoxon `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mean Normal-Crest Error `\|dz\|` vs `ATLAS-15k` (`vox`)** | `2.110` | **`1.661`** | **`-21.3%`** | **`106 / 120`** | **`6 / 6`** | **`< 1e-12`** |
| **Recto Lock Rate (`<= 1.0 vox` of `ATLAS-15k` GT)** | `43.94%` | **`55.18%`** | **`+25.6%`** (`+11.2 pp`) | **`97 / 120`** | **`6 / 6`** | **`< 1e-12`** |
| **Severe Off-Sheet Drift (`> 2.0 vox` from GT)** | `37.89%` | **`27.00%`** | **`-28.7%`** | **`103 / 120`** | **`6 / 6`** | **`< 1e-12`** |
| **Surface F1 @ `1.0 vox` (Single-Sheet Corridor)** | `0.5220` | **`0.6137`** | **`+17.6%`** | **`112 / 120`** | **`6 / 6`** | **`< 1e-12`** |
| **Predicted Crest Sharpness (`On-Recto − Flank Prob`)** | `0.0614` | **`0.3034`** | **`+393.9%` (`4.94×`)** | **`119 / 120`** | **`6 / 6`** | **`< 1e-15`** |

3. **Zero-Shot Sub-Voxel Polish Synergy on `Qualzz20/ATLAS-15k` (`28/28` Unanimous Wins)**: Applying `ScrollLOGISMOS` directly to `28` unseen `ATLAS-15k` patches across all 6 unseen scrolls lifts CT contrast **`19.35 → 26.56` (`+37.3%`, `28/28`)** and 1-vox recto lock **`43.5% → 57.3%` (`+31.8%`, `28/28`)** with a sub-voxel **`0.50 vox`** median 3D shift (`max = 1.00 vox`, zero wrap jumps). Full tables & raw JSON: [`benchmarks/RECTOLOCK_OPEN_V1_REPORT.md`](benchmarks/RECTOLOCK_OPEN_V1_REPORT.md) & [`benchmarks/RECTOLOCK_OPEN_V1_REPORT.json`](benchmarks/RECTOLOCK_OPEN_V1_REPORT.json) | Reproducible Colab Notebook: [`colab/RectoLock_Open_v1_A100_Engine.ipynb`](colab/RectoLock_Open_v1_A100_Engine.ipynb).

![RectoLock-Open v1.0 Controlled A/B 3D Surface-Detection Proof on 120 Independent ATLAS-15k Patches](assets/14_rectolock_ab_3dunet_atlas15k_proof.png)

![RectoLock-Open v1.0 16-Segment Open Corpus and ATLAS-15k Sub-Voxel Synergy](assets/15_rectolock_open_v1_corpus_and_synergy.png)

---

## 0B. 30.86M-Pixel Production Multi-Column Recovery (5 Never-Seen Scrolls, `v3.1`)

To verify that pure-physics `ScrollLOGISMOS` scales cleanly from diagnostic crops to **full multi-column production unwraps (`1900×3440` & `1900×2480`, `30,856,000` pixels total)** without drifting or breaking across wide crinkle fields, we refined **5 never-seen Herculaneum scrolls** (`5/5` never seen by `Reader V5`; `4/5` never seen by `Reader V4` or `V5`) using pure-physics C++17 (`tile-snap --upsample 2 --crinkle --passes 2`, `0` ML weights) and evaluated every pixel with frozen MIT `Reader V4` and **4-pass TTA frozen `Reader V5`**:

| Production Strip (`30.86M px` Total) | Unseen Status | Size (px) | CT Contrast (`z=0`) | AirVoid% | Lock@1v% | V5 4-Pass TTA `|dz|` | Severe `>2v` Drift | V5 4-Pass Ink SNR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PHerc0306B w074`** *(First Letters)* | Never-Seen V4 & V5 | `1900×3440` | `26.46 → 45.02` (**+70.1%**) | `21.05% → 6.38%` | `20.49% → 37.46%` | `1.303 → 0.388` (**-70.2%**) | **`21.85% → 0.00%`** | `25.31 → 29.24` (**+15.5%**) |
| **`PHerc0172 w074`** *(Scroll 5, 53 keV)* | Never-Seen V5 | `1900×3440` | `28.18 → 51.41` (**+82.5%**) | `25.60% → 11.76%` | `16.66% → 34.85%` | `1.770 → 0.493` (**-72.2%**) | **`39.71% → 0.65%`** | `7.10 → 9.09` (**+28.0%**) |
| **`PHerc1447 w058`** *(116 keV)* | Never-Seen V4 & V5 | `1900×3440` | `26.47 → 48.91` (**+84.8%**) | `18.07% → 4.07%` | `20.65% → 44.91%` | `1.683 → 0.484` (**-71.2%**) | **`34.81% → 0.08%`** | `14.05 → 17.62` (**+25.4%**) |
| **`PHerc0343 w047`** *(116 keV)* | Never-Seen V4 & V5 | `1900×3440` | `15.84 → 26.97` (**+70.2%**) | `20.54% → 20.52%` | `14.21% → 25.51%` | `1.336 → 0.530` (**-60.4%**) | **`24.58% → 0.57%`** | `31.70 → 34.90` (**+10.1%**) |
| **`PHerc0800 auto`** *(116 keV)* | Never-Seen V4 & V5 | `1900×2480` | `9.73 → 17.01` (**+74.9%**) | `36.99% → 37.03%` | `10.75% → 21.54%` | `0.921 → 0.435` (**-52.8%**) | **`11.34% → 0.07%`** | `43.43 → 53.49` (**+23.2%**) |
| **5-Scroll Mean (`5/5` Unanimous)** | **`5/5` Never-Seen V5** | **`30.86M px`** | **`21.34 → 37.86` (+76.5%)** | `24.45% → 15.95%` | **`16.55% → 32.85%` (+97.9%)** | **`1.403 → 0.466` (-65.4%)** | **`26.46% → 0.27%` (-99.0%)** | **`24.32 → 28.87` (+20.4%)** |

- **Key production takeaway**: Across `30.86M` unwrapped pixels, severe off-sheet drift (`|dz| > 2.0 vox`) drops **`-99.0%` (`26.46% → 0.27%`)**, in-focus surface (`|dz| <= 1.0 vox`) jumps **`45.88% → 92.55%`**, and **all `5/5` scrolls post `+10.1%` to `+28.0%` higher frozen Reader V5 4-pass TTA ink SNR** — even AFTER V5's own built-in neural autofocus runs! Full metrics and sanitized JSON: [`benchmarks/WHOLE_SCROLL_BENCHMARK_v3_1.md`](benchmarks/WHOLE_SCROLL_BENCHMARK_v3_1.md) & [`benchmarks/WHOLE_SCROLL_BENCHMARK_v3_1.json`](benchmarks/WHOLE_SCROLL_BENCHMARK_v3_1.json).

![30.86M-Pixel Production Multi-Column Recovery Across 5 Never-Seen Scrolls](assets/12_a100_31mpx_5scroll_multicolumn_recovery.png)

![5-Scroll Quantitative Dashboard and PHerc0343 Greek Text Proof](assets/13_a100_31mpx_5scroll_dashboard.png)

---

## 0C. Ten-Scroll Strictly Zero-Leakage Dual-Model Benchmark (Issue `#3229` Compliant)

Directly addressing Issue `#3229` data-leakage concerns, we benchmarked pure-physics `ScrollLOGISMOS` (`tile-snap --upsample 2 --crinkle --passes 2`, `0.42–0.79 s` CPU, `0` ML weights, `$0` GPU) vs official published `.tifxyz` surfaces on **10 independent Herculaneum scrolls** (`53–116 keV`, `7.91–9.37 µm`) verified **0/99 absent** from `reader-v4.pth`'s training manifest (**`6/10` scrolls never seen by Reader V4; `7/10` scrolls never seen by Reader V5**):

| Metric (`N = 10` Independent Scrolls) | Official `.tifxyz` (Mean) | **ScrollLOGISMOS (Mean)** | Mean Change | Win Rate | Exact Wilcoxon `p` (2-sided) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Physical CT Two-Sided Contrast (`z=0`)** | `33.38` | **`63.63`** | **`+97.9%`** | **`10 / 10`** | **`0.00195`** |
| **CT Air-Void Drop (`%` off-sheet)** | `15.13%` | **`4.11%`** | **`-75.7%`** | **`10 / 10`** | **`0.00195`** |
| **CT 1-Voxel Recto Sheet Lock (`%`)** | `24.81%` | **`49.00%`** | **`+98.0%`** | **`10 / 10`** | **`0.00195`** |
| **Thin 3-Slice Signal Capture (`%`)** | `47.17%` | **`71.58%`** | **`+52.6%`** | **`10 / 10`** | **`0.00195`** |
| **Independent Frozen `Reader V5` AutoFocus `|dz|`** | `1.248 vox` | **`0.527 vox`** | **`-56.8%`** (`-63.2%` med) | **`10 / 10`** | **`0.00195`** |
| **`Reader V5` In-Focus Surface (`|dz| <= 1.0 vox`)** | `47.52%` | **`88.44%`** (`92.6%` med) | **`+88.9%`** | **`10 / 10`** | **`0.00195`** |
| **`Reader V5` Severe Off-Sheet Drift (`|dz| > 2.0 vox`)** | `19.62%` | **`1.09%`** (`0.2%` med) | **`-95.2%`** (`-99.4%` med) | **`10 / 10`** | **`0.00195`** |
| **Frozen `Reader V5` Ink SNR (`p99.5 / MAD`)** | `6.12` | **`7.04`** | **`+29.8%`** (`+47.8%` med) | `7 / 10` | `0.264` |

- **7/7 Never-Seen-by-V5 subset** (`PHerc0841`, `PHerc0306B`, `PHerc1447`, `PHerc0343`, `PHerc0211`, `PHerc0800`, `PHerc0172`): neural autofocus error `|dz|` collapses **`-59.3%`** (`1.251 -> 0.486 vox`, `7/7` wins, `p = 0.0156`), with severe `>2 vox` drift plunging to `0.0%–1.4%`.
- **Downstream Ink Wins**: On never-seen `PHerc0306B w074`, frozen MIT Reader V4 high-confidence Greek ink (`>0.5`) **more than doubles (`6.85% -> 14.73%`, `+115%`)** while Reader V5 SNR jumps **`+40.2%`**; `PHerc0172` (`+57.2%`), `PHerc1447` (`+54.4%`), `PHerc0343` (`+52.9%`), `PHerc0814` (`+50.4%`), and `PHerc0009B` (`+59.8%`) all post huge Reader V5 ink SNR gains even AFTER V5's own built-in neural autofocus runs! Full per-scroll breakdown and JSON data: [`benchmarks/MASTER_10SCROLL_BENCHMARK.md`](benchmarks/MASTER_10SCROLL_BENCHMARK.md) & [`benchmarks/MASTER_10SCROLL_BENCHMARK.json`](benchmarks/MASTER_10SCROLL_BENCHMARK.json).

![10-Scroll Strictly Zero-Leakage Benchmark](assets/11_10scroll_zero_leakage_benchmark.png)

---

## 1. Three-Tier Head-to-Head vs Official `ScrollPrize/villa` `InpaintSurface.cpp`

We benchmarked three tiers on calibrated real-CT ground-truth surfaces from `PHerc0139` (`9.362 µm · 113 keV`) and `PHerc1447` (`8.640 µm · 116 keV`) using the **exact 1:1 upstream `InpaintSurface.cpp` Ceres residual equations** (`DistLoss`: `d/dist - 1` / `dist/d - 1` at `w=1`, `StraightLoss`: `1 - cos(d1, d2)` at `w=1`): (1) Upstream buggy isotropic `InpaintSurface.cpp`, (2) Our surgical upstream PR patch (`medianKnownSpacingXY()`, geometry-only), and (3) `ScrollLOGISMOS v2.2` (CT-guided Coons/Hermite + exact LOGISMOS min-cut):

| Calibration Case (Real CT Ground Truth) | Exact Upstream Buggy `InpaintSurface` (Iso) | **Our Upstream PR Patch** (Per-Axis, No CT) | **`ScrollLOGISMOS v2.2`** (CT + Min-Cut) | **PR Patch Gain vs Upstream** | **`v2.2` Gain vs Upstream / Speed** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`cal_s4`**: 69-vox curved U-turn 8-col stripe (`PHerc1447_w062`, `u=15.5, v=1.8`) | 25.443 vox (7.0% rec) | **4.104 vox** (37.8% rec) | **1.464 vox (89.5% rec)** | **-83.9%** | **-94.2%** (**-64.3% vs PR**, **58.7× faster**, `24 ms`) |
| **`cal_s2`**: Curved 8×10 sheet-jump patch (`PHerc0139_w025`, `u=5.2, v=3.0`) | 5.352 vox (35.0% rec) | **2.715 vox** (66.0% rec) | **0.965 vox (99.0% rec)** | **-49.3%** | **-82.0%** (**-64.5% vs PR**, `16.6 ms`) |
| **`cal_s3`**: 180° fold tear (`PHerc0139_w025`, `u=5.2, v=3.0`) | 2.873 vox (58.3% rec) | **0.550 vox** (100% rec) | **0.590 vox (100.0% rec)** | **-80.9%** | **-79.5%** (`20.9 ms`) |

*Key insight*: Fixing Bug #3 (`medianKnownSpacingXY`) directly inside `ScrollPrize/villa` immediately eliminates **`-49.3%` to `-83.9%`** of upstream `InpaintSurface` error on anisotropic grids; on curved multi-column holes (`cal_s2`, `cal_s4`) where pure geometry still drifts (`2.72–4.10 vox`), `ScrollLOGISMOS v2.2` cuts error a further **`-64.3%` to `-64.5%`** (`0.965–1.464 vox`, `89.5–99.0%` recall) at `58.7×` higher speed!

*Note on figure vs table*: The figure below visualizes the pure harmonic fill baseline (`RMSE = 25.31 vox`) against `ScrollLOGISMOS v2.2` (`RMSE = 1.464 vox`, `89.5%` recall); Table 1 above reports the full Ceres `DistLoss + StraightLoss` solve (`25.443 vox` upstream → `4.104 vox` PR #1 patch → `1.464 vox` `ScrollLOGISMOS v2.2`).

![Head-to-Head vs villa InpaintSurface on cal_s4](assets/01_head_to_head_vs_villa_inpaint.png)

---

## 2. Multi-Column Greek Ink Unwrap & Razor-Flat Surface-Volume Proof (`tile-snap`, Dec 2026 `vctomo-pag80`)

On Oxford Scroll 5 (`PHerc0172 w062`, dense confirmed ancient Greek text columns `r=519:539, c=18:82`, spanning **`400 × 1,280` voxels = `3.2 × 10.1 mm`**), standard `20-vox` (`scale=0.05`) meshes alias across `±10 vox` high-frequency papyrus crinkles, creating vertical black air-void chasms straight through Greek text columns. Streaming live from anonymous AWS S3 (`20261206143101-7.910um-53keV-vctomo-pag80-masked.zarr`, `$0` GPU) across 10 raised-cosine overlapping tiles and evaluating all **`77,265` high-resolution unwrapped pixels**:

| Metric (`77,265` Unwrapped Pixels, `77,170` With Sheet Signal, `3.2×10.1 mm` Greek Ink Strip) | BEFORE (`20-vox` grid) | `tile-snap 1×` (`20-vox`, 1,280 verts) | **`tile-snap 4× --crinkle --passes 2`** (`5-vox`, 19,481 verts) |
| :--- | :---: | :---: | :---: |
| **Two-Sided Air Contrast (`depth = 0`)** | 34.12 | 49.29 (`+44.5%`) | **78.40 (`+129.8%`)** |
| **Air-Void Dropouts (`depth = 0`)** | 14.76% | 8.11% | **1.73% (`-88.3%` reduction)** |
| **Recto Lock @ 1 vox (%)** | 21.88% | 31.65% (`1.45×`) | **56.13% (`2.57×`)** |
| **3-Slice Thin Surface-Volume Capture (%)** | 40.24% | 51.47% | **74.65% (`+34.4%` abs)** |
| **Peak-Depth Mean \|Offset\| / StdDev** | `3.51 / 3.96 vox` | `3.08 / 3.72 vox` | **`2.20 / 3.13 vox` (`-37.5%` mean)** |
| **Tile-Seam Jumps / C++ Total Runtime** | `0` | **`0`** (`410 ms`) | **`0`** (`2.20 s` for 2 passes × 19.5K verts) |

*Ultra-High-Res `2.403 µm` Multi-Tile Check (`PHerc0841 w00`, 2 overlapping tiles, `2,485` vertices in `672 ms` C++, `0` jumps / `0` bends)*: On the 14-teravoxel `2.403 µm · 77 keV` 2026 scan (64,800 unwrapped pixels), `tile-snap --upsample 2 --crinkle --passes 2` lifts contrast **`18.64 -> 41.75` (`+124.0%`)**, boosts Lock@2vox **`16.6% -> 36.7%` (`2.20×`)**, and raises 5-slice thin capture **`39.2% -> 60.9%`** while leaving adjacent true physical holes 100% untouched.

![PHerc0172 Multi-Tile Greek Ink Strip Before vs After](assets/06_PHerc0172_multitile_greek_ink_unwrap.png)

![PHerc0172 Surface-Volume Flattening Proof](assets/07_PHerc0172_multitile_surface_volume_flattening.png)

*Forensic 3D XY CT Cross-Section Audit (Zero Wrap-Jumping Verification)*: Even at the single worst-displacement vertex (`14.8 vox`, yellow circle below), overlaying the `BEFORE` (red) and `AFTER v2.2 4× --crinkle` (green) contours directly on real `PHerc0172` `vctomo-pag80` XY CT slices confirms that the mesh drops out of empty black air gaps straight back onto the **exact same continuous crinkled papyrus ribbon** with zero neighbor wrap-jumping:

![PHerc0172 4x Crinkle Forensic 3D XY CT Cross-Section](assets/10_PHerc0172_4x_crinkle_forensic_xy_ct.png)

---

## 3. Six-Scroll, Nine-Cube Validation (`0 / 601` Wrap-Jumps = `0.00%`) & Cross-Reconstruction Invariance

Tested zero-shot (fixed binary, zero per-scroll tuning) across **6 independent Herculaneum scrolls** and **9 large `128×512×512` (33.5M-voxel) synchrotron CT cubes** spanning a **4× voxel-resolution range (`2.403 µm` to `9.366 µm`)**, `53 keV` to `116 keV`, raw zero-Paganin (`pag0`), and **Dec 6, 2026 `vctomo-pag80`**:

| Scroll & Volume Reconstruction | Beamline / Resolution | Jumps (Before -> After) | Two-Sided Air Contrast | Air Void Fraction | Recto Lock@1vox / Wobble | Valley Crossings | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PHerc0841 w00`** (6th Unseen Scroll, PR `#3162` scroll) | 9.37 µm · 113 keV | `0 -> 0` | `23.38 -> 70.33` (**+200.9%**) | `23.6% -> 5.8%` | — | **0 / 62** | 57.2 ms |
| **`PHerc0841 w00` ULTRA-RES 2026** (14-Teravoxel scan) | **2.40 µm** · 77 keV | `0 -> 0` | `19.60 -> 32.51` (**+65.8%**) | `19.6% -> 12.4%` | — | **0 / 53** | 127.8 ms |
| **`PHerc0172 w062` Greek Ink ROI** (`Dec 2026 vctomo-pag80`) | 7.91 µm · 53 keV | `0 -> 0` | `12.53 -> 34.96` (**+179.0%**) | `14.2% -> 1.5%` | `19.0% -> 56.3%` (**2.96×**) / `2.83 -> 1.68 vox` | **0 / 73** | 26.9 ms |
| **`PHerc0172 w062` Greek Ink ROI** (`2024 53 keV` baseline) | 7.91 µm · 53 keV | `0 -> 0` | `9.84 -> 21.59` (**+119.5%**) | `0.0% -> 0.0%` | `29.4% -> 64.6%` (**2.20×**) / `2.38 -> 1.31 vox` | **0 / 63** | 24.9 ms |
| **`PHerc0139 w025`** (Raw Zero-Paganin `pag0` phase contrast) | 9.36 µm · 113 keV | `19 -> 0` (`bends 12->0`) | `17.76 -> 40.27` (**+126.7%**) | `60.9% -> 25.0%` | `26.8% -> 52.8%` (**1.97×**) | **0 / 61** | 44.2 ms |
| **`PHerc0139 w025`** (Default masked Paganin) | 9.36 µm · 113 keV | `19 -> 0` (`bends 12->0`) | `16.75 -> 32.41` (**+93.5%**) | `38.0% -> 16.1%` | — | **0 / 78** | 98.7 ms |
| **`PHerc1447 w058`** | 8.64 µm · 116 keV | `4 -> 0` | `11.62 -> 21.42` (**+84.4%**) | `20.4% -> 7.3%` | — | **0 / 75** | 57.0 ms |
| **`PHerc0172 w062`** (Unseen Oxford Scroll 5) | 7.91 µm · 53 keV | `0 -> 0` | `6.65 -> 15.43` (**+132.0%**) | `0.0% -> 0.0%` | — | **0 / 81** | 119.3 ms |
| **`PHerc0800` auto-grown** (Unseen 4th scroll) | 8.64 µm · 116 keV | `0 -> 0` | `9.90 -> 18.26` (**+84.4%**) | `0.7% -> 0.7%` | — | **0 / 55** | 54.9 ms |

![PHerc0841 6th Unseen Scroll 9.366um Proof](assets/08_PHerc0841_w00_6th_scroll_9p366um.png)

![PHerc0841 Ultra-High-Res 2.403um 77keV 2026 Proof](assets/09_PHerc0841_w00_ultra_2p403um_77keV.png)

### Cross-Reconstruction Physical Invariance Proof
Running `ScrollLOGISMOS v2.2` independently on radically different synchrotron reconstructions of the **exact same scroll region** converges to the **same physical 3D papyrus surface** within half a voxel:
- **`PHerc0139 w025`** (`default` vs raw zero-Paganin `pag0`, 186 in-CT nodes): **median 3D difference = `0.50 vox`**, mean `0.65 vox`, **`93.5% <= 2.0 vox`**.
- **`PHerc0172 w062` Greek Ink ROI** (`2024 53 keV` vs `Dec 2026 vctomo-pag80`, 134 ink-ROI nodes): **median 3D difference = `0.50 vox`**, mean `0.90 vox`, **`89.6% <= 2.0 vox`**.

![PHerc0172 Dec 2026 vctomo Greek Ink ROI Before vs After](assets/02_PHerc0172_dec2026_vctomo_greek_ink.png)

![PHerc0139 w025 128x512x512 Fold & Jump Repair](assets/03_PHerc0139_w025_fold_jump_repair.png)

---

## 4. True Coupled $K = 2, 3$ Non-Crossing Un-Crossing & Global Z3 Winding Audit

When adjacent wraps collide or cross inside a scroll, single-sheet optimizers cannot enforce mutual exclusion. `ScrollLOGISMOS v2.2` builds a **single coupled $K$-surface minimum-closure graph** with hard inter-sheet separation edges (`Wu & Chen 2002` / `LOGISMOS`):

- **`PHerc1447` (`K = 3`: `w058 + w060 + w062`, real 116 keV CT, full `14 × 32` coupled grid)**:
  - Native wraps (`44.6 ms`): `gap01 min = +9.66 vox`, zero negative inversions (`1` fixed outer-corner anchor on `w060↔w062` at `+0.83 vox`).
  - Adversarial collision (`36.7 ms`): **`31 -> 1` total (`30 -> 0` interior crossings on the colliding pair — `100%` of planted collisions resolved)**, `gap01 min` restored **`-14.06 -> +10.43 vox`** (zero negative inversions anywhere; only the 1 pre-existing `+0.90 vox` fixed outer-corner anchor remains `< 3 vox`).
- **`PHerc0139` (`K = 2`: `w045 + w047`, Issue `#3076`, real 113 keV CT)**:
  - Native wraps (`33.0 ms`): `crossings 0 -> 0`, `gap01 min +9.00 vox`, contrast `10.99 -> 12.60`.
  - Adversarial collision (`53.7 ms`): **`crossings 147 -> 0`**, min gap **`-28.24 -> +8.10 vox`**.
- **Global Bombe BFS + Z3 MaxSMT Winding Audit (`winding-audit`)**:
  - On `PHerc0139 (w045, w046, w047)`: instantly solved `SAT_OPTIMAL` (`0` conflicts), **automatically catching duplicate wraps `w045 == w046`** (`w = 0`, median dist `5.79 vox`) vs distinct adjacent wrap `w047` (`w = 1`, `36.87 vox`).
  - On `PHerc1447 (w058, w060, w062)`: cleanly solved `w = 0, 1, 2` (`0` conflicts, `0` duplicates), emitting verified `relative_windings` JSON for `spiral-fitting`.

![PHerc1447 K=3 Coupled Un-Crossing](assets/04_PHerc1447_K3_coupled_uncrossing.png)

![PHerc0139 K=2 Coupled Un-Crossing](assets/05_PHerc0139_K2_coupled_uncrossing.png)

---

## 5. Performance & 2.07M-Cell Production Stress Test

Tested on a full-size production **Scroll 1 (`PHercParis4_w038_7um`)** `.tifxyz` surface (`729 × 2,847 = 2,075,463` grid cells, `1,786,059` valid vertices) on a single 16 GB laptop CPU (Apple Silicon M-series):
- **Wall-clock time**: **`0.131 s`** (**15.8M cells/sec**)
- **Peak RSS**: **`276.8 MB`**
- **Geometry result**: Bridged **`+55,858`** strict interior holes (outer concave bays protected by boundary flood-fill + chord-length guard), `jumps 5 -> 1`, `max_step 65.07 -> 50.73 vox`, `99.9%` of 3.6M edges preserved within `[19.0, 22.0] vox`, `iso_err 0.0159 -> 0.0160`.
- **Full 9-case calibration + real-CT harness**: **`78.28 / 100`** (`0.485 s` total runtime, `19.98 MB` peak RSS, `0` crossings, `0` jumps, NaN/Inf + zero-CT fuzz `#2938` passed).

---

## 6. Architecture

```text
Input: VC3D .tifxyz (x.tif, y.tif, z.tif, meta.json) + Local CT .npy OR Anonymous S3 OME-Zarr
  │
  ├─► [Optional] winding-audit (Bombe BFS cycle check + Z3 MaxSMT integer windings)
  │       └─ Flags duplicate wraps & sheet switches; emits `relative_windings` JSON
  │
  └─► C++17 ScrollLOGISMOS v2.2 Core (zero external dependencies, -O3 -pthread)
        1. Outer-padding boundary flood-fill guard (protects concave outer mesh bays)
        2. Anisotropic jump / fold-inversion / multi-sheet collision hysteresis detector
        3. Exact bilinear-blended Coons patch (Lu + Lv - B) + 1D arc-length-matched C1 Hermite
        4. Percentile-adaptive cross-beamline CT stats (p15/p20/p50/p92/p98.5)
           + 5-pt tangent-plane denoising + two-sided flanking air-gap contrast + normal Hessian
        5. Exact Wu-Chen / LOGISMOS Minimum-Closure Dinic s-t Min-Cut (coupled K >= 1 surfaces)
  │
  └─► Output: 100% VC3D-compatible repaired .tifxyz + Before/After CT PNG + metrics JSON
```

---

## 7. Quickstart

### Zero-Install 1-Click Google Colab (Free CPU, `$0` GPU, 5 Real Scroll Presets + Download VC3D `.tifxyz.zip`)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bianhai-111/scroll-logismos/blob/main/colab/ScrollLOGISMOS_1Click_Refine.ipynb) — Runs in `<90 s` on a free Colab CPU runtime, streams S3 chunks directly, renders side-by-side Before/After CT, and downloads a ready-to-drop-in VC3D `.tifxyz.zip`.

### Build & Verify Locally (< 3 seconds, zero external C++ dependencies)
```bash
make
pip install -r requirements.txt
make test
```

### Repair a Single `.tifxyz` Surface (Streaming CT Directly From Anonymous AWS S3 — No Full Scroll Download!)
```bash
python3 cli/scroll_logismos_cli.py recto-snap \
  --mesh /path/to/PHerc0139_w025.tifxyz \
  --volume-prefix PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr \
  --out ./repaired_w025.tifxyz
```
*(Or pass `--ct-npy local_cube.npy --ct-meta local_cube.json` for offline local volumes.)*

### Seamless Multi-Tile Whole-Surface / Steep Crinkle-Tracking Refinement (`tile-snap`, Zero Full-Scroll Download!)
```bash
python3 cli/scroll_logismos_cli.py tile-snap \
  --mesh /path/to/PHerc0172_w062.tifxyz \
  --volume-prefix PHerc0172/volumes/20261206143101-7.910um-53keV-vctomo-pag80-masked.zarr \
  --row-range 519:539 --col-range 18:82 \
  --upsample 4 --search-vox 10.5 --delta-smooth 4 --crinkle --passes 2 \
  --out ./repaired_w062_5vox.tifxyz
```

### Audit Global Windings & Catch Duplicate Wraps Across a Multi-Wrap Bundle
```bash
python3 cli/scroll_logismos_cli.py winding-audit \
  --meshes PHerc0139_w045_9um PHerc0139_w046_9um PHerc0139_w047_9um \
  --out ./winding_report.json
```

### Run True Coupled $K \ge 2$ Non-Crossing Repair on Overlapping Wraps
```bash
python3 cli/scroll_logismos_cli.py coupled-repair \
  --meshes PHerc1447_w058_8um PHerc1447_w060_8um PHerc1447_w062_8um \
  --ct-npy PHerc1447_cube.npy --ct-meta PHerc1447_cube.json \
  --out ./coupled_k3_out
```

---

## 8. Nine Zero-Collision Upstream `ScrollPrize/villa` Surgical Patches

All nine patches apply cleanly to `ScrollPrize/villa` `HEAD` — both individually and combined simultaneously (`git apply --check` zero-conflict verified) — with zero CMake or dependency changes, zero CUDA regressions, and zero overlap with any open upstream PR:

### PR #1 (`ScrollPrize/villa#3167`) — VC3D `InpaintSurface.cpp` Correctness & Safety Fixes ([`upstream_pr/`](upstream_pr/))
- Live PR: https://github.com/ScrollPrize/villa/pull/3167 (independently verified & recommended for merge by `@villa-review`).
- [`fix_inpaint_surface.patch`](upstream_pr/fix_inpaint_surface.patch): `volume-cartographer/core/src/InpaintSurface.cpp` + `test_inpaint_surface.cpp`.
- [`test_pr_inpaint_surface.cpp`](upstream_pr/test_pr_inpaint_surface.cpp): Standalone C++17 regression suite verifying 0 origin singularities after `diffuseFill` on `radius=70` wide holes (`144 -> 0`), outer-padding exclusion, and per-axis spacing.
- [`PR_DESCRIPTION.md`](upstream_pr/PR_DESCRIPTION.md): Detailed write-up (`-49.3%` to `-83.9%` exact `DistLoss + StraightLoss` RMSE drop on our cutouts; `@villa-review` independently verified pooled real-Ceres RMSE `3.42 -> 1.88 vox` on `PHerc0139 w025` and `4.55 -> 4.11 vox` on `PHerc1447 w062` across 32 random windows/scroll, `25.5 -> 0.037 vox` on the anisotropic plane doctest, and `0.67 -> 0.00 vox` padding leak removal).
- Independent zero-network benchmark script: `python3 tests/benchmark_inpaint_exact.py` reproduces exact 1:1 `DistLoss + StraightLoss` comparisons locally.

### PR #2 (`ScrollPrize/villa#3168`) — `vc_reader` Bit-Packed SWAR `thinning::skeleton` ([`upstream_pr_2/`](upstream_pr_2/))
- Live PR: https://github.com/ScrollPrize/villa/pull/3168 (independently verified on Linux x86-64 GCC 15.2 & recommended for merge by `@villa-review`).
- [`perf_thinning_skeleton.patch`](upstream_pr_2/perf_thinning_skeleton.patch): Synced with live PR #3168 (includes `@villa-review`'s `memmove` guard for partially overlapping buffers, native regression assertion in `test_native_thinning.cpp`, and single-threaded call in `bench_reference_libraries.py`).
- **Measured on real synchrotron CT volumes (`PHerc0172`, `PHerc0139`, `PHerc1447`, AppleClang `-std=c++20 -O3`, bit-identical `memcmp == 0`)**:
  - `1×4096×4096` (`PHerc0172` smooth sheets, **1T**): **`6.4–6.7×` faster** (`124–176 ms -> 18.5–26.9 ms`), per-slice workspace RAM **`43.92 MB -> 2.16 MB` (`-95.1%`)**.
  - `128×512×512` 3D scroll volumes (`PHerc0172`, `PHerc0139`, `PHerc1447`, `StaticPool`): **`22.5–46.4×` faster** (`244–398 ms -> 7.7–11.7 ms`), per-slice workspace RAM **`-92.2%` to `-95.2%`**.
  - `@villa-review` independent Linux x86-64 GCC 15.2 verification: `4096²` 1T **`208.1 -> 30.3 ms` (`6.9×`)**, peak tracked heap **`96 -> 2.16 MiB`**, `128×512×512` **`353.3 -> 18.5 ms` (`19.1×` on 4 CPUs)**, 576 SSE2 + scalar & 504 overlap cases passing.
- [`test_skeleton_bitpacked.cpp`](upstream_pr_2/test_skeleton_bitpacked.cpp): Zero-dependency differential oracle verifying **1,536** exhaustive 3×3 patches, **906** adversarial cases (up to `8192` wide, multi-slice, in-place aliasing), and all upstream `test_native_thinning.cpp` contracts — **0 warnings** (`-std=c++20`/`-std=c++23 -Wall -Wextra -Werror -Wpedantic -Wconversion`) and **0 errors under ASan + UBSan** (`-fno-sanitize-recover=all`).
- [`PR_DESCRIPTION.md`](upstream_pr_2/PR_DESCRIPTION.md): Detailed upstream PR write-up.

### PR #3 (`ScrollPrize/villa#3169`) — `vc_reader` Pure-1T Directional & Radial Blurs ([`upstream_pr_3/`](upstream_pr_3/))
- Live PR: https://github.com/ScrollPrize/villa/pull/3169 (independently verified on Linux x86-64 Clang 21.1 / GCC 15.2 & recommended for merge by `@villa-review`).
- [`perf_directional_blurs.patch`](upstream_pr_3/perf_directional_blurs.patch): Header-only CPU fast paths for `vc_reader/src/cpp/transforms/cpu/{oriented_blur.hpp,motion_blur.hpp,zoom_blur.hpp}` (zero internal worker pool inside `transforms/cpu/`, CUDA-shared kernels untouched, `VCR_TARGET_CLONES` AVX2 ready).
- **Measured on real synchrotron CT volumes (`PHerc0172`, `PHerc0139`, `PHerc1447`, pure `1T`, byte-identical `memcmp == 0` under default Clang/GCC & `-ffp-contract=off`; within `<= 4 ULP` under GCC `-march=x86-64-v3` FMA contraction)**:
  - `OrientedBlur(2.0, 1.0)`: **`13.7–20.0×` faster 1T** (`128×192×192`: `887–1,100 ms -> 52.9–55.0 ms`; `64×256×256`: `916 -> 46.8 ms`; 2D `512×512`: `14.6×`).
  - `MotionBlur(len=12, s=11)`: **`14.7–18.6×` faster 1T** (`128×192×192`: `392–433 ms -> 23.4–26.7 ms`; `64×256×256`: `401 -> 21.5 ms`; 2D `512×512`: `15.4×`).
  - `ZoomBlur(str=0.25, s=11)`: **`6.1–8.0×` faster 1T** in 3D (`4.5×` in 2D `512×512`), including exact bit-parity for non-dyadic centers (`{0.3, 0.7, 0.13}`).
  - `@villa-review` independent Linux x86-64 Clang 21.1 verification (`128³`, 1T, byte-identical): `OrientedBlur` **`13.6×`** (`529.6 -> 39.1 ms`), `MotionBlur` **`18.5×`** (`380.7 -> 20.6 ms`), `ZoomBlur` **`11.0×`** (`452.1 -> 41.0 ms`).
- [`test_pr3_directional_blurs.cpp`](upstream_pr_3/test_pr3_directional_blurs.cpp): **1,316 / 1,316** adversarial 2D/3D oracle cases passing (`memcmp == 0`) under `-std=c++20 -O3`, `-ffp-contract=off`, `-std=c++23 -Wall -Wextra -Werror -Wpedantic -Wshadow`, and **ASan + UBSan** (`-fno-sanitize-recover=all`), **0 `-Wconversion` warnings** on added code.
- [`PR_DESCRIPTION.md`](upstream_pr_3/PR_DESCRIPTION.md): Detailed upstream PR write-up.

### PR #4 (Fork Branch Ready) — `vc_reader` Pure-1T 2D/3D `Affine` & `Elastic` Spatial Resampling ([`upstream_pr_4/`](upstream_pr_4/))
- Fork branch ready to open: https://github.com/ScrollPrize/villa/compare/main...bianhai-111:villa:perf/vc-reader-spatial-resample
- [`perf_spatial_resample.patch`](upstream_pr_4/perf_spatial_resample.patch): Single-file patch for `vc_reader/src/cpp/transforms/cpu/spatial.hpp` (compile-time `<Border, Nearest, HasField, DisplacedId>` dispatch, stack-hoisted affine/grid registers, upfront finiteness & lazy checked-fill validation, affine row-level OOB skip + interior interval kernels, and dedicated 2D/3D `Elastic` & multi-channel `C=3` fast paths).
- **Measured on real synchrotron CT volumes (`PHerc0172`, `PHerc0139`, `PHerc1447`, pure `1T`, byte-identical `memcmp == 0` under default Clang & `-ffp-contract=off`)**:
  - 3D `Affine` (`128×128×128` / `128×192×192` / `64×256×256`): **`2.1–2.7×`** on `float32` CT images, **`2.8–4.2×`** on `uint8` `C=1` labels, **`1.6–2.3×`** on `C=3` triplet segmentation stacks.
  - 3D `Elastic` (`border=true`): **`1.8–2.1×`** on `float32` CT images, **`2.4–2.7×`** on `uint8` `C=1` labels, **`2.0–2.4×`** on `C=3` triplet labels.
  - 2D `512×512`: **`2.6–5.5×`** on `Affine`, **`1.8–2.5×`** on `Elastic` (`C=1` and `C=3`).
- [`test_pr4_spatial_resample.cpp`](upstream_pr_4/test_pr4_spatial_resample.cpp): **1,377 / 1,377** adversarial 2D/3D cases passing (`memcmp == 0`) under `-std=c++20 -O3`, `-ffp-contract=off`, `-std=c++23 -Wall -Wextra -Werror -Wpedantic -Wshadow`, and **ASan + UBSan** (`-fno-sanitize-recover=all`), **0 `-Wconversion` warnings** on added code.
- [`PR_DESCRIPTION.md`](upstream_pr_4/PR_DESCRIPTION.md): Ready-to-review upstream PR write-up.

### PR #5 (Fork Branch Ready) — `vc_reader` Mixed-Radix Stockham R2C/C2R Pruned 3D FFT (`FDA` & `GibbsRinging`) ([`upstream_pr_5/`](upstream_pr_5/))
- Fork branch ready to open: https://github.com/ScrollPrize/villa/compare/main...bianhai-111:villa:perf/vc-reader-fast-fft
- [`perf_fast_fft.patch`](upstream_pr_5/perf_fast_fft.patch): Replaces CPU Bluestein-only `fft_volume` in `vc_reader/src/cpp/transforms/{shared/fourier.hpp,cpu/gibbs_ringing.hpp,cpu/fourier_domain_adaptation.hpp}` with mixed-radix (`4/2/3/5`) Stockham auto-sort FFT, L1-tiled batched multi-column execution (`kTileCols = 32`, `VCR_TARGET_CLONES`), `2-for-1` R2C/C2R along X, separable low-frequency box pruning, linear `FDA` residual (`fraction < 1.0`), and zero-alloc Bluestein fallback for prime factors `> 5` (CUDA `cuFFT` helpers `ComplexT`/`low_frequency`/`adapt_amplitude` untouched).
- **Measured on real synchrotron CT volumes (`PHerc0172`, `PHerc0139`, `PHerc1447`, pure `1T`, median of repeats, `max_diff <= 1.61e-6` `float32`)**:
  - `FDA(blend=1.0, fraction=0.1)`: **`61.3–77.0×`** faster (`128³`: `517.4 -> 8.11 ms` = `63.8×`; `128×192×192`: `1,503–1,576 -> 19.5–22.0 ms` = `71.7–77.0×`; `64×256×256`: `1,132 -> 18.5 ms` = `61.3×`; 2D `512×512`: `48.0×`).
  - `GibbsRinging(cutoff=0.5 / 0.7)`: **`28.8–51.3×`** faster in 3D (`1,091 -> 21.3 ms` on `128×192×192`), **`15.3×`** in 2D `512×512`.
  - Full-spectrum `FDA(fraction=1.0)` (zero pruning): **`13.7–29.4×`** faster; prime `67×67×67` Bluestein fallback: **`9.6–11.1×`** faster.
- [`test_pr5_fast_fft.cpp`](upstream_pr_5/test_pr5_fast_fft.cpp): **701 / 701** adversarial 2D/3D/prime/named-ref/NaN/Inf/C2C oracle cases passing (`worst_f32 = 1.19e-6`, `worst_f64 = 1.11e-14`) under `-O3`, `-ffp-contract=off`, **ASan + UBSan** (`-fno-sanitize-recover=all`), and **0 C++23 warnings** on `fourier.hpp` & added lines.
- [`PR_DESCRIPTION.md`](upstream_pr_5/PR_DESCRIPTION.md): Ready-to-review upstream PR write-up.

### PR #6 (Fork Branch Ready) — `vc_reader` Pure-1T 0-ULP `MedianFilter` + Fix `median3_rows` Heap OOB Read ([`upstream_pr_6/`](upstream_pr_6/))
- Fork branch ready to open: https://github.com/ScrollPrize/villa/compare/main...bianhai-111:villa:perf/vc-reader-fast-median
- [`perf_median_filter.patch`](upstream_pr_6/perf_median_filter.patch): Touches `vc_reader/src/cpp/transforms/{shared/median.hpp,cpu/intensity.hpp,cpu/palette.hpp}` (leaves `column_network`/`plane_network` intact for `cuda/median_filter.cu`).
- **Fixes real upstream ASan heap-buffer-overflow**: Upstream `median.hpp:189` (`median3_rows`) unconditionally reads `ix[(x + 1) * 3 + dx]` past the end of `ix` whenever `nx % lanes == 1` (`nx = 1, 33, 65, 129, 257`), aborting under AddressSanitizer. Replacing `median3_rows` with `median27_volume` eliminates this OOB read (`318 / 318` ASan+UBSan PASS including `nx = 1, 33, 65, 129`).
- **Measured on real synchrotron CT volumes (`PHerc0172`, `PHerc0139`, pure `1T`, 0-ULP bit-identical `memcmp == 0`)**:
  - 3D `k = 3` (separable 3-stage 66-compare `median27_volume` + direct 3D `float32` path): **`9.2–15.6×`** on `uint8` (`72.4 -> 4.65 ms`, `184.6 -> 20.1 ms`), **`3.8–7.0×`** on `float32-pal`, **`5.6–9.6×`** on continuous `float32`.
  - Continuous `float32` `k = 5, 7` (exact 256-quantile bucketing + lazy 16+16 Perreault–Hébert + L1 column-pruned slabs): **`8.7–13.4×`** on `k = 5` (`3,325 -> 249 ms`, `5,434 -> 628 ms`), **`10.9–14.2×`** on `k = 7` (`7,838 -> 554 ms`, `17,137 -> 1,577 ms`), **`1.9–4.2×`** in 2D `512×512`.
  - Large-kernel `uint8` `k = 9` (lazy Perreault–Hébert): **`1.4–3.5×`** (`633.8 -> 182.1 ms`); small-kernel `uint8/palette k = 5, 7` keeps upstream's `1 KB` L1 incremental histogram (zero regression).
- [`test_pr6_median_filter.cpp`](upstream_pr_6/test_pr6_median_filter.cpp): **796 / 796** adversarial 2D/3D cases passing (`0-ULP memcmp == 0`) under `-O3` and `-ffp-contract=off`, **318 / 318** ASan + UBSan PASS (`test_opt_san.cpp`), and **0 C++23 warnings** in `median.hpp` & `palette.hpp`.
- [`PR_DESCRIPTION.md`](upstream_pr_6/PR_DESCRIPTION.md): Ready-to-review upstream PR write-up.

### PR #7 (Fork Branch Ready) — `lasagna`: Fix `#3069` `uint8` `~mask` Saturating External EDT ([`upstream_pr_7/`](upstream_pr_7/))
- Fork branch ready to open: https://github.com/ScrollPrize/villa/compare/main...bianhai-111:villa:fix/lasagna-pred-dt-uint8-mask
- [`fix_lasagna_pred_dt_uint8_mask.patch`](upstream_pr_7/fix_lasagna_pred_dt_uint8_mask.patch): Fixes `ScrollPrize/villa#3069` in `lasagna/preprocess_cos_omezarr.py` where `uint8` bitwise `~m_gpu` mapped `0 -> 255` and `1 -> 254` (all nonzero), freezing external EDT at constant `80` across `96.9%` of voxels; stores shared-memory mask as `bool_` and adds CPU regression test `PredDtSlabEncodingTests` (`0.58 s`, bit-exact vs 2D reference).
- [`PR_DRAFT.md`](upstream_pr_7/PR_DRAFT.md): Ready-to-review upstream PR write-up.

### PR #8 (Fork Branch Ready) — `spiral-fitting`: Fix `#3174` Track Exclusion Gap Bridging & Stale Arclengths ([`upstream_pr_8/`](upstream_pr_8/))
- Fork branch ready to open: https://github.com/ScrollPrize/villa/compare/main...bianhai-111:villa:fix/spiral-fitting-track-exclusion-split
- [`fix_spiral_fitting_track_exclusion_split.patch`](upstream_pr_8/fix_spiral_fitting_track_exclusion_split.patch): Fixes `ScrollPrize/villa#3174` in `spiral-fitting/{tracks.py,track_graph.py}` where `track_exclusion_radius > 0` silently stitched disconnected prefixes/suffixes across excluded anchor spheres, kept orphan 2-point chords, and retained pre-clip arclengths; replaces with $O(N)$ vectorized contiguous-run splitting, CSR crossing remapping, and `TrackExclusionSplittingTests` (`0.08 s`).
- [`PR_DRAFT.md`](upstream_pr_8/PR_DRAFT.md): Ready-to-review upstream PR write-up.

### PR #9 (Fork Branch Ready) — `vc_reader`: `3–59×` Pure-1T Bit-Exact `Defocus` via Z-Folded 1D/2D SAT ([`upstream_pr_9/`](upstream_pr_9/))
- Fork branch ready to open: https://github.com/ScrollPrize/villa/compare/main...bianhai-111:villa:perf/vc-reader-fast-defocus
- [`perf_vc_reader_fast_defocus.patch`](upstream_pr_9/perf_vc_reader_fast_defocus.patch): Single-file patch for `vc_reader/src/cpp/transforms/cpu/defocus.hpp` (GPU `VCR_HD` `DefocusKernel` untouched) using Z-symmetry folding + hybrid L2-resident 1D/2D SAT with strict `NaN`/`Inf` row fallback — **`3.1–59.7×`** on 3D `128³` CT `float32` (`r=12.0`: `4.7–5.6 s -> 94–110 ms`) and **`3.2–43.0×`** on 2D `512²` (`max_rel = 0.00e+00`, `190/190` correctness + `168/168` ASan/UBSan clean, C++23 `-Werror` zero warnings).
- [`test_pr9_defocus.cpp`](upstream_pr_9/test_pr9_defocus.cpp) & [`PR_DRAFT.md`](upstream_pr_9/PR_DRAFT.md): Differential oracle + ASan/UBSan harness and upstream PR write-up.

---

## 9. Honest Limitations & Scope

- **Monotonic branch requirement for `coupled-repair`**: Aligning $K \ge 2$ independent `.tifxyz` meshes onto a shared $(u, v)$ column grid currently auto-crops to the longest monotonic overlap span (normal cosine `> 0.65`) to avoid 180° hairpin cross-talk. Full-spiral multi-sheet parameterization across multiple hairpins requires partitioning at fold lines first.
- **Natural papyrus cracks / delaminations**: When a physical sheet has a genuine dark void/crack in the CT volume (`cal_s1`), CT-guided snapping cannot invent papyrus density where none exists; geometric smoothness anchors hold the surface steady without hallucination.
- **Tight pinch crinkle tips (`< 8 vox` inter-wrap spacing)**: On extreme `±10 vox` crinkle folds, single-surface `tile-snap --upsample 4 --crinkle --passes 2` (`19,481` vertices) records `497 / 9,840` moved vertices (`5.05%` of moved, `2.55%` of all vertices) whose straight `p0 -> p1` chord dips below the raw air threshold — primarily where off-sheet air-void vertices pull across a crinkle trough back onto the same crinkled sheet (visually audited in [Figure 10](assets/10_PHerc0172_4x_crinkle_forensic_xy_ct.png)); for colliding or `< 8 vox` pinched adjacent sheets, use `coupled-repair` for hard non-crossing separation.
- **Zero ink synthesis**: `ScrollLOGISMOS` strictly optimizes 3D surface geometry (`x.tif`, `y.tif`, `z.tif`). Improved ink visibility comes solely from snapping the sampling surface onto the true physical papyrus recto and reducing depth wobble.
