# RectoLock-Open v1.0 (`ScrollLOGISMOS v4.0`) — Open Refined Surface Corpus & Controlled A/B 3D Surface-Detection Proof

Directly addressing Vesuvius Challenge Open Problems **Callout #1** (*"Create datasets with labels better localized on the papyrus' recto"*) and **Callout #5** (*"The next major gains in unrolling may come from better labels rather than simply larger models"*), `RectoLock-Open v1.0` delivers:
1. **Ready-to-Use Open Refined `.tifxyz` Surface Pack (`16` multi-column segments across `11` scrolls, `59.72M` pixels, `16/16` `3DINK_PRIZE_ALLOWED=True`)** downloadable directly from GitHub Releases — zero C++ compilation required for VC3D annotators or ML researchers.
2. **Zero-Circularity Controlled A/B 3D Surface Detection Proof** — training two identical 3D Residual U-Nets (`RectoNet3D`, `5.2M` params, identical seed `42`, identical `308` CT cubes from `6` train scrolls, identical `±5.5 vox` single-sheet supervision corridor) on **Official `.tifxyz` labels (`Model A`)** vs **`ScrollLOGISMOS`-refined labels (`Model B`)**, and scoring BOTH against **120 independent `Qualzz20/ATLAS-15k` expert recto patches across 6 strictly never-seen scrolls** (including three 0-segment 2027 Grand Prize scrolls: `PHerc0125`, `PHerc1218`, `PHerc1545`)!
3. **Zero-Shot Synergy on `Qualzz20/ATLAS-15k` (`28/28` unanimous wins)** across all 6 unseen scrolls.

---

## 1. Controlled A/B 3D Surface-Detection Proof on 120 Independent `Qualzz20/ATLAS-15k` Patches (`6` Strictly Unseen Scrolls)

- **Zero Leakage & Zero Circularity**: Neither `Model A` nor `Model B` ever saw `ATLAS-15k` or any of the 6 test scrolls (`PHerc0125`, `PHerc0306B`, `PHerc0800`, `PHerc1218`, `PHerc1447`, `PHerc1545`). Training split = 6 disjoint scrolls (`PHerc0009B`, `PHerc0139`, `PHerc0343P`, `PHerc0814`, `PHerc0841`, `PHerc0211`; `308` paired `96³` CT cubes; 1-vox Official-vs-RectoLock training mask IoU = `0.118`).
- **Both trained checkpoints (`rectonet3d_ModelA_Official.pt`, `rectonet3d_ModelB_RectoLock.pt`) are released openly on GitHub Releases (`v4.0.0`)**.

| Metric (`N = 120` Independent `ATLAS-15k` Patches, `6` Unseen Scrolls) | Model A (Official `.tifxyz` Labels) | **Model B (`RectoLock` Labels)** | Relative Change | Patch Win Rate | Scroll Win Rate | Exact Wilcoxon `p` |
|---|---:|---:|---:|---:|---:|---:|
| **Mean Normal-Crest Error `|dz|` vs `ATLAS-15k` (`vox`)** | `2.110` | **`1.661`** | **`-21.3%`** | **`106/120`** | **`6/6`** | `< 1e-15` |
| **Recto Lock Rate (`<= 1.0 vox` of `ATLAS-15k` GT)** | `43.94%` | **`55.18%`** | **`+25.6%`** | **`97/120`** | **`6/6`** | `9.10e-14` |
| **Severe Off-Sheet Drift (`> 2.0 vox` from GT)** | `37.89%` | **`27.00%`** | **`-28.7%`** | **`103/120`** | **`6/6`** | `< 1e-15` |
| **Surface F1 @ `1.0 vox` (Single-Sheet Corridor)** | `0.5220` | **`0.6137`** | **`+17.6%`** | **`112/120`** | **`6/6`** | `< 1e-15` |
| **Predicted Recto Crest Sharpness (`On-Recto - Flank`)** | `0.0614` | **`0.3034`** | **`+393.9%` (`4.94×`)** | **`119/120`** | **`6/6`** | `< 1e-15` |

### Per-Scroll Breakdown Across All 6 Strictly Never-Seen Test Scrolls (`6/6` Unanimous Wins on Every Metric)

| Unseen Test Scroll (`N = 20` `ATLAS-15k` Patches Each) | GP-2027 Status | Crest Error `|dz|` (A → B) | Recto Lock `<=1v` (A → B) | Surface F1 @ 1v (A → B) | Crest Sharpness (A → B) |
|---|---|---:|---:|---:|---:|
| **`PHerc0125`** | GP-2027 (0 official segs) | `2.205 → 2.002` (**-9.2%**) | `41.9% → 47.0%` (**+5.2 pp**) | `0.511 → 0.559` (**+9.5%**) | `0.051 → 0.188` (**3.69×**) |
| **`PHerc0306B`** | First Letters Scroll | `2.139 → 1.685` (**-21.2%**) | `42.6% → 52.8%` (**+10.2 pp**) | `0.511 → 0.599` (**+17.3%**) | `0.063 → 0.316` (**5.04×**) |
| **`PHerc0800`** | GP-2027 | `2.188 → 1.520` (**-30.5%**) | `40.5% → 58.3%` (**+17.9 pp**) | `0.521 → 0.646` (**+24.0%**) | `0.053 → 0.343` (**6.44×**) |
| **`PHerc1218`** | GP-2027 (0 official segs) | `2.281 → 1.796` (**-21.3%**) | `38.5% → 50.0%` (**+11.5 pp**) | `0.498 → 0.580` (**+16.4%**) | `0.045 → 0.246` (**5.41×**) |
| **`PHerc1447`** | GP-2027 | `1.815 → 1.395` (**-23.1%**) | `52.9% → 64.2%` (**+11.3 pp**) | `0.561 → 0.663` (**+18.0%**) | `0.086 → 0.410` (**4.75×**) |
| **`PHerc1545`** | GP-2027 (0 official segs) | `2.032 → 1.567` (**-22.9%**) | `47.3% → 58.7%` (**+11.4 pp**) | `0.530 → 0.636` (**+19.9%**) | `0.070 → 0.318` (**4.54×**) |

---

## 2. `RectoLock-Open v1.0` Ready-to-Use Surface Corpus (`16` Segments Across `11` Scrolls, `59.72M` Pixels)

- **Unanimous Physical & Neural AutoFocus Verification**: CT Contrast **`16/16`** (`26.59 → 45.88`, **`+72.6%`**, `p=3.05e-05`), Frozen V5 4-pass TTA `|dz|` **`16/16`** (`1.401 → 0.534`, **`-61.9%`**, `p=3.05e-05`), Severe `>2v` Drift **`16/16`** (**`26.25% → 0.73%` (`-97.2%`)**, `p=3.05e-05`), V5 4-pass TTA Ink SNR **`14/16`** (`23.83 → 26.52`, **`+11.3%`**, `p=0.00168`).
- **`16/16` segments verified `3DINK_PRIZE_ALLOWED=True`** (all coordinates outside reserved GP-2027 z-thirds).

| Segment | Split | Unwrapped Size | CT Contrast | V5 4-Pass `|dz|` | Severe `>2v` Drift | V5 4-Pass SNR | `3DINK_ALLOWED` |
|---|---|---:|---:|---:|---:|---:|:---:|
| `PHerc0009B_20250510172639` | `train` | `1260×2060` | `16.3 → 27.1` | `2.019 → 1.008` (**-50.1%**) | `47.36% → 8.37%` | `34.7 → 34.4` | `True` |
| `PHerc0009B_20250510172804` | `train` | `1260×2060` | `19.0 → 35.7` | `1.914 → 0.834` (**-56.5%**) | `43.60% → 0.54%` | `32.3 → 33.2` | `True` |
| `PHerc0139_w025` | `train` | `1291×2111` | `38.6 → 62.7` | `0.848 → 0.532` (**-37.2%**) | `6.57% → 0.00%` | `9.8 → 10.3` | `True` |
| `PHerc0139_w026` | `train` | `1291×2111` | `34.2 → 65.4` | `1.378 → 0.328` (**-76.2%**) | `25.55% → 0.00%` | `40.7 → 37.4` | `True` |
| `PHerc0139_w027` | `train` | `1291×2111` | `36.1 → 62.9` | `1.149 → 0.463` (**-59.7%**) | `18.37% → 0.00%` | `4.2 → 5.4` | `True` |
| `PHerc0343P_20250511003658` | `train` | `1260×2000` | `22.5 → 37.3` | `1.459 → 0.777` (**-46.7%**) | `29.53% → 1.06%` | `30.1 → 33.0` | `True` |
| `PHerc0343P_20250902170435` | `train` | `1260×2060` | `19.7 → 33.7` | `1.365 → 0.430` (**-68.5%**) | `24.17% → 0.00%` | `19.1 → 22.0` | `True` |
| `PHerc0814_20250925161630` | `train` | `1260×2060` | `34.9 → 64.7` | `1.225 → 0.374` (**-69.4%**) | `20.49% → 0.00%` | `17.7 → 24.4` | `True` |
| `PHerc0814_20250925182632` | `train` | `1260×2060` | `41.8 → 67.4` | `1.084 → 0.488` (**-55.0%**) | `13.77% → 0.09%` | `19.7 → 24.0` | `True` |
| `PHerc0841_w00` | `train` | `1260×2060` | `32.8 → 53.9` | `1.584 → 0.437` (**-72.4%**) | `33.41% → 0.22%` | `35.5 → 36.0` | `True` |
| `PHerc0211_crop1711` | `train` | `1260×2060` | `22.8 → 33.8` | `1.381 → 0.547` (**-60.4%**) | `24.88% → 0.01%` | `16.0 → 19.9` | `True` |
| `PHerc0306B_w074` | `test` | `1900×3440` | `26.5 → 45.0` | `1.303 → 0.388` (**-70.2%**) | `21.85% → 0.00%` | `25.3 → 29.2` | `True` |
| `PHerc0172_w074` | `test` | `1900×3440` | `28.2 → 51.4` | `1.770 → 0.493` (**-72.2%**) | `39.71% → 0.65%` | `7.1 → 9.1` | `True` |
| `PHerc1447_w058` | `test` | `1900×3440` | `26.5 → 48.9` | `1.683 → 0.484` (**-71.2%**) | `34.81% → 0.08%` | `14.1 → 17.6` | `True` |
| `PHerc0343_w047` | `test` | `1900×3440` | `15.8 → 27.0` | `1.336 → 0.530` (**-60.4%**) | `24.58% → 0.57%` | `31.7 → 34.9` | `True` |
| `PHerc0800_auto` | `test` | `1900×2480` | `9.7 → 17.0` | `0.921 → 0.434` (**-52.8%**) | `11.34% → 0.07%` | `43.4 → 53.5` | `True` |

---

## 3. Zero-Shot Sub-Voxel Polish Synergy on `Qualzz20/ATLAS-15k` (`28/28` Unanimous Wins)

Applying pure-physics `ScrollLOGISMOS` (`--search-vox 4.0 --crinkle`) directly to `28` `ATLAS-15k` patches across 6 unseen scrolls (including 0-segment GP-2027 `PHerc0125`, `PHerc1218`, `PHerc1545`) delivers **`28/28` unanimous CT Contrast wins (`19.35 → 26.56`, `+37.3%`, `p=7.45e-09`)** and **`28/28` unanimous 1-vox Recto Lock wins (`43.50% → 57.34%`, `+31.8%`, `p=3.79e-06`)** with a gentle **`0.500` vox median 3D shift (`max = 1.000 vox`, zero wrap jumps)**.
