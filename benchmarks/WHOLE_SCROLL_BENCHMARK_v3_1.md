# ScrollLOGISMOS v3.1 — Production Multi-Column Recovery Benchmark (5 Never-Seen Scrolls, 30.86M Pixels)

- **Scale**: **`30,856,000` unwrapped pixels (`30.86M px`)** across **5 never-seen Herculaneum scrolls** (`4× 1900×3440` + `1× 1900×2480` multi-column production strips).
- **Zero Leakage**: **`5/5` scrolls never seen by Reader V5**; **`4/5` scrolls never seen by Reader V4 or V5** (`PHerc0306B`, `PHerc1447`, `PHerc0343`, `PHerc0800`; `PHerc0172` 53 keV never seen by V5).
- **Method & Evaluation**: Surface geometry refined strictly with pure-physics C++17 `ScrollLOGISMOS` (`0` ML weights, `0` training labels, `0` ink synthesis); downstream evaluation performed with frozen MIT `Reader V4` and **4-pass TTA frozen `Reader V5`** on `NVIDIA A100-SXM4-40GB`.

## Aggregate Production Metrics (`N = 5` Never-Seen Scrolls, `30.86M` Pixels)

| Metric | Official `.tifxyz` (Mean) | **ScrollLOGISMOS v3.1 (Mean)** | Mean Change (Pooled / Per-Scroll) | Win Rate |
|---|---:|---:|---:|---:|
| **Physical CT Two-Sided Contrast (`z=0`)** | `21.34` | **`37.86`** | **`+77.5%`** (`+76.5%`) | **`5/5`** |
| **CT 1-Voxel Recto Lock (`%`)** | `16.55%` | **`32.85%`** | **`+98.5%`** (`+97.9%`) | **`5/5`** |
| **Thin 3-Slice Signal Capture (`%`)** | `29.46%` | **`48.40%`** | **`+64.3%`** (`+64.0%`) | **`5/5`** |
| **CT Air-Void Drop (`%`)** | `24.45%` | **`15.95%`** | **`-34.8%`** (`-40.2%`) | `4/5` *(flat on 0800 border)* |
| **Frozen Reader V5 4-Pass TTA `|dz|` (`vox`)** | `1.403` | **`0.466`** | **`-66.8%`** (`-65.3%`) | **`5/5`** |
| **Reader V5 In-Focus Surface (`|dz| <= 1.0 vox`)** | `45.88%` | **`92.55%`** | **`+101.7%`** (`+111.3%`) | **`5/5`** |
| **Reader V5 Severe Drift (`|dz| > 2.0 vox`)** | `26.46%` | **`0.27%`** | **`-99.0%`** (`-99.0%`) | **`5/5`** |
| **Frozen Reader V5 4-Pass TTA Ink SNR (`p99.5/MAD`)** | `24.32` | **`28.87`** | **`+18.7%`** (`+20.4%`) | **`5/5`** |

## Per-Scroll Production Breakdown (`30,856,000` Pixels Total)

| Scroll | Unseen Status | Size (px) | CT Contrast (`z=0`) | AirVoid% | Lock@1v% | V5 4-pass `|dz|` | Severe `>2v` Drift | V5 4-pass Ink SNR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0306B_w074` | NEVER-SEEN V4 & V5 (First Letters Scroll) | `1900×3440` | `26.46 → 45.02` (**+70.1%**) | `21.05% → 6.38%` | `20.48% → 37.46%` | `1.303 → 0.388` (**-70.2%**) | `21.85% → 0.00%` | `25.31 → 29.24` (**+15.5%**) |
| `PHerc0172_w074_53keV` | NEVER-SEEN V5 (Scroll 5 53 keV) | `1900×3440` | `28.18 → 51.41` (**+82.5%**) | `25.59% → 11.76%` | `16.66% → 34.85%` | `1.770 → 0.493` (**-72.2%**) | `39.71% → 0.65%` | `7.10 → 9.09` (**+28.0%**) |
| `PHerc1447_w058` | NEVER-SEEN V4 & V5 (116 keV) | `1900×3440` | `26.47 → 48.91` (**+84.8%**) | `18.07% → 4.07%` | `20.65% → 44.91%` | `1.683 → 0.484` (**-71.2%**) | `34.81% → 0.08%` | `14.05 → 17.62` (**+25.4%**) |
| `PHerc0343_w047` | NEVER-SEEN V4 & V5 (116 keV) | `1900×3440` | `15.84 → 26.97` (**+70.2%**) | `20.54% → 20.52%` | `14.21% → 25.50%` | `1.336 → 0.530` (**-60.4%**) | `24.58% → 0.57%` | `31.70 → 34.90` (**+10.1%**) |
| `PHerc0800_auto` | NEVER-SEEN V4 & V5 (116 keV) | `1900×2480` | `9.72 → 17.01` (**+74.9%**) | `36.99% → 37.03%` | `10.75% → 21.54%` | `0.921 → 0.434` (**-52.8%**) | `11.34% → 0.07%` | `43.43 → 53.49` (**+23.2%**) |

### Methodological Note on Background Noise Reduction vs Raw `>0.5` Area
- Across all 5 multi-column strips (`5/5`), **V5 4-pass TTA Ink SNR (`p99.5 / MAD`) rises `+10.1%` to `+28.0%`** while raw `>0.5` fraction slightly tightens (e.g., `PHerc0172`: `22.11% → 17.49%`; `PHerc1447`: `11.83% → 8.74%`).
- Visual inspection of the before/after strips confirms why: on the unrefined official meshes, `11.3%–39.7%` of the surface sits `>2.0` voxels off-sheet, producing broad dark false-positive halos in air voids that inflate background MAD; locking the surface onto the physical papyrus recto (`>2v` drift `26.46% → 0.27%`, `-99.0%`) clears off-sheet clutter while preserving peak Greek stroke contrast (`p99.5 ≈ 0.82–0.83`).
- On `PHerc0343` and `PHerc0800`, `AirVoid%` remains near-constant because those bounding windows include genuine exterior mask margins outside the irregular papyrus boundary (visible as solid black corners in the panels), whereas on the papyrus interior `CT Contrast` still jumps **`+70.2%`** and **`+74.9%`** and `Lock@1v` nearly doubles.
