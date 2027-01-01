# ScrollLOGISMOS v3.0 — 10-Scroll Strictly Zero-Leakage Held-Out Benchmark

- **Total Independent Scrolls**: `N = 10` (`100%` absent from `reader-v4.pth`'s 99-surface training set; **`6/10` scrolls 0/99 never seen by Reader V4**, **`7/10` scrolls never seen by Reader V5**).
- **Compute & Leakage**: Pure-physics C++17 (`0` ML weights, `0` training labels, `$0.00` GPU, `0.42–0.79 s` CPU per surface).

## Headline Statistical Verification (`N = 10`, Exact Wilcoxon Signed-Rank Test)

| Metric | Official `.tifxyz` (Mean) | **ScrollLOGISMOS (Mean)** | Mean Change | Win Rate | Wilcoxon `p` (2-sided) |
|---|---:|---:|---:|---:|---:|
| **CT Two-Sided Contrast (`z=0`)** | `33.378` | **`63.631`** | **`+97.92%`** | **`10/10`** | `0.001953` |
| **CT Air-Void Drop (`%`)** | `15.127%` | **`4.105%`** | **`-75.65%`** | **`10/10`** | `0.001953` |
| **CT 1-Voxel Recto Lock (`%`)** | `24.811%` | **`48.998%`** | **`+97.98%`** | **`10/10`** | `0.001953` |
| **Thin 3-Slice Signal Capture (`%`)** | `47.166%` | **`71.579%`** | **`+52.55%`** | **`10/10`** | `0.001953` |
| **Frozen Reader V5 AutoFocus `|dz|` (`vox`)** | `1.248` | **`0.527`** | **`-56.83%`** | **`10/10`** | `0.001953` |
| **Reader V5 In-Focus (`|dz| <= 1.0 vox`)** | `47.523%` | **`88.442%`** | **`+88.93%`** | **`10/10`** | `0.001953` |
| **Reader V5 Severe Drift (`|dz| > 2.0 vox`)** | `19.621%` | **`1.094%`** | **`-95.21%`** | **`10/10`** | `0.001953` |
| **Frozen Reader V5 Ink SNR (`p99.5/MAD`)** | `6.119` | **`7.041`** | **`+29.79%`** | `7/10` | `0.263672` |

## Per-Scroll Breakdown (`10/10` Unanimous CT & Neural AutoFocus Wins)

| Scroll | Unseen Status | CT Contrast | AirVoid% | Lock@1v% | V5 `|dz|` (vox) | `|dz|` Drop | `>2v` Drift | V5 Ink SNR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0841` | Never-Seen V4&V5 | `26.7 → 50.9` | `19.1 → 9.2` | `20.5 → 34.1` | `1.48 → 0.55` | **`-63.0%`** | `27.6% → 1.0%` | `9.55 → 6.83` |
| `PHerc0306B` | Never-Seen V4&V5 | `31.2 → 59.5` | `14.7 → 3.1` | `21.1 → 43.3` | `0.99 → 0.57` | **`-42.0%`** | `7.9% → 1.0%` | `2.51 → 3.52` |
| `PHerc0139` | Held-Out Wrap | `48.4 → 84.6` | `16.3 → 1.5` | `36.6 → 68.5` | `1.23 → 0.20` | **`-83.8%`** | `17.6% → 0.0%` | `15.55 → 13.13` |
| `PHerc1447` | Never-Seen V4&V5 | `27.5 → 66.4` | `12.8 → 0.6` | `25.0 → 60.2` | `1.16 → 0.42` | **`-63.5%`** | `16.4% → 0.0%` | `3.18 → 4.91` |
| `PHerc0343` | Never-Seen V4&V5 | `22.9 → 48.2` | `19.1 → 6.4` | `24.7 → 44.9` | `1.18 → 0.43` | **`-63.4%`** | `16.1% → 0.0%` | `3.42 → 5.23` |
| `PHerc0211` | Never-Seen V4&V5 | `48.3 → 74.5` | `3.7 → 0.2` | `29.8 → 55.6` | `0.94 → 0.53` | **`-43.9%`** | `10.6% → 0.0%` | `6.16 → 8.94` |
| `PHerc0800` | Never-Seen V4&V5 | `16.9 → 36.0` | `17.4 → 6.1` | `19.3 → 35.9` | `1.37 → 0.48` | **`-64.8%`** | `22.4% → 1.4%` | `6.37 → 5.21` |
| `PHerc0172` | Never-Seen V5 | `26.4 → 67.8` | `19.8 → 5.1` | `20.3 → 45.6` | `1.65 → 0.42` | **`-74.3%`** | `36.4% → 0.4%` | `4.35 → 6.84` |
| `PHerc0814` | Held-Out Wrap | `51.0 → 88.4` | `13.3 → 2.8` | `26.5 → 52.4` | `1.03 → 0.58` | **`-43.6%`** | `11.7% → 0.0%` | `3.59 → 5.40` |
| `PHerc0009B` | Held-Out Wrap | `34.4 → 60.1` | `15.1 → 6.0` | `24.4 → 49.5` | `1.47 → 1.09` | **`-26.0%`** | `29.6% → 7.1%` | `6.51 → 10.40` |
