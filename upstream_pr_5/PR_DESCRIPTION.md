## Summary

Replaces the CPU Bluestein-only `fft_volume` path used by `FDA` and `GibbsRinging` in `vc_reader` with a zero-dependency mixed-radix (`4/2/3/5`) Stockham auto-sort FFT (keeping a zero-alloc-per-line Bluestein fallback for prime factors `> 5`), batched L1-tiled multi-column execution, real-to-complex (`2-for-1` row-packed) R2C/C2R along X, separable low-frequency box pruning, and a linear residual update for `FDA` (`fraction < 1.0`).

### Why
- Upstream `shared/fourier.hpp` evaluated every 1D FFT line through Bluestein chirp-z convolution (two `>= 2n-1` radix-2 FFTs per line) with `O(n)` per-element `cos`/`sin` twiddle multiplication and scalar strided scatter/gather, allocating full-volume `ComplexT<T>` buffers (`3×` for `FDA`, `1×` for `GibbsRinging`) even when `FDA`'s default `fraction = 0.1` touches only `~0.1%` of the 3D spectrum.
- On real Herculaneum CT volumes (`128×192×192` `float32`, single thread), `FDA` took `~1.5 s` and `GibbsRinging` took `~0.9–1.1 s`, making them the slowest CPU transforms in `vc_reader`.

### Changes
- `vc_reader/src/cpp/transforms/shared/fourier.hpp`:
  - Adds `fft_cpu_detail::StockhamPlan<T>` (radices `4, 2, 3, 5` with precomputed twiddles; Bluestein fallback reusing caller-owned scratch for prime factors `> 5`).
  - Uses namespace-scope free function templates with `VCR_TARGET_CLONES` (`dit_r{2,3,4,5}_{1,batch}`) for GCC AVX2 dispatch while keeping `ComplexT<T>`, `GridND<D>`, and `low_frequency` (`VCR_HD`) unchanged for CUDA (`cuFFT`).
  - Adds L1/L2-tiled `exec_batch` (`kTileCols = 32`, `<= 64 KB` scratch) for contiguous multi-column Y/Z transforms.
  - Adds `rfft_low_box` and `irfft_low_box` (`2-for-1` real row packing along X + separable low-frequency pruning along X/Y/Z, with zero-copy path when `fraction == 1.0`).
  - Removes unused CPU-only Bluestein helpers (`radix2`, `phase`, `fft_scratch`, `FourierLinePlan`) that had no external callers.
- `vc_reader/src/cpp/transforms/cpu/gibbs_ringing.hpp`:
  - Uses `rfft_low_box` + `irfft_low_box<T, D, false>` for 2D/3D channels.
- `vc_reader/src/cpp/transforms/cpu/fourier_domain_adaptation.hpp`:
  - Uses `rfft_low_box` for source & reference; for `fraction < 1.0`, applies the exact linear residual `v += IFFT(1_low * (adapt(S, R) - S))`, skipping high-frequency Z/Y FFTs and avoiding full-spectrum buffers.

### Verification
1. **Differential Oracle (`test_pr5_fast_fft.cpp`, isolated `-Dvcr=vcr_ref` vs `-Dvcr=vcr_opt`)**:
   - **701 / 701 PASS** across 33 2D/3D shapes (powers of 2, smooth `3/5/6/12/15/24`, primes `7/11/13/17/19`, degenerate `1×1×17`/`17×1×1`, multi-channel `C=3`), `float32` & `float64`, `GibbsRinging` (`cutoff = 0.05..1.0`), `FDA` (`fraction = 0.0..1.0`, `blend = 0.0`, zero-input `amplitude == 0`, named `reference_key`), `NaN`/`±Inf` exception parity, and direct C2C `fft_volume` parity.
   - Worst-case max abs diff across all 701 cases: **`1.19e-06`** (`float32`), **`1.11e-14`** (`float64`).
2. **Sanitizers & Compiler Hygiene**:
   - **ASan + UBSan (`-fsanitize=address,undefined -fno-sanitize-recover=all`)**: **701 / 701 PASS**.
   - **`-ffp-contract=off`**: **701 / 701 PASS** (`worst_f32 = 1.37e-06`, `worst_f64 = 1.18e-14`).
   - **C++23 `-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion`**: **0 warnings** on `fourier.hpp` and all added lines.
3. **Single-Threaded Real Herculaneum CT Benchmarks (Apple Silicon M5, `-O3`, Pure 1T, median of repeats)**:

| Volume / Shape (`float32`, 1T) | Transform | Upstream | Optimized | Speedup | Max Abs Diff |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `PHerc0172 128×128×128` | `FDA(blend=1.0, fraction=0.1)` | `517.36 ms` | `8.11 ms` | **`63.80×`** | `9.54e-07` |
| `PHerc0172 128×128×128` | `GibbsRinging(cutoff=0.5)` | `356.09 ms` | `9.52 ms` | **`37.42×`** | `7.75e-07` |
| `PHerc0172 128×128×128` | `GibbsRinging(cutoff=0.7)` | `340.27 ms` | `11.82 ms` | **`28.79×`** | `8.34e-07` |
| `PHerc0172 128×128×128` | `FDA(blend=0.7, fraction=0.5)` | `526.70 ms` | `14.69 ms` | **`35.85×`** | `1.01e-06` |
| `PHerc0172 128×128×128` | `FDA(blend=0.7, fraction=1.0)` | `555.15 ms` | `27.73 ms` | **`20.02×`** | `1.13e-06` |
| `PHerc0172 128×192×192` | `FDA(blend=1.0, fraction=0.1)` | `1503.01 ms` | `19.53 ms` | **`76.97×`** | `1.31e-06` |
| `PHerc0172 128×192×192` | `GibbsRinging(cutoff=0.5)` | `1090.77 ms` | `21.25 ms` | **`51.34×`** | `1.01e-06` |
| `PHerc0172 128×192×192` | `GibbsRinging(cutoff=0.7)` | `938.36 ms` | `28.48 ms` | **`32.94×`** | `1.13e-06` |
| `PHerc0139 128×192×192` | `FDA(blend=1.0, fraction=0.1)` | `1576.31 ms` | `21.98 ms` | **`71.70×`** | `8.94e-07` |
| `PHerc0139 128×192×192` | `GibbsRinging(cutoff=0.5)` | `1147.65 ms` | `22.97 ms` | **`49.96×`** | `8.34e-07` |
| `PHerc1447 64×256×256` | `FDA(blend=1.0, fraction=0.1)` | `1131.90 ms` | `18.47 ms` | **`61.29×`** | `1.07e-06` |
| `PHerc1447 64×256×256` | `GibbsRinging(cutoff=0.5)` | `704.90 ms` | `19.46 ms` | **`36.23×`** | `8.34e-07` |
| `PHerc0172 2D 512×512` | `FDA(blend=1.0, fraction=0.1)` | `80.44 ms` | `1.68 ms` | **`47.95×`** | `6.56e-07` |
| `PHerc0172 2D 512×512` | `GibbsRinging(cutoff=0.7)` | `46.12 ms` | `3.01 ms` | **`15.33×`** | `7.75e-07` |
| Prime `67×67×67` (Bluestein) | `FDA(blend=1.0, fraction=0.1)` | `220.16 ms` | `19.79 ms` | **`11.13×`** | `1.19e-06` |
| Prime `67×67×67` (Bluestein) | `GibbsRinging(cutoff=0.6)` | `139.70 ms` | `14.53 ms` | **`9.62×`** | `7.45e-07` |
