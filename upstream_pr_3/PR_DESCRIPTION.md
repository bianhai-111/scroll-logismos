# PR #3: `vc_reader`: Bit-exact 7x–20x single-threaded CPU speedup for `OrientedBlur`, `MotionBlur`, and `ZoomBlur`

## Summary

Following the same host-side specialization pattern already used by `defocus.hpp` and `ringing_overshoot.hpp` (no internal CPU worker pool inside `transforms/cpu/`, preserving DataLoader worker scalability), this PR adds bit-exact, pure single-threaded (`1T`) CPU fast paths to the remaining three multi-tap resampling blur transforms:

- `vc_reader/src/cpp/transforms/cpu/oriented_blur.hpp` (`OrientedBlur`)
- `vc_reader/src/cpp/transforms/cpu/motion_blur.hpp` (`MotionBlur`)
- `vc_reader/src/cpp/transforms/cpu/zoom_blur.hpp` (`ZoomBlur`)

All CUDA-shared helpers (`oriented_detail::pass`, `oriented_detail::sample`, `oriented_detail::basis`, `oriented_detail::axis`, `oriented_detail::kernel`, `MotionBlurKernel`, `ZoomBlurKernel`) remain untouched, and no function-local `std::array` bounds are introduced (CUDA 13.0 `cudafe++`-safe). Hot inner loops carry `VCR_TARGET_CLONES` for x86-64 ELF AVX2 load-time dispatch.

## Root Cause

1. **`OrientedBlur`**: For every non-axis-aligned pass, `apply()` computed `g.coord(i, 0/1/2)` (3 64-bit integer divisions per voxel) and called `sampling::clamped<D, T, Real, T, true, true>` per voxel per tap `k`, re-evaluating `std::floor`, boundary clamping, 8-corner address multiplication, and zero-weight checks even though `(z, k)` and `(y, k)` coordinates and ZY bilinear weights are constant across every X row, and `(x, k)` coordinates are independent of `(z, y)`.
2. **`MotionBlur` & `ZoomBlur`**: Both still dispatched through generic `volume_detail::map_channel`, calling `c.grid.coord(i, a)` inside the inner `samples` loop (up to `3 * samples` 64-bit divisions per voxel) plus per-voxel `sampling::clamped<D, T, double>` corner loops.

## Optimization Design (0-ULP Bit-Exact)

- **Precomputed separable axis tables**: Compute clamped `(i0, i1, 1-f, f)` once per `(z, tap)`, `(y, tap)`, and `(x, tap)` using the exact upstream coordinate expressions (`Real(coord) + Real(k) * Real(u)` for `OrientedBlur`, `double(coord) + dir * offset` for `MotionBlur`, `origin + (double(coord) - origin) / factor` for `ZoomBlur`).
- **Tap-outer accumulation over maximal unit-stride constant-fraction X-runs** (`OrientedBlur`, `MotionBlur`): For each tap, partition `[0, nx)` into maximal unit-stride runs where `lx0[x] == x + shift`, `lx1[x] == lx0[x] + 1`, and `(gx, fx)` are bit-identical across the run. Corner weights are computed once per run in exact upstream multiplication & cast order (`T *= Real` for `OrientedBlur`, `T(double * double)` for `MotionBlur`), enabling contiguous vector loads with at most 4 active source streams plus 1 L1-resident row accumulator while preserving the exact sequential tap accumulation order. Active ZY plane filtering automatically halves Pass 1 work in 3D `OrientedBlur` (where `basis<3>` guarantees one axis component of `across_a` is zero).
- **4-way unrolled tap-outer accumulation** (`ZoomBlur`): Breaks the 8-add serial dependency chain per voxel, filters inactive zero-weight ZY planes when inputs are finite, and skips `j = 0` (`factor == 1`) interpolation only when `origin + (coord - origin)` is verified bit-identical to `coord` on all axes (preserving 0-ULP exactness even for non-dyadic centers like `0.3`).
- **Exact finite & `SkipZero` semantics**: Performs a vectorized exponent-bit finiteness scan once per channel; preserves `SkipZero` on `NaN`/`Inf` sources in `OrientedBlur` and identical `std::invalid_argument` throwing on non-finite outputs (including `length == 0` / `strength == 0`) in `MotionBlur` and `ZoomBlur`.

## Benchmarks (Real Herculaneum Scroll Synchrotron CT, Pure 1T)

Measured on Apple Silicon (`clang++ -std=c++20 -O3`, single-threaded, best of 3 runs after warmup, `memcmp == 0` verified on every volume):

| Real CT Volume | Shape | Transform | Upstream (1T) | Patched (1T) | Speedup (1T) | Parity |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: |
| `PHerc0172` | `128×128×128` | `OrientedBlur(2.0, 1.0)` | 347.53 ms | **25.34 ms** | **13.71×** | `memcmp == 0` |
| `PHerc0172` | `128×128×128` | `MotionBlur(len=12, s=11)` | 168.68 ms | **11.45 ms** | **14.74×** | `memcmp == 0` |
| `PHerc0172` | `128×128×128` | `ZoomBlur(str=0.25, s=11)` | 195.46 ms | **28.63 ms** | **6.83×** | `memcmp == 0` |
| `PHerc0172` | `128×192×192` | `OrientedBlur(2.0, 1.0)` | 886.60 ms | **52.86 ms** | **16.77×** | `memcmp == 0` |
| `PHerc0172` | `128×192×192` | `MotionBlur(len=12, s=11)` | 391.82 ms | **23.37 ms** | **16.77×** | `memcmp == 0` |
| `PHerc0172` | `128×192×192` | `ZoomBlur(str=0.25, s=11)` | 531.34 ms | **74.57 ms** | **7.13×** | `memcmp == 0` |
| `PHerc0139` | `128×192×192` | `OrientedBlur(2.0, 1.0)` | 1,100.14 ms | **54.97 ms** | **20.01×** | `memcmp == 0` |
| `PHerc0139` | `128×192×192` | `MotionBlur(len=12, s=11)` | 432.71 ms | **26.73 ms** | **16.19×** | `memcmp == 0` |
| `PHerc0139` | `128×192×192` | `ZoomBlur(str=0.25, s=11)` | 523.78 ms | **85.56 ms** | **6.12×** | `memcmp == 0` |
| `PHerc1447` | `64×256×256` | `OrientedBlur(2.0, 1.0)` | 915.87 ms | **46.79 ms** | **19.57×** | `memcmp == 0` |
| `PHerc1447` | `64×256×256` | `MotionBlur(len=12, s=11)` | 400.86 ms | **21.54 ms** | **18.61×** | `memcmp == 0` |
| `PHerc1447` | `64×256×256` | `ZoomBlur(str=0.25, s=11)` | 618.63 ms | **77.16 ms** | **8.02×** | `memcmp == 0` |
| `PHerc0172` | 2D `512×512` | `OrientedBlur(2.0, 1.0)` | 15.98 ms | **1.10 ms** | **14.59×** | `memcmp == 0` |
| `PHerc0172` | 2D `512×512` | `MotionBlur(len=12, s=11)` | 9.11 ms | **0.59 ms** | **15.38×** | `memcmp == 0` |
| `PHerc0172` | 2D `512×512` | `ZoomBlur(str=0.25, s=11)` | 10.43 ms | **2.33 ms** | **4.47×** | `memcmp == 0` |

## Verification

Tested with `test_pr3_directional_blurs.cpp` (**1,316** adversarial 2D/3D cases covering `float32`/`float64`, degenerate shapes down to `1×1×1`, `1×1×2048` triggering `wide_coordinates` `float`/`double` mixed path, extreme magnitudes triggering double promotion, `-0.0`/subnormals, `axis_from` `Vectors`, non-dyadic `ZoomBlur` centers `{0.3, 0.7, 0.13}`, `SkipZero` with `NaN`/`Inf`, and non-finite exception parity):

- `-std=c++20 -O3` (default FMA): **1,316 / 1,316 PASS** (`memcmp == 0`)
- `-std=c++20 -O3 -ffp-contract=off` (strict IEEE unfused): **1,316 / 1,316 PASS** (`memcmp == 0`)
- `-std=c++23 -O2 -Wall -Wextra -Werror -Wpedantic -Wshadow`: **1,316 / 1,316 PASS**, **0 warnings**
- `-fsanitize=address,undefined -fno-sanitize-recover=all -g -O1`: **1,316 / 1,316 PASS**, **0 sanitizer errors**
- `-Wconversion -Wsign-conversion -Wshadow -Wpedantic` audit on added lines: **0 warnings**
- `git apply --check perf_directional_blurs.patch`: clean apply on `ScrollPrize/villa` `HEAD`.
