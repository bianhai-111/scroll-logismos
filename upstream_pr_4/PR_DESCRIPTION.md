# PR #4: `vc_reader`: Bit-exact 1.8x–5.5x single-threaded CPU speedup for 2D/3D `Affine` & `Elastic` resampling (`spatial.hpp`)

## Summary

Eliminates per-voxel hot-loop overhead in CPU `resample_impl` (`vc_reader/src/cpp/transforms/cpu/spatial.hpp`) — the core spatial resampling kernel used by `Affine`, `Elastic`, `StripGeometry`, `ChannelMisalignment`, and non-axis-only `SheetCompression` — achieving **1.8×–5.5× pure single-threaded (`1T`) speedup** on real 3D Herculaneum scroll CT patches and segmentation labels (`C = 1` and `C = 3` triplet masks) with **0-ULP bit-identical output (`memcmp == 0`)**.

Respects `transforms/cpu/`'s no-internal-thread-pool rule (zero DataLoader oversubscription), keeps all CUDA-shared helpers (`linear_value`, `nearest_index`, `geometry_float32`, `resample_exact`, `backward`, `forward`, `jacobian`) intact, introduces no function-local `std::array` bounds (CUDA 13.0 `cudafe++`-safe), and marks pure inner interior loops with `VCR_TARGET_CLONES` for x86-64 ELF AVX2 dispatch.

## Root Cause

1. **Runtime `p.border` flag in `resample_impl`**: `spatial.hpp` itself notes in `resample_axis_displacement` that a runtime `border` flag prevents inlining (`~3×` slower), yet `resample_impl` still passed `p.border` at runtime into `linear_value<D>`.
2. **Per-voxel `std::vector` dereferences & redundant matrix multiplies**: `p.matrix`, `p.offset`, and `input.shape/stride` were read from heap `std::vector`s inside the innermost `x` loop, recomputing Z and Y affine contributions on every voxel.
3. **Per-voxel exception checks & `Array::set` dynamic dispatch**: `require(std::isfinite(q[a]))` inside the inner loop inhibited vectorization and scheduling, and out-of-bounds `uint8`/`int16` label fills went through `out.set()` dynamic type dispatch + `checked_cast` per voxel.
4. **Generic 8-corner loop with per-corner `if (weight)` branches**: `linear_value<D>` ran a nested `corner × axis` loop with 8 branchy weight checks per voxel even on strictly interior finite stencils.

## Optimization Design (0-ULP Bit-Exact)

- **Compile-time specialization on `<Border, Nearest, HasField, DisplacedId>`** with stack-hoisted `mat[D][D]`, `off[D]`, `in_n[D]`, `in_s[D]`.
- **Upfront finiteness & bound verification**: Vectorized exponent-bit finiteness scans on `source` and (when present) `p.field` plus conservative affine bound checks validate coordinates once per call; if any non-finite/overflowing input is detected, the exact per-axis `require(std::isfinite(qa))` path executes, preserving 100% exception parity.
- **Lazy checked fill cache**: Caches `Array::checked_cast<T>(fill)` lazily on first out-of-bounds write, preserving upstream's exact validation semantics when no voxel is out of bounds.
- **Pure-affine row-level OOB skip & strictly-interior X interval `[in_b, in_e)`**: Hoists `(Real(0) + mat[a][0] * z) + mat[a][1] * y` once per row (exact upstream FP associativity), fills all-OOB rows with `std::fill_n`, and executes zero-throw, unrolled, branch-free interior 2D/3D nearest and linear kernels across `[in_b, in_e)` (sharing coordinate/weight computation across multi-channel tensors such as `C = 3` triplet segmentation masks).
- **Dedicated 2D & 3D `Elastic` (`DisplacedId && HasField`) fast paths**: Single unsigned-range interior check (`uint64_t(lo) < in_n - 1`) feeding an unrolled 8-corner (3D) / 4-corner (2D) stencil with hoisted `w00..w11` in exact upstream corner and multiplication order, including exact `float -> double` overflow fallback when `!std::isfinite(res)`.

## Benchmarks (Real Herculaneum Scroll Synchrotron CT, Pure 1T)

Measured on Apple Silicon (`clang++ -std=c++20 -O3`, single-threaded, best of 3 runs after warmup, `memcmp == 0` verified on every volume):

| Real CT Volume | Shape | Transform & Target | Upstream (1T) | Patched (1T) | Speedup (1T) | Parity |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: |
| `PHerc0172` | `128×128×128` | `Affine(b=1)` `f32` image | 23.73 ms | **9.36 ms** | **2.54×** | `memcmp == 0` |
| `PHerc0172` | `128×128×128` | `Affine(b=1)` `u8` label (`C=1`) | 17.91 ms | **4.30 ms** | **4.17×** | `memcmp == 0` |
| `PHerc0172` | `128×128×128` | `Affine(b=1)` `u8` label (`C=3`) | 23.92 ms | **10.65 ms** | **2.25×** | `memcmp == 0` |
| `PHerc0172` | `128×128×128` | `Elastic(b=1)` `u8` label (`C=1` / `C=3`) | 16.75 / 24.84 ms | **6.77 / 10.54 ms** | **2.47× / 2.36×** | `memcmp == 0` |
| `PHerc0172` | `128×192×192` | `Affine(b=0)` `f32` image / `u8` (`C=1`) | 56.27 / 38.13 ms | **22.79 / 11.76 ms** | **2.47× / 3.24×** | `memcmp == 0` |
| `PHerc0172` | `128×192×192` | `Affine(b=1)` `f32` image / `u8` (`C=1`) | 56.16 / 40.91 ms | **23.35 / 10.41 ms** | **2.41× / 3.93×** | `memcmp == 0` |
| `PHerc0172` | `128×192×192` | `Elastic(b=1)` `f32` image / `u8` (`C=1`) | 44.08 / 32.05 ms | **22.64 / 12.75 ms** | **1.95× / 2.51×** | `memcmp == 0` |
| `PHerc0139` | `128×192×192` | `Affine(b=1)` `f32` image / `u8` (`C=1`) | 45.60 / 34.49 ms | **20.15 / 8.88 ms** | **2.26× / 3.88×** | `memcmp == 0` |
| `PHerc0139` | `128×192×192` | `Elastic(b=1)` `f32` image / `u8` (`C=1` / `C=3`) | 47.36 / 32.45 / 48.50 ms | **23.50 / 13.72 / 21.46 ms** | **2.02× / 2.37× / 2.26×** | `memcmp == 0` |
| `PHerc1447` | `64×256×256` | `Affine(b=1)` `f32` image / `u8` (`C=1`) | 47.16 / 33.70 ms | **22.38 / 10.64 ms** | **2.11× / 3.17×** | `memcmp == 0` |
| `PHerc1447` | `64×256×256` | `Elastic(b=1)` `f32` image / `u8` (`C=1`) | 38.18 / 29.37 ms | **20.07 / 10.88 ms** | **1.90× / 2.70×** | `memcmp == 0` |
| `PHerc0172` | 2D `512×512` | `Affine(b=0)` `f32` image / `u8` (`C=1`) | 1.42 / 1.58 ms | **0.50 / 0.29 ms** | **2.83× / 5.46×** | `memcmp == 0` |
| `PHerc0172` | 2D `512×512` | `Elastic(b=1)` `f32` / `u8` (`C=1` / `C=3`) | 1.52 / 1.33 / 1.92 ms | **0.86 / 0.53 / 0.80 ms** | **1.77× / 2.50× / 2.42×** | `memcmp == 0` |

## Verification

Tested with `test_pr4_spatial_resample.cpp` (**1,377** adversarial 2D/3D cases covering `Affine`, `Elastic`, combined `Affine+Elastic`, `border=0/1`, `nearest_mode=0/2`, `validity=0/1`, `C=1/3`, `float32`/`float64`/`uint8`/`int16`/`int64`, degenerate shapes down to `1×1×1`, output shape changes, all-OOB translations, `-0.0`/subnormals/`FLT_MAX*0.75` overflow fallback, `NaN` source `SkipZero`, hybrid `{q0<-1, q1=NaN}` throw parity, and lazy `uint8` fill validation):

- `-std=c++20 -O3` (default FMA): **1,377 / 1,377 PASS** (`memcmp == 0`)
- `-std=c++20 -O3 -ffp-contract=off` (strict IEEE unfused): **1,377 / 1,377 PASS** (`memcmp == 0`)
- `-std=c++23 -O2 -Wall -Wextra -Werror -Wpedantic -Wshadow`: **1,377 / 1,377 PASS**, **0 warnings**
- `-fsanitize=address,undefined -fno-sanitize-recover=all -g -O1`: **1,377 / 1,377 PASS**, **0 sanitizer errors**
- `-Wconversion -Wsign-conversion -Wshadow -Wpedantic` audit on added lines: **0 warnings**
- `git apply --check perf_spatial_resample.patch` (individually and combined with PRs #1–#3): clean apply on `ScrollPrize/villa` `HEAD`.
