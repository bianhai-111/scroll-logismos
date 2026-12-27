## Summary

Accelerates CPU `MedianFilter` in `vc_reader` (0-ULP bit-identical on all finite inputs, CUDA-safe, pure 1T, `VCR_TARGET_CLONES`) and fixes an ASan-verified out-of-bounds heap read in upstream `median3_rows` (`shared/median.hpp:189`) when `nx % lanes == 1`.

### Bug Fixed
- **Heap-buffer-overflow in upstream `median3_rows` (`shared/median.hpp:189`)**: On unmodified `main`, `const auto* interior = row + ix[(x + 1) * 3 + dx];` reads past the end of `ix` (`size = 3 * nx`) whenever a trailing block has `count == 1` (`nx % lanes == 1`, e.g., `nx = 1, 33, 65, 129, 257` for 3D `k = 3`). Replacing `median3_rows` with `median27_volume` removes this OOB read completely (verified clean under ASan + UBSan across `318 / 318` cases including `nx = 1, 33, 65, 129`).

### Performance Changes
1. **Separable 3-Stage 3D `3×3×3` Median Network (`median27_volume` in `shared/median.hpp`)**:
   - Stage 1: Sort each 3-element Z-pencil once per `(z, y, x)` and reuse across 3 Y-rows via a 3-slot (`r % 3`) L1 cache (`3` compares/voxel).
   - Stage 2: Merge 3 sorted Z-triples across Y into a sorted 9-vector per `(z, y, x)` (`17` compares, proven exact via the 0–1 principle over all `64` sorted 3-tuple inputs).
   - Stage 3: Monotone-pruned median of 3 adjacent sorted 9-vectors along X (`46` compares: `27 -> 15 -> 9 -> 1`, proven exact via the 0–1 principle over all `1,000` sorted 9-tuple inputs).
   - Decouples raw `T` row computation from LUT decoding so `uint8` (`narrow_apply`) vectorizes across 16–32 lanes/iter instead of scalarizing.
   - Extends direct `float32` `k = 3` execution (`median3_plane_direct` in `cpu/intensity.hpp` and `single_` in `cpu/palette.hpp`) to 3D volumes to avoid unnecessary palette encode/decode and redundant volume copies.
   - Leaves `column_network` and `plane_network` intact for `cuda/median_filter.cu`.
2. **Exact 0-ULP Continuous Floating `k >= 4` 3D / `k >= 5` 2D Median (`median_quantile_exact` in `cpu/intensity.hpp`)**:
   - Replaces per-voxel `std::nth_element(k³)` on high-cardinality floating volumes (`> 256` unique values, `quantize = false`) with monotonic 256-quantile branchless bucketing + lazy two-level Perreault–Hébert sliding pencil histograms (`16` coarse + lazily synced `16` fine bins with 4-level parallel reduction tree `find16_tree`) + L1-resident transposed column slabs (`[nx][kz*k]`) with per-column `pencils[col][bin] == 0` pruning and `bmin == bmax` `O(1)` fast path.
   - Exact (0-ULP bit-identical to `std::nth_element`) on all finite inputs without mixed signed zeros; mixed signed zeros and non-finite inputs retain the fallback path.
3. **Large-Kernel Palette Perreault–Hébert (`median_rank_filter` in `cpu/intensity.hpp`)**:
   - Retains the fast L1-hot `1 KB` incremental histogram for small kernels (`k <= 7` 3D, `k <= 11` 2D, zero regression) and dispatches large kernels (`k in [9, 15]` 3D, `k in [13, 63]` 2D) to the lazy two-level Perreault–Hébert histogram.

### Verification
1. **Differential Oracle (`test_pr6_median_filter.cpp`, isolated `-Dvcr=vcr_ref` vs `-Dvcr=vcr_opt`)**:
   - **796 / 796 PASS (0-ULP `memcmp == 0` bit-identical)** across 18 2D/3D shapes (`1×1×1` through `2×7×6×8`), `uint8`, `float32` (palette & continuous), `float64` (continuous), `k = 1, 2, 3, 4, 5, 6, 7, 9, 17`, `quantize = false/true`, constant, bimodal stripes, `±1e30` outliers, all `-0.0`, mixed `+0.0/-0.0`, and `±Inf`, plus `NaN` no-UB check.
   - Passes **`796 / 796` (0-ULP)** under both `-O3` and `-ffp-contract=off`.
2. **Sanitizers & Compiler Hygiene**:
   - **ASan + UBSan (`-fsanitize=address,undefined -fno-sanitize-recover=all`)**: **`318 / 318` PASS** on patched code including `nx = 1, 33, 65, 129` (which crashes unmodified `main` at `shared/median.hpp:189`).
   - **C++23 `-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion`**: **0 warnings** in `shared/median.hpp` and `cpu/palette.hpp` (verified compiling & running `CompactState`).
3. **Single-Threaded Real Herculaneum CT Benchmarks (Apple Silicon M5, `-O3`, Pure 1T, 0-ULP bit-identical)**:

| Volume (`Pure 1T`, `memcmp == 0`) | Case | Upstream | Patched | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| `PHerc0172 128×128×128` | `uint8 k=3` (`narrow_apply`) | `72.36 ms` | `4.65 ms` | **`15.55×`** |
| `PHerc0172 128×128×128` | `float32-pal k=3` | `57.82 ms` | `15.07 ms` | **`3.84×`** |
| `PHerc0172 128×128×128` | `float32-cont k=3` (exact) | `219.12 ms` | `22.93 ms` | **`9.56×`** |
| `PHerc0172 128×128×128` | `float32-cont k=5` (exact) | `3325.47 ms` | `248.66 ms` | **`13.37×`** |
| `PHerc0172 128×128×128` | `float32-cont k=7` (exact) | `7838.43 ms` | `554.08 ms` | **`14.15×`** |
| `PHerc0172 128×128×128` | `uint8 k=9` (Perreault) | `633.80 ms` | `182.06 ms` | **`3.48×`** |
| `PHerc0139 128×192×192` | `uint8 k=3` (`narrow_apply`) | `184.64 ms` | `20.08 ms` | **`9.20×`** |
| `PHerc0139 128×192×192` | `float32-pal k=3` | `293.26 ms` | `42.17 ms` | **`6.95×`** |
| `PHerc0139 128×192×192` | `float32-cont k=3` (exact) | `243.54 ms` | `43.72 ms` | **`5.57×`** |
| `PHerc0139 128×192×192` | `float32-cont k=5` (exact) | `5433.56 ms` | `627.71 ms` | **`8.66×`** |
| `PHerc0139 128×192×192` | `float32-cont k=7` (exact) | `17136.79 ms` | `1576.86 ms` | **`10.87×`** |
| `PHerc0139 128×192×192` | `uint8 k=9` (Perreault) | `703.76 ms` | `495.03 ms` | **`1.42×`** |
| `PHerc0172 2D 512×512` | `float32-cont k=5` (exact) | `79.69 ms` | `42.84 ms` | **`1.86×`** |
| `PHerc0172 2D 512×512` | `float32-cont k=7` (exact) | `160.22 ms` | `37.86 ms` | **`4.23×`** |
