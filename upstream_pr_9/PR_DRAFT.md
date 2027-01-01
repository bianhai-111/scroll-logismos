# PR #9 Draft — `vc_reader`: 3–59× single-threaded CPU speedup for `Defocus` via Z-folded 1D/2D prefix sums

- **Target repo**: `ScrollPrize/villa`
- **Fork branch**: `bianhai-111/villa:perf/vc-reader-fast-defocus`
- **Files modified**: `vc_reader/src/cpp/transforms/cpu/defocus.hpp` (1 file only; `DefocusKernel` GPU `VCR_HD` path untouched)
- **Patch file**: `perf_vc_reader_fast_defocus.patch`
- **PR slot status**: Queued behind `#3167–#3169` (respecting 3-open-PR contributor cap)

---

## Title
`vc_reader: 3–59x single-threaded CPU speedup for Defocus via Z-folded 1D/2D prefix sums`

## Body

### Summary
Accelerates the CPU `Defocus` transform (`vc_reader/src/cpp/transforms/cpu/defocus.hpp`) by replacing the $O(R^3)$ (3D) / $O(R^2)$ (2D) per-voxel tap summation with an exact **Z-symmetry-folded 1D X-prefix + hybrid L2-resident 2D vertical SAT** decomposition:

1. **Exact integer support bound (`floor(radius)`)**: Any lattice offset $(dz, dy, dx)$ with $dz^2 + dy^2 + dx^2 \le \text{radius}^2$ satisfies $|dz|, |dy|, |dx| \le \lfloor \text{radius} \rfloor$, avoiding unnecessary boundary padding and immediately returning on $\text{radius} < 1$ (single-tap identity).
2. **Small-radius direct fast path**: Radii with $r < 2$ in 3D ($\le 19$ taps) or $r < 4$ in 2D ($\le 29$ taps) stay on a compact 16-lane contiguous kernel so small radii incur zero prefix-sum overhead.
3. **Z-symmetry folding + Y-symmetry pairing + hybrid per-slice SAT**:
   - Computes 1D padded `double` X-prefix sums once per Z-slice inside a rolling $(2r+1)$-slice ring buffer (`slab_p`).
   - Folds symmetric $\pm |dz|$ slices (`P[z - ad] + P[z + ad]`) into a single L2-resident 2D buffer (`sym_buf`), halving 3D work immediately.
   - Groups symmetric $\pm dy$ chords with identical horizontal half-width $r_x(ad, dy)$: height-1/2 bands read `sym_buf` directly, while height $\ge 3$ constant-$r_x$ bands (for `float`) collapse via a per-slice padded Y-prefix (`sat_buf`) into 4 row reads regardless of band height, lowering complexity to $O(R^{1.5})$ in 3D and $O(R)$ in 2D.
4. **Strict non-finite & cancellation safety**: If any Z-slice in $[z-r, z+r]$ contains `NaN`/`Inf` (or high-cancellation `double` rows), falls back row-by-row to preserve exact spatial `NaN`/`Inf` isolation matching the reference kernel.
5. **GPU kernel untouched**: `DefocusKernel` (`VCR_HD`) is completely unchanged.

### Benchmarks (Single-Threaded, Apple Silicon M-series, `clang++ -std=c++23 -O3 -ffp-contract=off`)

Verified via dual-TU harness (`-Dvcr=vcr_ref` vs `-Dvcr=vcr_opt`) on real `PHerc0172` `uint8 -> float32` CT subvolumes:

| Workload | Reference (`main`) | Optimized | Speedup | Exact Voxels | `max_rel` |
|---|---:|---:|---:|---:|---:|
| 3D `128³` CT `f32`, `r=1.5` | 6.76 ms | 6.70 ms | **1.01×** | 2,097,152 / 2,097,152 | `0.00e+00` |
| 3D `128³` CT `f32`, `r=2.0` | 10.07 ms | 7.61 ms | **1.32×** | 2,097,152 / 2,097,152 | `0.00e+00` |
| 3D `128³` CT `f32`, `r=3.0` | 35.87 ms | 11.43 ms | **3.14×** | 2,097,152 / 2,097,152 | `0.00e+00` |
| 3D `128³` CT `f32`, `r=5.0` | 226.55 ms | 29.92 ms | **7.57×** | 2,097,152 / 2,097,152 | `0.00e+00` |
| 3D `128³` CT `f32`, `r=8.0` | 959.57 ms | 50.00 ms | **19.19×** | 2,097,152 / 2,097,152 | `0.00e+00` |
| 3D `128³` CT `f32`, `r=12.0` | 4738.50 ms | 93.97–110.39 ms | **42.9–59.7×** | 2,097,152 / 2,097,152 | `0.00e+00` |
| 2D `512²` CT `f32`, `r=3.0` | 0.56 ms | 0.59 ms | **~1.0×** | 262,144 / 262,144 | `0.00e+00` |
| 2D `512²` CT `f32`, `r=8.0` | 4.46 ms | 1.18–1.38 ms | **3.1–3.2×** | 262,144 / 262,144 | `0.00e+00` |
| 2D `512²` CT `f32`, `r=16.0` | 25.62 ms | 1.78–2.14 ms | **11.8–12.0×** | 262,144 / 262,144 | `0.00e+00` |
| 2D `512²` CT `f32`, `r=32.0` | 135.74 ms | 3.16–3.18 ms | **42.2–43.0×** | 262,144 / 262,144 | `0.00e+00` |

### Verification
- **190 / 190** exhaustive correctness cases passed across 2D & 3D, `float` & `double`, radii `0.0 .. 32.0` (including non-integer `0.5, 1.5, 2.5, 3.7`), thin/singleton shapes (`1×1×1`, `1×7×3`, `5×1×9`), negative values, `NaN`/`Inf` spatial isolation, and high-cancellation `double` inputs.
- **168 / 168** AddressSanitizer + UndefinedBehaviorSanitizer cases passed (`-fsanitize=address,undefined -fno-sanitize-recover=all`), zero warnings under `-std=c++23 -Wall -Wextra -Werror`.
