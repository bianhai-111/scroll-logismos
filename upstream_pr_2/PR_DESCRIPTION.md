# `vc_reader`: bit-packed SWAR `thinning::skeleton` (6.4–6.7× faster 1T, 22.5–46.4× on 3D volumes, -92–95% workspace RAM, bit-identical)

## In one sentence

Replaces `vcr::thinning::skeleton`'s per-pixel active-list integer-division thinning loop with 64-pixel bit-parallel SWAR Zhang–Suen / Guo–Hall evaluation, word-level dirty-frontier tracking, and `ThreadPool` slice parallelism — producing **bit-identical** outputs (`0` differing bytes across exhaustive 256-neighborhood, 906 adversarial, and 3-scroll CT checks) while cutting wall time by **6.4–6.7×** on single `4096×4096` slices and **22.5–46.4×** on `128×512×512` 3D scroll volumes, and reducing per-slice workspace memory by **92–95%**.

---

## Before

In `vc_reader/src/cpp/thinning/skeleton.cpp` (`vc_reader::thinning`, backing `vc_reader.thinning.skeletonize`, `skeletonize_into`, and `vc_reader.transforms.MedialSurface`):

1. Every active foreground pixel is stored in `std::vector<std::size_t> active` (`8 bytes/fg pixel`) plus `std::vector<std::uint8_t> marks` (`1 byte/fg pixel`) — **`43.9 MB`** of temporary workspace for a single `4096×4096` slice at `30.5%` foreground (`> 70 MB` at `50%` foreground).
2. On every thinning iteration and both subpasses, every active pixel calls `detail::neighbors(image, active[j], rows, cols)`, executing a 64-bit integer division (`p / cols`) and modulo (`p % cols`), 8 scattered byte loads across 3 rows, and a 256-entry LUT lookup.
3. All `slices` of a 3D volume (`MedialSurface` / batched `skeletonize`) execute serially on one thread, and `ZhangSuenGuoHall` runs two separate full active-list passes over the unpacked byte buffer.

---

## After this PR

- **64-pixel bit-parallel SWAR boolean predicates (`remove_word<Alg, Phase>`)**:
  - Packs each row once (`NEON` on ARM64, `SSE2` on x86_64/MSVC, portable SWAR fallback matching `components/label.cpp`) into `(rows + 2) × (words + 2)` `uint64_t` with zero sentinel borders on all 4 sides, and unpacks once after all passes (`ZhangSuenGuoHall` runs both Zhang–Suen and Guo–Hall directly on the same bit-packed buffer).
  - Evaluates all 8 clockwise neighbors (`N, NE, E, SE, S, SW, W, NW`) for 64 pixels in parallel via bit shifts, exact-one transition trees, and `sum ∈ [2..6]` / `min(a, b) ∈ [2..3]` bitwise identities.
  - Interior solid foreground words satisfy `preserve == cur` in both phases and exit in 4 bitwise ops without evaluating transitions or neighbor counts.
- **Word-level dirty bitsets + 2-row rolling snapshot (`prev_buf` / `cur_buf`)**:
  - Tracks per-phase dirty 64-pixel words (`1 bit per 64 pixels`) and active row span `[active_y_lo, active_y_hi)`. A word is re-evaluated in phase `p` only if its 3×3 neighborhood changed since its previous evaluation in phase `p`; cross-word horizontal propagation to `w - 1` / `w + 1` occurs only when bit `0` or bit `63` of `rem` actually changed.
  - Row snapshots are copied lazily on first modified word in a row, preserving exact synchronous subpass semantics with `O(words)` rolling memory instead of a full second image copy.
- **Independent-slice `ThreadPool` parallelism**:
  - Uses `vc_reader`'s existing `StaticPool` (`../thread_pool.hpp`, identical to `components/label.cpp` in the same `vc_reader_thinning` static library) only when `slices >= 2`, `rows * cols * slices >= 262144`, and buffers are either exact-aliased (`input == output`) or disjoint — so single-slice or small calls never instantiate the thread pool.

---

## Real Scroll CT Benchmarks (Apple Silicon M5, AppleClang `-std=c++20 -O3`, median of 5 runs)

All outputs verified **`memcmp == 0` (bit-identical)** against unmodified upstream `skeleton.cpp`. Masks derived from real synchrotron CT cubes (`PHerc0172` Dec 2026 `vctomo-pag80`, `PHerc0139 w025`, `PHerc1447 w058`).

| Real Scroll Workload | Foreground | Per-Slice Workspace RAM | Algorithm | Upstream (ms) | Patched (ms) | Speedup | Bit-Exact |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `PHerc0172` smooth sheets (`128×512×512`, MT) | `31.1%` | `0.70 MB → 0.05 MB` (**`-92.7%`**) | `ZhangSuen` | `244.81` | **`10.87`** | **`22.5×`** | YES |
| `PHerc0172` smooth sheets (`128×512×512`, MT) | `31.1%` | `0.70 MB → 0.05 MB` (**`-92.7%`**) | `GuoHall` | `274.08` | **`11.57`** | **`23.7×`** | YES |
| `PHerc0172` smooth sheets (`128×512×512`, MT) | `31.1%` | `0.70 MB → 0.05 MB` (**`-92.7%`**) | `ZhangSuenGuoHall` | `243.96` | **`10.18`** | **`24.0×`** | YES |
| `PHerc0172` smooth sheets (`1×4096×4096`, **1T**) | `30.5%` | `43.92 MB → 2.16 MB` (**`-95.1%`**) | `ZhangSuen` | `124.44` | **`18.54`** | **`6.7×`** | YES |
| `PHerc0172` smooth sheets (`1×4096×4096`, **1T**) | `30.5%` | `43.92 MB → 2.16 MB` (**`-95.1%`**) | `GuoHall` | `175.53` | **`26.35`** | **`6.7×`** | YES |
| `PHerc0172` smooth sheets (`1×4096×4096`, **1T**) | `30.5%` | `43.92 MB → 2.16 MB` (**`-95.1%`**) | `ZhangSuenGuoHall` | `171.62` | **`26.89`** | **`6.4×`** | YES |
| `PHerc0139 w025` CT (`128×512×512`, MT) | `28.9%` | `0.65 MB → 0.05 MB` (**`-92.2%`**) | `ZhangSuen` | `268.53` | **`9.13`** | **`29.4×`** | YES |
| `PHerc0139 w025` CT (`128×512×512`, MT) | `28.9%` | `0.65 MB → 0.05 MB` (**`-92.2%`**) | `GuoHall` | `272.59` | **`11.74`** | **`23.2×`** | YES |
| `PHerc0139 w025` CT (`128×512×512`, MT) | `28.9%` | `0.65 MB → 0.05 MB` (**`-92.2%`**) | `ZhangSuenGuoHall` | `351.64` | **`11.51`** | **`30.6×`** | YES |
| `PHerc1447 w058` CT (`128×512×512`, MT) | `47.1%` | `1.06 MB → 0.05 MB` (**`-95.2%`**) | `ZhangSuen` | `358.82` | **`7.73`** | **`46.4×`** | YES |
| `PHerc1447 w058` CT (`128×512×512`, MT) | `47.1%` | `1.06 MB → 0.05 MB` (**`-95.2%`**) | `GuoHall` | `396.80` | **`11.05`** | **`35.9×`** | YES |
| `PHerc1447 w058` CT (`128×512×512`, MT) | `47.1%` | `1.06 MB → 0.05 MB` (**`-95.2%`**) | `ZhangSuenGuoHall` | `397.67` | **`10.72`** | **`37.1×`** | YES |

---

## Bit-Exactness Invariants & Verification

1. **Exhaustive 3×3 neighborhood equivalence**: Every one of the `256` possible 8-neighbor configurations (`2^8`) × `2` phases × `2` algorithms (`1,024` predicates) plus all `1,536` end-to-end 3×3 patches (`256 × 3 algorithms × {preserveBorder=false, true}`) matches `rules.hpp::remove` bit-for-bit.
2. **Adversarial differential oracle (`test_skeleton_bitpacked.cpp`)**: **`906` adversarial test cases** verified bit-identical (`ref == act == in-place aliased`) covering empty grids (`0×0`, `0×5`, `5×0`, `slices=0`), degenerate grids (`1×1`, `1×2`, `2×1`, `2×2`, `3×3`), exact 64-bit word boundaries (`63, 64, 65, 127, 128, 129`), multi-block dirty bitsets (`dblocks > 1`: `cols = 4095, 4096, 4097, 4160, 8192`), diagonal stripes crossing bit-63/bit-0 seams, multi-slice `ThreadPool` path (`n >= 262144, slices >= 2`), and exact `vc_reader/tests/cpp/test_native_thinning.cpp` contracts (45 randomized trials, idempotence, subset property, border preservation, single-vs-batch parity, exception contracts).
3. **Strict compiler & sanitizer verification**:
   - **Zero warnings** under `clang++ -std=c++20 -O3 -Wall -Wextra -Werror -Wpedantic -Wconversion` AND `-std=c++23`.
   - **Zero errors** under **AddressSanitizer + UndefinedBehaviorSanitizer** (`-fsanitize=address,undefined -fno-sanitize-recover=all`).
4. **Scope & CMake**: Single-file change (`vc_reader/src/cpp/thinning/skeleton.cpp`), zero new dependencies (`vc_reader_thinning` already links `vc_reader::headers` and compiles `components/label.cpp` with `../thread_pool.hpp`), CUDA `kernels.cu` and `rules.hpp` untouched.

### Limitations / CI Note

Standalone local verification compiled the patched `skeleton.cpp` with a minimal header shim for `vcr::ThreadPool`/`vcr::StaticPool` matching `vc_reader/src/cpp/thread_pool.hpp` without building the full `vc_reader` CMake/nanobind/CUDA targets locally. Full repository CI (`test_native_thinning`, `test_thinning.py`) covers integration across Linux/macOS/Windows and CUDA parity.

### AI Disclosure

Implemented, bit-exactness audited, sanitizer-verified, and benchmarked on real synchrotron CT volumes with AI coding assistance; all math invariants, edge cases, and real-data benchmark measurements were independently verified.
