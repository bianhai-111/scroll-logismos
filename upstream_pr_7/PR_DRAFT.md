# Upstream PR #7 Draft — `ScrollPrize/villa` (`lasagna/preprocess_cos_omezarr.py`)

- **Branch (pushed to fork)**: `bianhai-111/villa:fix/lasagna-pred-dt-uint8-mask` (`1e1e849`)
- **Patch file**: `fix_lasagna_pred_dt_uint8_mask.patch`
- **Closes**: `ScrollPrize/villa#3069`
- **PR Slot Status**: Ready to open immediately once one of `#3167–#3169` merges (respecting 3-open-PR limit).
- **Conflict check**: Zero overlap with open PR `#3196` (which fixes `#3195` writer shutdown `stop_evt` lines 1065–1075).

## Summary
- Fixes `#3069`: in `_compute_pred_dt_slab` (`lasagna/preprocess_cos_omezarr.py`), `_edt_reader_proc` wrote binary masks into shared memory as `uint8` (`0`/`1`), and `_compute_pred_dt_slab` uploaded them as `uint8` and ran `cnd.distance_transform_edt(~m_gpu)`. Bitwise inversion `~uint8` maps `0 -> 255` and `1 -> 254` (every voxel nonzero), causing CuPy EDT to saturate every off-surface voxel to `80` (`128 - 48`).
- Stores and uploads the input shared-memory ring buffer as `bool_` (1 byte/voxel, matching the existing comment `# Allocate shared memory slots (input bool + output uint8)` and the 2D reference `_compute_pred_dt_channel`), and enforces `m_bool = m_gpu.astype(cp.bool_, copy=False)` before `~m_bool`.
- Adds a deterministic CPU-runnable regression test (`PredDtSlabEncodingTests.test_compute_pred_dt_slab_uses_boolean_mask_for_outside_edt`) in `lasagna/tests/test_preprocess_cos_omezarr.py`:
  - **On `origin/main` (`9ee16eb`)**: FAILS reproducing `#3069` (`31,744 / 32,768` = `96.9%` voxels saturated at constant `80`).
  - **With patch**: PASSES (`0.58s`) with bit-exact agreement against `_compute_pred_dt_channel`.
