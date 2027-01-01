# Upstream PR #8 Draft — `ScrollPrize/villa` (`spiral-fitting/tracks.py` & `track_graph.py`)

- **Branch (pushed to fork)**: `bianhai-111/villa:fix/spiral-fitting-track-exclusion-split` (`9260560`)
- **Patch file**: `fix_spiral_fitting_track_exclusion_split.patch`
- **Related Issue**: `ScrollPrize/villa#3174` (root geometric corruption whenever `track_exclusion_radius > 0`)
- **PR Slot Status**: Ready to open immediately once a slot opens (after PR #5, #6, #7).

## Summary
When `prepare_main_phase_tracks` runs with `exclusion_radius > 0`, removing points near verified anchors currently suffers from three silent geometry/sampling bugs:
1. **Interior gap bridging**: `compact_zyx_np = flat_zyx_np[keep_np]` stitches disconnected prefixes and suffixes of a carved track directly together as consecutive polyline vertices. `_build_resampled_track_bundle` then linearly interpolates synthetic training points straight across the excluded anchor sphere (and across neighboring windings).
2. **Singleton bridging**: two isolated surviving points separated by excluded middle points (`[True, False, True]`) satisfy `new_lengths >= 2` and survive as a bogus 2-point chord jumping across the excluded region.
3. **Stale pre-clip arclengths**: `finish_prepared` assigns `arclengths[surviving_indices]` (computed before exclusion), distorting `length_bin_weights` sampling on clipped tracks.

## Fix
- Vectorized $O(N)$ contiguous-run splitting in `spiral-fitting/tracks.py` (`prepare_main_phase_tracks`): splits tracks at excluded points into contiguous kept runs (`len >= 2`), drops isolated singletons, and recomputes exact post-clip polyline arclengths.
- Extends `TrackGraph.clipped_csr` with an optional backward-compatible `old_point_to_output_row` mapping and stable CSR row-sort so crossings on every surviving split fragment remap accurately to their respective output row and local index.
- Adds `TrackExclusionSplittingTests` in `spiral-fitting/tests/test_vram_reductions.py`:
  - **On `origin/main` (`9ee16eb`)**: FAILS (`[14, 2, 11, 11] != [7, 7, 11, 11]`), proving interior gap bridging and singleton bridging.
  - **With patch**: PASSES (`0.08s`), confirming exact split lengths, exact post-clip arclengths, zero resampled points inside the excluded radius, and 4/4 crossing preservation across split fragments.
