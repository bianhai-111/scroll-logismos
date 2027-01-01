#!/usr/bin/env python3
"""ScrollLOGISMOS v2.1 — Unified VC3D-Compatible CLI.

Subcommands:
  recto-snap     Repair folds, jumps, wide missing stripes, and off-recto drift on a single
                 VC3D `.tifxyz` surface using local CT `.npy` or live AWS S3 OME-Zarr streaming.
  tile-snap      Overlap-add tiled streaming S3 CT refinement for large multi-column or
                 whole-scroll `.tifxyz` surfaces with raised-cosine feathering (0 tile seams,
                 bounded RAM, $0 GPU).
  coupled-repair Jointly optimize K>=2 overlapping `.tifxyz` wraps with exact coupled
                 Wu-Chen / LOGISMOS s-t min-cut non-crossing separation.
  winding-audit  Global Bombe BFS + Z3 MaxSMT winding consistency, sheet-switch, and
                 duplicate-wrap auditor across a multi-wrap `.tifxyz` bundle.
  fetch-ct       Stream a minimal 3D CT ROI from anonymous AWS S3 OME-Zarr into `.npy` + `.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

CLI_DIR = Path(__file__).resolve().parent
REPO_ROOT = CLI_DIR.parent
if str(CLI_DIR) not in sys.path:
    sys.path.insert(0, str(CLI_DIR))

from s3_zarr import RemoteZarrReader
from tifxyz_io import (
    compute_ct_physics,
    compute_geom_metrics,
    load_tifxyz,
    manifold_normals,
    render_before_after_ct,
    save_tifxyz,
)
from winding_surgeon import audit_winding_bundle


def default_binary() -> Path:
    cand = REPO_ROOT / "build" / "scroll_logismos"
    if cand.exists():
        return cand
    raise FileNotFoundError(f"Compiled engine not found at {cand}. Run `make` in {REPO_ROOT} first.")


def _load_or_stream_ct(args: argparse.Namespace, fallback_xyz: tuple[float, float, float]) -> tuple[np.ndarray, tuple[float, float, float]]:
    if getattr(args, "ct_npy", "") and getattr(args, "ct_meta", ""):
        ct = np.load(args.ct_npy)
        cmeta = json.loads(Path(args.ct_meta).read_text(encoding="utf-8"))
        oz, oy, ox = cmeta["origin_zyx"]
        return ct, (float(oz), float(oy), float(ox))
    if not getattr(args, "volume_prefix", ""):
        raise ValueError("Provide either (--ct-npy and --ct-meta) OR --volume-prefix for AWS S3 streaming.")
    if getattr(args, "center_xyz", ""):
        cx, cy, cz = [float(v) for v in args.center_xyz.split(",")]
    else:
        cx, cy, cz = fallback_xyz
    cdir_arg = getattr(args, "cache_dir", "")
    if cdir_arg and str(cdir_arg).lower() == "none":
        cache_dir = None
    elif cdir_arg:
        cache_dir = Path(cdir_arg)
    else:
        cache_dir = REPO_ROOT / ".zarr_cache" / Path(args.volume_prefix).name
    reader = RemoteZarrReader(args.volume_prefix, level=getattr(args, "level", 0), cache_dir=cache_dir)
    oz = max(0, int(round(cz)) - args.dz)
    oy = max(0, int(round(cy)) - args.dxy)
    ox = max(0, int(round(cx)) - args.dxy)
    ct = reader.read_roi(
        oz, min(reader.shape[0], oz + 2 * args.dz),
        oy, min(reader.shape[1], oy + 2 * args.dxy),
        ox, min(reader.shape[2], ox + 2 * args.dxy),
        max_chunks=getattr(args, "max_chunks", 32),
    )
    return ct, (float(oz), float(oy), float(ox))


def cmd_recto_snap(args: argparse.Namespace) -> int:
    engine = Path(args.bin) if args.bin else default_binary()
    mesh_dir = Path(args.mesh)
    out_dir = Path(args.out)
    x, y, z, meta = load_tifxyz(mesh_dir)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x > 0) & (y > 0) & (z > 0)
    du = np.sqrt((x[:, 1:] - x[:, :-1]) ** 2 + (y[:, 1:] - y[:, :-1]) ** 2 + (z[:, 1:] - z[:, :-1]) ** 2)
    dv = np.sqrt((x[1:, :] - x[:-1, :]) ** 2 + (y[1:, :] - y[:-1, :]) ** 2 + (z[1:, :] - z[:-1, :]) ** 2)
    med_u = float(np.median(du[valid[:, 1:] & valid[:, :-1]])) if (valid[:, 1:] & valid[:, :-1]).any() else 20.0
    med_v = float(np.median(dv[valid[1:, :] & valid[:-1, :]])) if (valid[1:, :] & valid[:-1, :]).any() else 20.0

    rr, cc = np.where(valid)
    mid = len(rr) // 2
    fallback_xyz = (float(x[rr[mid], cc[mid]]), float(y[rr[mid], cc[mid]]), float(z[rr[mid], cc[mid]]))
    ct, (oz, oy, ox) = _load_or_stream_ct(args, fallback_xyz)

    H, W = x.shape
    Z, Y, X = ct.shape
    mesh_in = np.stack([x, y, z], axis=0)[None].astype(np.float32)
    mask_in = valid[None].astype(np.uint8)

    with tempfile.TemporaryDirectory(prefix="scroll_logismos_") as td:
        tdir = Path(td)
        (tdir / "meta.txt").write_text(f"{H} {W} {Z} {Y} {X} {oz:.3f} {oy:.3f} {ox:.3f} {med_u:.4f} {med_v:.4f} 1\n")
        np.ascontiguousarray(ct, dtype=np.uint8).tofile(tdir / "ct.u8")
        np.ascontiguousarray(mesh_in, dtype=np.float32).tofile(tdir / "mesh_in.f32")
        np.ascontiguousarray(mask_in, dtype=np.uint8).tofile(tdir / "mask_in.u8")
        out_f32 = tdir / "mesh_out.f32"
        t0 = time.perf_counter()
        subprocess.run([str(engine), str(tdir), str(out_f32)], check=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        mesh_out = np.fromfile(out_f32, dtype=np.float32).reshape(1, 3, H, W)

    save_tifxyz(out_dir, mesh_out[0, 0], mesh_out[0, 1], mesh_out[0, 2], meta)
    g_before = compute_geom_metrics(mesh_in[0], med_u, med_v)
    g_after = compute_geom_metrics(mesh_out[0], med_u, med_v)
    ph_before = compute_ct_physics(mesh_in[0], ct, (oz, oy, ox))
    ph_after = compute_ct_physics(mesh_out[0], ct, (oz, oy, ox))

    proof_png = out_dir / "before_after_ct_xy.png"
    render_before_after_ct(
        mesh_dir.name, ct, (oz, oy, ox), mesh_in, mesh_out, proof_png,
        subtitle_before=f"Jumps={g_before['jumps']} | Contrast={ph_before['two_sided_contrast']:.1f} | Air={ph_before['air_frac']*100:.1f}%",
        subtitle_after=f"Jumps={g_after['jumps']} | Contrast={ph_after['two_sided_contrast']:.1f} | Air={ph_after['air_frac']*100:.1f}% ({elapsed_ms:.0f}ms)",
    )
    report = {
        "engine": str(engine),
        "elapsed_ms": round(elapsed_ms, 2),
        "input_mesh": str(mesh_dir),
        "output_mesh": str(out_dir),
        "proof_png": str(proof_png),
        "geometry_before": g_before,
        "geometry_after": g_after,
        "ct_physics_before": ph_before,
        "ct_physics_after": ph_after,
    }
    (out_dir / "repair_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def _parse_range(spec: str, limit: int) -> tuple[int, int]:
    if not spec:
        return 0, limit
    a_s, b_s = spec.split(":")
    a = max(0, int(a_s)) if a_s else 0
    b = min(limit, int(b_s)) if b_s else limit
    if a >= b:
        raise ValueError(f"Invalid slice range '{spec}' for dimension {limit}")
    return a, b


def _cosine_window_1d(length: int, fade_lo: int, fade_hi: int) -> np.ndarray:
    w = np.ones(length, dtype=np.float32)
    if fade_lo > 0:
        n = min(fade_lo, length)
        t = (np.arange(n, dtype=np.float32) + 0.5) / float(n)
        w[:n] *= 0.5 * (1.0 - np.cos(np.pi * t))
    if fade_hi > 0:
        n = min(fade_hi, length)
        t = (np.arange(n, dtype=np.float32) + 0.5) / float(n)
        w[length - n :] *= 0.5 * (1.0 - np.cos(np.pi * t[::-1]))
    return np.maximum(w, 1e-4)


def cmd_tile_snap(args: argparse.Namespace, shared_reader: RemoteZarrReader | None = None) -> int:
    """Overlap-add streaming tiled whole-surface CT refinement with raised-cosine feathering."""
    engine = Path(args.bin) if args.bin else default_binary()
    mesh_dir = Path(args.mesh)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    x, y, z, meta = load_tifxyz(mesh_dir)
    H_orig, W_orig = x.shape
    r0_orig, r1_orig = _parse_range(args.row_range, H_orig)
    c0_orig, c1_orig = _parse_range(args.col_range, W_orig)

    up = max(1, int(args.upsample))
    out_meta = dict(meta)
    if up > 1:
        # Sub-grid crinkle-resolving upsampling on the selected ROI (100% VC3D-compliant scale update!)
        sx = x[r0_orig:r1_orig, c0_orig:c1_orig]
        sy = y[r0_orig:r1_orig, c0_orig:c1_orig]
        sz = z[r0_orig:r1_orig, c0_orig:c1_orig]
        sv = (np.isfinite(sx) & np.isfinite(sy) & np.isfinite(sz) & (sx > 0) & (sy > 0) & (sz > 0)).astype(np.float32)
        Hu = (sx.shape[0] - 1) * up + 1
        Wu = (sx.shape[1] - 1) * up + 1
        rg = np.linspace(0, sx.shape[0] - 1, Hu, dtype=np.float32)
        cg = np.linspace(0, sx.shape[1] - 1, Wu, dtype=np.float32)
        rr, cc = np.meshgrid(rg, cg, indexing="ij")
        v_up = map_coordinates(sv, [rr, cc], order=1, mode="nearest") > 0.99
        x = np.where(v_up, map_coordinates(sx, [rr, cc], order=1, mode="nearest"), -1.0).astype(np.float32)
        y = np.where(v_up, map_coordinates(sy, [rr, cc], order=1, mode="nearest"), -1.0).astype(np.float32)
        z = np.where(v_up, map_coordinates(sz, [rr, cc], order=1, mode="nearest"), -1.0).astype(np.float32)
        if isinstance(out_meta.get("scale"), list) and len(out_meta["scale"]) == 2:
            out_meta["scale"] = [float(out_meta["scale"][0]) * up, float(out_meta["scale"][1]) * up]
        H, W = x.shape
        r0, r1, c0, c1 = 0, H, 0, W
    else:
        H, W = H_orig, W_orig
        r0, r1, c0, c1 = r0_orig, r1_orig, c0_orig, c1_orig

    valid_all = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x > 0) & (y > 0) & (z > 0)
    du = np.sqrt((x[:, 1:] - x[:, :-1]) ** 2 + (y[:, 1:] - y[:, :-1]) ** 2 + (z[:, 1:] - z[:, :-1]) ** 2)
    dv = np.sqrt((x[1:, :] - x[:-1, :]) ** 2 + (y[1:, :] - y[:-1, :]) ** 2 + (z[1:, :] - z[:-1, :]) ** 2)
    med_u = float(np.median(du[valid_all[:, 1:] & valid_all[:, :-1]])) if (valid_all[:, 1:] & valid_all[:, :-1]).any() else (20.0 / up)
    med_v = float(np.median(dv[valid_all[1:, :] & valid_all[:-1, :]])) if (valid_all[1:, :] & valid_all[:-1, :]).any() else (20.0 / up)

    tr_sz = int(args.tile_rows) * up
    tc_sz = int(args.tile_cols) * up
    ov = int(args.overlap) * up
    step_r = max(1, tr_sz - ov)
    step_c = max(1, tc_sz - ov)

    def _tile_starts(lo: int, hi: int, sz: int, st: int) -> list[tuple[int, int]]:
        if hi - lo <= sz:
            return [(lo, hi)]
        starts = list(range(lo, hi - sz + 1, st))
        if starts[-1] + sz < hi:
            starts.append(hi - sz)
        return [(s, min(hi, s + sz)) for s in starts]

    r_tiles = _tile_starts(r0, r1, tr_sz, step_r)
    c_tiles = _tile_starts(c0, c1, tc_sz, step_c)

    if shared_reader is not None:
        reader = shared_reader
    else:
        if args.cache_dir and str(args.cache_dir).lower() == "none":
            cache_dir = None
        elif args.cache_dir:
            cache_dir = Path(args.cache_dir)
        else:
            cache_dir = REPO_ROOT / ".zarr_cache" / Path(args.volume_prefix).name
        reader = RemoteZarrReader(args.volume_prefix, level=args.level, cache_dir=cache_dir)

    mesh_in = np.stack([x, y, z], axis=0).astype(np.float32)
    cpp_extra_flags: list[str] = []
    if getattr(args, "search_vox", 0.0) > 0.0:
        cpp_extra_flags += ["--search-vox", f"{args.search_vox:.2f}"]
    if getattr(args, "delta_smooth", 0) > 0:
        cpp_extra_flags += ["--delta-smooth", str(int(args.delta_smooth))]
    if getattr(args, "crinkle", False):
        cpp_extra_flags.append("--crinkle")

    n_passes = max(1, int(getattr(args, "passes", 1)))
    cur_mesh = mesh_in.copy()
    cur_valid = valid_all.copy()
    tile_logs = []
    t_wall0 = time.perf_counter()
    cpp_ms_total = 0.0
    ct_pad = int(args.ct_pad)

    for pass_idx in range(n_passes):
        # On subsequent fine-tuning passes, tighten search radius (0.4x, <=4.0 vox) so Pass 2
        # refines the caught sheet without wandering across adjacent wraps!
        pass_flags: list[str] = []
        base_sv = getattr(args, "search_vox", 0.0)
        if base_sv > 0.0:
            sv_p = base_sv if pass_idx == 0 else min(4.0, max(2.5, 0.40 * base_sv))
            pass_flags += ["--search-vox", f"{sv_p:.2f}"]
        elif pass_idx > 0:
            pass_flags += ["--search-vox", "3.50"]
        if getattr(args, "delta_smooth", 0) > 0:
            ds_p = int(args.delta_smooth) if pass_idx == 0 else max(2, int(args.delta_smooth) - 1)
            pass_flags += ["--delta-smooth", str(ds_p)]
        if getattr(args, "crinkle", False):
            pass_flags.append("--crinkle")

        acc_delta = np.zeros_like(cur_mesh, dtype=np.float64)
        acc_weight = np.zeros((H, W), dtype=np.float64)
        next_valid = cur_valid.copy()
        pass_logs = []

        for ti, (ra, rb) in enumerate(r_tiles):
            for tj, (ca, cb) in enumerate(c_tiles):
                sub_in = cur_mesh[:, ra:rb, ca:cb]
                sub_v = cur_valid[ra:rb, ca:cb]
                if int(sub_v.sum()) < 16:
                    continue

                xs, ys, zs = sub_in[0][sub_v], sub_in[1][sub_v], sub_in[2][sub_v]
                oz0 = max(0, int(np.floor(zs.min())) - ct_pad)
                oz1 = min(reader.shape[0], int(np.ceil(zs.max())) + ct_pad + 1)
                oy0 = max(0, int(np.floor(ys.min())) - ct_pad)
                oy1 = min(reader.shape[1], int(np.ceil(ys.max())) + ct_pad + 1)
                ox0 = max(0, int(np.floor(xs.min())) - ct_pad)
                ox1 = min(reader.shape[2], int(np.ceil(xs.max())) + ct_pad + 1)

                ct_tile = reader.read_roi(oz0, oz1, oy0, oy1, ox0, ox1, max_chunks=args.max_chunks)
                Ht, Wt = rb - ra, cb - ca
                Zt, Yt, Xt = ct_tile.shape

                with tempfile.TemporaryDirectory(prefix="scroll_logismos_tile_") as td:
                    tdir = Path(td)
                    (tdir / "meta.txt").write_text(f"{Ht} {Wt} {Zt} {Yt} {Xt} {oz0:.3f} {oy0:.3f} {ox0:.3f} {med_u:.4f} {med_v:.4f} 1\n")
                    np.ascontiguousarray(ct_tile, dtype=np.uint8).tofile(tdir / "ct.u8")
                    np.ascontiguousarray(sub_in[None], dtype=np.float32).tofile(tdir / "mesh_in.f32")
                    np.ascontiguousarray(sub_v[None].astype(np.uint8), dtype=np.uint8).tofile(tdir / "mask_in.u8")
                    out_f = tdir / "out.f32"
                    t0 = time.perf_counter()
                    subprocess.run([str(engine), str(tdir), str(out_f), *pass_flags], check=True)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    cpp_ms_total += dt_ms
                    sub_out = np.fromfile(out_f, dtype=np.float32).reshape(1, 3, Ht, Wt)[0]

                # Raised-cosine feathering ONLY on interior shared tile borders (outer ROI edges keep weight 1.0)
                wr = _cosine_window_1d(Ht, ov if ti > 0 else 0, ov if ti < len(r_tiles) - 1 else 0)
                wc = _cosine_window_1d(Wt, ov if tj > 0 else 0, ov if tj < len(c_tiles) - 1 else 0)
                wt2d = wr[:, None] * wc[None, :]

                out_v = np.isfinite(sub_out[0]) & np.isfinite(sub_out[1]) & np.isfinite(sub_out[2]) & (sub_out[0] > 0) & (sub_out[1] > 0) & (sub_out[2] > 0)
                both_v = sub_v & out_v
                if both_v.any():
                    delta = sub_out - sub_in
                    for d in range(3):
                        acc_delta[d, ra:rb, ca:cb][both_v] += wt2d[both_v] * delta[d][both_v]
                    acc_weight[ra:rb, ca:cb][both_v] += wt2d[both_v]

                hole_v = (~sub_v) & out_v
                if hole_v.any():
                    for d in range(3):
                        acc_delta[d, ra:rb, ca:cb][hole_v] += wt2d[hole_v] * sub_out[d][hole_v]
                    acc_weight[ra:rb, ca:cb][hole_v] += wt2d[hole_v]
                    next_valid[ra:rb, ca:cb] |= hole_v

                ph_b = compute_ct_physics(sub_in, ct_tile, (float(oz0), float(oy0), float(ox0)))
                ph_a = compute_ct_physics(sub_out, ct_tile, (float(oz0), float(oy0), float(ox0)))
                pass_logs.append({
                    "pass": pass_idx + 1,
                    "tile": [ti, tj],
                    "rc": [ra, rb, ca, cb],
                    "ct_shape": [Zt, Yt, Xt],
                    "cpp_ms": round(dt_ms, 2),
                    "contrast_before_after": [ph_b["two_sided_contrast"], ph_a["two_sided_contrast"]],
                    "air_before_after": [ph_b["air_frac"], ph_a["air_frac"]],
                })

        has_w = acc_weight > 0.0
        upd_valid = has_w & cur_valid
        for d in range(3):
            cur_mesh[d, upd_valid] = cur_mesh[d, upd_valid] + (acc_delta[d, upd_valid] / acc_weight[upd_valid]).astype(np.float32)
        upd_hole = has_w & (~cur_valid) & next_valid
        for d in range(3):
            cur_mesh[d, upd_hole] = (acc_delta[d, upd_hole] / acc_weight[upd_hole]).astype(np.float32)
        cur_valid = next_valid
        tile_logs = pass_logs

    mesh_out = cur_mesh

    save_tifxyz(out_dir, mesh_out[0], mesh_out[1], mesh_out[2], out_meta)
    g_before = compute_geom_metrics(mesh_in[:, r0:r1, c0:c1], med_u, med_v)
    g_after = compute_geom_metrics(mesh_out[:, r0:r1, c0:c1], med_u, med_v)
    wall_sec = time.perf_counter() - t_wall0

    report = {
        "engine": str(engine),
        "mode": "tile-snap",
        "volume_prefix": args.volume_prefix,
        "region_rc": [r0, r1, c0, c1],
        "tiles_processed": len(tile_logs),
        "vertices_refined": int(has_w.sum()),
        "cpp_total_ms": round(cpp_ms_total, 2),
        "wall_total_sec": round(wall_sec, 2),
        "s3_chunk_fetches": reader.chunk_fetches,
        "s3_chunk_cache_hits": reader.chunk_cache_hits,
        "geometry_before": g_before,
        "geometry_after": g_after,
        "mean_tile_contrast_before_after": [
            round(float(np.mean([t["contrast_before_after"][0] for t in tile_logs])), 3) if tile_logs else 0.0,
            round(float(np.mean([t["contrast_before_after"][1] for t in tile_logs])), 3) if tile_logs else 0.0,
        ],
        "mean_tile_air_before_after": [
            round(float(np.mean([t["air_before_after"][0] for t in tile_logs])), 4) if tile_logs else 0.0,
            round(float(np.mean([t["air_before_after"][1] for t in tile_logs])), 4) if tile_logs else 0.0,
        ],
        "tiles": tile_logs,
        "output_mesh": str(out_dir),
    }
    (out_dir / "tile_snap_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "tiles"}, indent=2))
    return 0


def cmd_coupled_repair(args: argparse.Namespace) -> int:
    """Align K>=2 overlapping wraps on a monotonic branch inside CT ROI and jointly optimize."""
    engine = Path(args.bin) if args.bin else default_binary()
    mesh_dirs = [Path(m) for m in args.meshes]
    if len(mesh_dirs) < 2:
        raise ValueError("coupled-repair requires at least 2 overlapping .tifxyz meshes.")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    wraps = []
    for md in mesh_dirs:
        x, y, z, _ = load_tifxyz(md)
        v = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x > 0) & (y > 0) & (z > 0)
        wraps.append((md.name, np.stack([x, y, z], axis=0).astype(np.float32), v))

    # Pick middle wrap as parametric reference
    ref_idx = len(wraps) // 2
    _, m_ref, v_ref = wraps[ref_idx]
    rr0, cc0 = np.where(v_ref)
    mid = len(rr0) // 2
    fallback_xyz = (float(m_ref[0, rr0[mid], cc0[mid]]), float(m_ref[1, rr0[mid], cc0[mid]]), float(m_ref[2, rr0[mid], cc0[mid]]))
    ct, (oz, oy, ox) = _load_or_stream_ct(args, fallback_xyz)
    Z, Y, X = ct.shape

    in_b = (
        v_ref
        & (m_ref[2] >= oz + 6) & (m_ref[2] < oz + Z - 6)
        & (m_ref[1] >= oy + 20) & (m_ref[1] < oy + Y - 20)
        & (m_ref[0] >= ox + 20) & (m_ref[0] < ox + X - 20)
    )
    rr, cc = np.where(in_b)
    if rr.size < 16:
        raise RuntimeError("Reference wrap has too few valid cells inside the selected CT ROI.")
    ref_m = m_ref[:, int(rr.min()) : int(rr.max()) + 1, int(cc.min()) : int(cc.max()) + 1]
    ref_v = v_ref[int(rr.min()) : int(rr.max()) + 1, int(cc.min()) : int(cc.max()) + 1]

    # Crop to longest monotonic branch (normal cos > 0.65) to avoid 180-deg hairpin cross-talk
    n_raw = manifold_normals(ref_m, ref_v.astype(np.uint8))
    W0 = ref_v.shape[1]
    col_n = np.zeros((3, W0), dtype=np.float32)
    for c in range(W0):
        vc = ref_v[:, c]
        if vc.sum() >= 2:
            nc = np.median(n_raw[:, vc, c], axis=1)
            nl = np.linalg.norm(nc)
            if nl > 1e-4:
                col_n[:, c] = nc / nl
    best_span = (0, W0 - 1)
    best_len = -1
    for cs in range(W0):
        if np.linalg.norm(col_n[:, cs]) < 0.5:
            continue
        ce = cs
        while ce + 1 < W0 and np.linalg.norm(col_n[:, ce + 1]) > 0.5 and float(np.dot(col_n[:, ce + 1], col_n[:, cs])) > 0.65:
            ce += 1
        if ce - cs > best_len:
            best_len = ce - cs
            best_span = (cs, ce)
    ref_m = ref_m[:, :, best_span[0] : best_span[1] + 1]
    ref_v = ref_v[:, best_span[0] : best_span[1] + 1]

    H0, W0 = ref_v.shape
    H, W = max(14, min(26, H0 * 2)), max(16, min(32, W0 * 2))
    rg = np.linspace(0, H0 - 1, H, dtype=np.float32)
    cg = np.linspace(0, W0 - 1, W, dtype=np.float32)
    rr_g, cc_g = np.meshgrid(rg, cg, indexing="ij")
    ref_sheet = np.stack([map_coordinates(ref_m[d], [rr_g, cc_g], order=1, mode="nearest") for d in range(3)], axis=0)
    ref_vm = (map_coordinates(ref_v.astype(np.float32), [rr_g, cc_g], order=1, mode="nearest") > 0.95).astype(np.uint8)
    n_ref = manifold_normals(ref_sheet, ref_vm)

    aligned = []
    common_v = ref_vm.copy()
    q = ref_sheet.reshape(3, -1).T
    nq = n_ref.reshape(3, -1).T

    for idx_w, (wname, mw, vw) in enumerate(wraps):
        if idx_w == ref_idx:
            aligned.append((0.0, wname, ref_sheet))
            continue
        ib = (
            vw
            & (mw[2] >= oz - 40) & (mw[2] < oz + Z + 40)
            & (mw[1] >= oy - 60) & (mw[1] < oy + Y + 60)
            & (mw[0] >= ox - 60) & (mw[0] < ox + X + 60)
        )
        sr, sc = np.where(ib)
        if sr.size < 8:
            raise RuntimeError(f"Wrap {wname} does not overlap the selected CT ROI.")
        sub = mw[:, max(0, int(sr.min()) - 1) : min(vw.shape[0], int(sr.max()) + 2), max(0, int(sc.min()) - 1) : min(vw.shape[1], int(sc.max()) + 2)]
        sv = vw[max(0, int(sr.min()) - 1) : min(vw.shape[0], int(sr.max()) + 2), max(0, int(sc.min()) - 1) : min(vw.shape[1], int(sc.max()) + 2)]
        sh, sw = sv.shape
        ug, vg = np.meshgrid(np.linspace(0, sh - 1, max(8, (sh - 1) * 4 + 1), dtype=np.float32), np.linspace(0, sw - 1, max(8, (sw - 1) * 4 + 1), dtype=np.float32), indexing="ij")
        v_up = map_coordinates(sv.astype(np.float32), [ug, vg], order=1, mode="nearest") > 0.99
        pts = np.stack([map_coordinates(sub[d], [ug, vg], order=1, mode="nearest")[v_up] for d in range(3)], axis=1)
        tree = cKDTree(pts)
        dists, idxs = tree.query(q, k=20)

        def pick(sign: float):
            out_q = np.zeros_like(q, dtype=np.float32)
            vm_q = np.zeros(q.shape[0], dtype=np.uint8)
            for i in range(q.shape[0]):
                cands = pts[idxs[i]]
                diff = cands - q[i]
                proj = np.sum(diff * nq[i], axis=1) * sign
                lat = np.linalg.norm(diff - np.outer(proj * sign, nq[i]), axis=1)
                ok = (proj >= 6.0) & (dists[i] <= 55.0) & (lat <= 20.0)
                if ok.any():
                    cids = np.where(ok)[0]
                    out_q[i] = cands[cids[int(np.argmin(dists[i, cids]))]]
                    vm_q[i] = 1
                else:
                    out_q[i] = cands[0]
            return out_q.T.reshape(3, H, W).astype(np.float32), vm_q.reshape(H, W)

        sp, vp = pick(+1.0)
        sn, vn = pick(-1.0)
        sh_w, vm_w = (sp, vp) if vp.sum() >= vn.sum() else (sn, vn)
        common_v &= vm_w
        med_p = float(np.median(np.sum((sh_w - ref_sheet) * n_ref, axis=0)[vm_w > 0])) if vm_w.any() else 0.0
        aligned.append((med_p, wname, sh_w))

    aligned.sort(key=lambda t: t[0])
    # Mask out any mismatched alignment cells where adjacent aligned sheets invert on the border
    n_ord = n_ref if float(np.median(np.sum((aligned[-1][2] - aligned[0][2]) * n_ref, axis=0)[common_v > 0])) >= 0 else -n_ref
    for k in range(len(aligned) - 1):
        gap_k = np.sum((aligned[k + 1][2] - aligned[k][2]) * n_ord, axis=0)
        common_v &= (gap_k >= 4.0).astype(np.uint8)
    # Trim to clean contiguous high-validity core rectangle (prevents outer-corner NaN/-1 fallback)
    vr_ok = np.where(common_v.mean(axis=1) >= 0.80)[0]
    vc_ok = np.where(common_v.mean(axis=0) >= 0.80)[0]
    if vr_ok.size < 4 or vc_ok.size < 4:
        vr_ok, vc_ok = np.where(common_v > 0)
        if vr_ok.size < 16:
            raise RuntimeError("Insufficient shared overlap across all input wraps in this ROI.")
    ra, rb = int(vr_ok.min()), int(vr_ok.max()) + 1
    ca, cb = int(vc_ok.min()), int(vc_ok.max()) + 1
    # Shrink edges if any border cell is invalid so the coupled sub-grid has 100% valid support
    sub_v = common_v[ra:rb, ca:cb]
    while sub_v.shape[0] > 6 and sub_v[0].mean() < 1.0:
        ra += 1; sub_v = common_v[ra:rb, ca:cb]
    while sub_v.shape[0] > 6 and sub_v[-1].mean() < 1.0:
        rb -= 1; sub_v = common_v[ra:rb, ca:cb]
    while sub_v.shape[1] > 6 and sub_v[:, 0].mean() < 1.0:
        ca += 1; sub_v = common_v[ra:rb, ca:cb]
    while sub_v.shape[1] > 6 and sub_v[:, -1].mean() < 1.0:
        cb -= 1; sub_v = common_v[ra:rb, ca:cb]

    sheets_in = np.stack([sh[:, ra:rb, ca:cb] for _, _, sh in aligned], axis=0).astype(np.float32)
    masks = np.stack([common_v[ra:rb, ca:cb]] * len(aligned), axis=0).astype(np.uint8)
    K, _, Hc, Wc = sheets_in.shape
    du = np.linalg.norm(sheets_in[0, :, :, 1:] - sheets_in[0, :, :, :-1], axis=0)
    dv = np.linalg.norm(sheets_in[0, :, 1:, :] - sheets_in[0, :, :-1, :], axis=0)
    med_u, med_v = float(np.median(du)), float(np.median(dv))

    with tempfile.TemporaryDirectory(prefix="scroll_logismos_k_") as td:
        tdir = Path(td)
        (tdir / "meta.txt").write_text(f"{Hc} {Wc} {Z} {Y} {X} {oz:.3f} {oy:.3f} {ox:.3f} {med_u:.4f} {med_v:.4f} {K}\n")
        np.ascontiguousarray(ct, dtype=np.uint8).tofile(tdir / "ct.u8")
        np.ascontiguousarray(sheets_in, dtype=np.float32).tofile(tdir / "mesh_in.f32")
        np.ascontiguousarray(masks, dtype=np.uint8).tofile(tdir / "mask_in.u8")
        out_f = tdir / "out.f32"
        t0 = time.perf_counter()
        subprocess.run([str(engine), str(tdir), str(out_f)], check=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        sheets_out = np.fromfile(out_f, dtype=np.float32).reshape(K, 3, Hc, Wc)

    n_chk = manifold_normals(sheets_out[K // 2], masks[K // 2])
    if float(np.median(np.sum((sheets_out[-1] - sheets_out[0]) * n_chk, axis=0)[masks[0] > 0])) < 0:
        n_chk = -n_chk

    def check_gaps(sh):
        gaps, cross = [], 0
        for k in range(K - 1):
            vb = (masks[k] > 0) & (masks[k + 1] > 0) & (sh[k, 0] > 0) & (sh[k + 1, 0] > 0)
            g = np.sum((sh[k + 1] - sh[k]) * n_chk, axis=0)[vb]
            gaps.append([round(float(g.min()), 2), round(float(np.median(g)), 2), round(float(g.max()), 2)])
            cross += int((g < 3.0).sum())
        return gaps, cross

    gaps_in, cross_in = check_gaps(sheets_in)
    gaps_out, cross_out = check_gaps(sheets_out)
    ph_in = [compute_ct_physics(sheets_in[k], ct, (oz, oy, ox)) for k in range(K)]
    ph_out = [compute_ct_physics(sheets_out[k], ct, (oz, oy, ox)) for k in range(K)]

    np.save(out_dir / "coupled_sheets_out.npy", sheets_out)
    proof_png = out_dir / "coupled_before_after_ct_xy.png"
    render_before_after_ct(
        f"Coupled K={K} ({', '.join(w for _, w, _ in aligned)})",
        ct, (oz, oy, ox), sheets_in, sheets_out, proof_png,
        subtitle_before=f"Crossings={cross_in} | Contrast={np.mean([p['two_sided_contrast'] for p in ph_in]):.1f}",
        subtitle_after=f"Crossings={cross_out} | Contrast={np.mean([p['two_sided_contrast'] for p in ph_out]):.1f} ({elapsed_ms:.0f}ms)",
    )
    report = {
        "K": K,
        "wraps_ordered": [w for _, w, _ in aligned],
        "grid_hw": [Hc, Wc],
        "elapsed_ms": round(elapsed_ms, 2),
        "crossings_before_after": [cross_in, cross_out],
        "pairwise_gaps_before": gaps_in,
        "pairwise_gaps_after": gaps_out,
        "mean_contrast_before_after": [
            round(float(np.mean([p["two_sided_contrast"] for p in ph_in])), 2),
            round(float(np.mean([p["two_sided_contrast"] for p in ph_out])), 2),
        ],
        "proof_png": str(proof_png),
    }
    (out_dir / "coupled_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def cmd_winding_audit(args: argparse.Namespace) -> int:
    report = audit_winding_bundle([Path(m) for m in args.meshes], sheet_pitch_vox=args.pitch, min_cells=args.min_cells)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "patches"}, indent=2))
    return 0


def cmd_fetch_ct(args: argparse.Namespace, shared_reader: RemoteZarrReader | None = None) -> int:
    if shared_reader is not None:
        reader = shared_reader
    else:
        if args.cache_dir and str(args.cache_dir).lower() == "none":
            cache_dir = None
        elif args.cache_dir:
            cache_dir = Path(args.cache_dir)
        else:
            cache_dir = REPO_ROOT / ".zarr_cache" / Path(args.volume_prefix).name
        reader = RemoteZarrReader(args.volume_prefix, level=args.level, cache_dir=cache_dir)
    z0, z1 = max(0, args.z - args.dz), min(reader.shape[0], args.z + args.dz)
    y0, y1 = max(0, args.y - args.dxy), min(reader.shape[1], args.y + args.dxy)
    x0, x1 = max(0, args.x - args.dxy), min(reader.shape[2], args.x + args.dxy)
    roi = reader.read_roi(z0, z1, y0, y1, x0, x1, max_chunks=args.max_chunks)
    out_npy = Path(args.out)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, roi)
    meta = {
        "volume_prefix": args.volume_prefix,
        "level": args.level,
        "volume_shape": list(reader.shape),
        "origin_zyx": [z0, y0, x0],
        "shape_zyx": list(roi.shape),
        "dtype": str(roi.dtype),
        "chunk_fetches": reader.chunk_fetches,
        "chunk_cache_hits": reader.chunk_cache_hits,
    }
    meta_path = out_npy.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ScrollLOGISMOS v2.0 — VC3D-Compatible Multi-Sheet Repair & Winding CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("recto-snap", help="Repair folds/jumps/stripes/drift on one VC3D .tifxyz mesh")
    p1.add_argument("--mesh", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--ct-npy", default="")
    p1.add_argument("--ct-meta", default="")
    p1.add_argument("--volume-prefix", default="")
    p1.add_argument("--center-xyz", default="")
    p1.add_argument("--dz", type=int, default=64)
    p1.add_argument("--dxy", type=int, default=256)
    p1.add_argument("--max-chunks", type=int, default=32)
    p1.add_argument("--cache-dir", default="")
    p1.add_argument("--bin", default="")

    p1b = sub.add_parser("tile-snap", help="Overlap-add streaming tiled S3 CT refinement for large .tifxyz regions/scrolls")
    p1b.add_argument("--mesh", required=True)
    p1b.add_argument("--volume-prefix", required=True)
    p1b.add_argument("--out", required=True)
    p1b.add_argument("--row-range", default="", help="Optional row slice r0:r1 (default: full mesh)")
    p1b.add_argument("--col-range", default="", help="Optional col slice c0:c1 (default: full mesh)")
    p1b.add_argument("--tile-rows", type=int, default=16)
    p1b.add_argument("--tile-cols", type=int, default=20)
    p1b.add_argument("--overlap", type=int, default=6)
    p1b.add_argument("--ct-pad", type=int, default=18)
    p1b.add_argument("--upsample", type=int, default=1, help="Crinkle-resolving sub-grid upsample factor (1, 2, or 4; updates meta scale)")
    p1b.add_argument("--search-vox", type=float, default=0.0, help="Optional half-column search radius in voxels (default 7.0)")
    p1b.add_argument("--delta-smooth", type=int, default=0, help="Optional max neighbor level step (0=auto, e.g. 4-5 for steep crinkles)")
    p1b.add_argument("--crinkle", action="store_true", help="Enable steep crinkle-tracking mode with directional air-valley barrier")
    p1b.add_argument("--passes", type=int, default=1, help="Number of iterative refinement passes (1 or 2)")
    p1b.add_argument("--level", type=int, default=0)
    p1b.add_argument("--max-chunks", type=int, default=64)
    p1b.add_argument("--cache-dir", default="")
    p1b.add_argument("--bin", default="")

    p2 = sub.add_parser("coupled-repair", help="Coupled K>=2 non-crossing ScrollLOGISMOS on overlapping .tifxyz wraps")
    p2.add_argument("--meshes", nargs="+", required=True)
    p2.add_argument("--out", required=True)
    p2.add_argument("--ct-npy", default="")
    p2.add_argument("--ct-meta", default="")
    p2.add_argument("--volume-prefix", default="")
    p2.add_argument("--center-xyz", default="")
    p2.add_argument("--dz", type=int, default=64)
    p2.add_argument("--dxy", type=int, default=256)
    p2.add_argument("--max-chunks", type=int, default=32)
    p2.add_argument("--cache-dir", default="")
    p2.add_argument("--bin", default="")

    p3 = sub.add_parser("winding-audit", help="Global Bombe BFS + Z3 MaxSMT winding & duplicate-wrap audit")
    p3.add_argument("--meshes", nargs="+", required=True)
    p3.add_argument("--out", required=True)
    p3.add_argument("--pitch", type=float, default=None)
    p3.add_argument("--min-cells", type=int, default=80)

    p4 = sub.add_parser("fetch-ct", help="Stream a minimal 3D CT ROI from anonymous AWS S3 OME-Zarr")
    p4.add_argument("--volume-prefix", required=True)
    p4.add_argument("--level", type=int, default=0)
    p4.add_argument("--z", type=int, required=True)
    p4.add_argument("--y", type=int, required=True)
    p4.add_argument("--x", type=int, required=True)
    p4.add_argument("--dz", type=int, default=64)
    p4.add_argument("--dxy", type=int, default=256)
    p4.add_argument("--max-chunks", type=int, default=32)
    p4.add_argument("--cache-dir", default="")
    p4.add_argument("--out", required=True)

    args = parser.parse_args()
    return {
        "recto-snap": cmd_recto_snap,
        "tile-snap": cmd_tile_snap,
        "coupled-repair": cmd_coupled_repair,
        "winding-audit": cmd_winding_audit,
        "fetch-ct": cmd_fetch_ct,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
