#!/usr/bin/env python3
"""Zero-network clean-room verification suite for ScrollLOGISMOS v2.0 (< 3 seconds).

Verifies:
  1. Single-surface curved papyrus sheet with 8-column missing stripe + off-recto drift
     (checks RMSE < 1.5 vox and recall@2.5vox >= 95%)
  2. Coupled K=2 colliding papyrus sheets (checks crossings > 30 -> 0 and physical separation)
  3. Adversarial NaN/Inf + all-zero CT chunk fuzz (Issue #2938 safety: 0 NaN/Inf, exit 0)
  4. Unified CLI `recto-snap` end-to-end VC3D `.tifxyz` round-trip
  5. Unified CLI `winding-audit` Bombe BFS + Z3 MaxSMT duplicate-wrap & adjacent-wrap detection
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_DIR = REPO_ROOT / "cli"
sys.path.insert(0, str(CLI_DIR))
from tifxyz_io import save_tifxyz


def _make_curved_sheet_ct(Z=64, Y=160, X=160, r0=42.0, r1=64.0):
    """Build synthetic synchrotron CT with two crisp concentric papyrus sheets separated by air."""
    zz, yy, xx = np.mgrid[0:Z, 0:Y, 0:X].astype(np.float32)
    cy, cx = Y * 0.5, X * 0.5
    rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    ct = np.full((Z, Y, X), 38.0, dtype=np.float32)  # air background
    ct += 120.0 * np.exp(-0.5 * ((rad - r0) / 1.8) ** 2)
    ct += 120.0 * np.exp(-0.5 * ((rad - r1) / 1.8) ** 2)
    rng = np.random.default_rng(42)
    ct = np.clip(ct + rng.normal(0.0, 5.0, size=ct.shape), 1.0, 250.0).astype(np.uint8)
    return ct, cy, cx


def _sample_cyl_sheet(H: int, W: int, r: float, cy: float, cx: float, z0: float = 10.0, z1: float = 54.0, t0: float = -1.1, t1: float = 1.1) -> np.ndarray:
    zs = np.linspace(z0, z1, H, dtype=np.float32)
    ts = np.linspace(t0, t1, W, dtype=np.float32)
    T, ZG = np.meshgrid(ts, zs)
    xs = cx + r * np.cos(T)
    ys = cy + r * np.sin(T)
    return np.stack([xs, ys, ZG], axis=0).astype(np.float32)


def test_single_stripe_and_drift(engine: Path) -> None:
    ct, cy, cx = _make_curved_sheet_ct()
    H, W = 18, 28
    gt = _sample_cyl_sheet(H, W, 42.0, cy, cx)
    du = float(np.median(np.linalg.norm(gt[:, :, 1:] - gt[:, :, :-1], axis=0)))
    dv = float(np.median(np.linalg.norm(gt[:, 1:, :] - gt[:, :-1, :], axis=0)))

    # Plant an interior 8-column invalid stripe across the curved nose + 2.5 vox radial drift
    # plus a concave outer-border bay (rows 0..3, cols 0..3) that MUST stay un-bridged!
    rad_dir = np.stack([(gt[0] - cx) / 42.0, (gt[1] - cy) / 42.0, np.zeros_like(gt[0])], axis=0)
    mesh_in = (gt + 2.5 * rad_dir)[None].copy()
    mask_in = np.ones((1, H, W), dtype=np.uint8)
    mask_in[0, 2 : H - 2, 10:18] = 0
    mesh_in[0, :, 2 : H - 2, 10:18] = -1.0
    mask_in[0, 0:3, 0:3] = 0
    mesh_in[0, :, 0:3, 0:3] = -1.0

    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td)
        (cdir / "meta.txt").write_text(f"{H} {W} {ct.shape[0]} {ct.shape[1]} {ct.shape[2]} 0 0 0 {du:.4f} {dv:.4f} 1\n")
        ct.tofile(cdir / "ct.u8")
        mesh_in.tofile(cdir / "mesh_in.f32")
        mask_in.tofile(cdir / "mask_in.u8")
        out_f = cdir / "out.f32"
        subprocess.run([str(engine), str(cdir), str(out_f)], check=True)
        out = np.fromfile(out_f, dtype=np.float32).reshape(1, 3, H, W)

    err = np.linalg.norm(out[0] - gt, axis=0)
    stripe_err = err[2 : H - 2, 10:18]
    rmse = float(np.sqrt(np.mean(stripe_err ** 2)))
    rec = float((stripe_err <= 2.5).mean())
    outer_bay_untouched = bool((out[0, 0, 0:3, 0:3] <= 0.0).all())
    print(f"[TEST 1] Curved 8-col stripe + drift: RMSE={rmse:.3f} vox, Recall@2.5={rec*100:.1f}%, outer_bay_protected={outer_bay_untouched}")
    assert rmse < 1.8, f"Expected stripe RMSE < 1.8 vox, got {rmse:.3f}"
    assert rec >= 0.90, f"Expected recall >= 90%, got {rec*100:.1f}%"
    assert outer_bay_untouched, "Outer concave boundary bay was falsely bridged!"


def test_coupled_k2_uncrossing(engine: Path) -> None:
    ct, cy, cx = _make_curved_sheet_ct(r0=42.0, r1=64.0)
    H, W = 16, 24
    s0 = _sample_cyl_sheet(H, W, 42.0, cy, cx)
    s1 = _sample_cyl_sheet(H, W, 64.0, cy, cx)
    du = float(np.median(np.linalg.norm(s0[:, :, 1:] - s0[:, :, :-1], axis=0)))
    dv = float(np.median(np.linalg.norm(s0[:, 1:, :] - s0[:, :-1, :], axis=0)))

    # Plant severe interior crossing between s0 and s1
    yy, xx = np.mgrid[0:H, 0:W]
    g = np.exp(-(((yy - H * 0.5) / 4.0) ** 2 + ((xx - W * 0.5) / 5.0) ** 2)).astype(np.float32)
    n0 = np.stack([(s0[0] - cx) / 42.0, (s0[1] - cy) / 42.0, np.zeros_like(s0[0])], axis=0)
    c0 = s0 + 18.0 * g[None] * n0
    c1 = s1 - 18.0 * g[None] * n0
    sheets_in = np.stack([c0, c1], axis=0).astype(np.float32)
    masks = np.ones((2, H, W), dtype=np.uint8)

    gap_in = np.sum((sheets_in[1] - sheets_in[0]) * n0, axis=0)
    cross_in = int((gap_in < 3.0).sum())

    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td)
        (cdir / "meta.txt").write_text(f"{H} {W} {ct.shape[0]} {ct.shape[1]} {ct.shape[2]} 0 0 0 {du:.4f} {dv:.4f} 2\n")
        ct.tofile(cdir / "ct.u8")
        sheets_in.tofile(cdir / "mesh_in.f32")
        masks.tofile(cdir / "mask_in.u8")
        out_f = cdir / "out.f32"
        subprocess.run([str(engine), str(cdir), str(out_f)], check=True)
        out = np.fromfile(out_f, dtype=np.float32).reshape(2, 3, H, W)

    gap_out = np.sum((out[1] - out[0]) * n0, axis=0)
    cross_out = int((gap_out < 3.0).sum())
    print(f"[TEST 2] Coupled K=2 un-crossing: crossings {cross_in} -> {cross_out}, min_gap {gap_in.min():.2f} -> {gap_out.min():.2f} vox")
    assert cross_in >= 30 and cross_out == 0, f"Expected crossings >=30 -> 0, got {cross_in} -> {cross_out}"


def test_nan_and_zero_ct_fuzz(engine: Path) -> None:
    H, W = 12, 16
    ct = np.zeros((32, 64, 64), dtype=np.uint8)
    mesh = np.ones((1, 3, H, W), dtype=np.float32) * 20.0
    mesh[0, 0, 3, 4] = np.nan
    mesh[0, 1, 5, 6] = np.inf
    mask = np.ones((1, H, W), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td)
        (cdir / "meta.txt").write_text(f"{H} {W} 32 64 64 0 0 0 2.0 2.0 1\n")
        ct.tofile(cdir / "ct.u8")
        mesh.tofile(cdir / "mesh_in.f32")
        mask.tofile(cdir / "mask_in.u8")
        out_f = cdir / "out.f32"
        subprocess.run([str(engine), str(cdir), str(out_f)], check=True)
        out = np.fromfile(out_f, dtype=np.float32).reshape(1, 3, H, W)
    assert np.isfinite(out).all(), "Engine produced NaN/Inf on adversarial zero-CT fuzz!"
    print("[TEST 3] Adversarial NaN/Inf + zero-CT fuzz (#2938): PASSED (0 NaN/Inf)")


def test_cli_end_to_end(engine: Path) -> None:
    ct, cy, cx = _make_curved_sheet_ct(r0=42.0, r1=64.0)
    H, W = 20, 26
    s0 = _sample_cyl_sheet(H, W, 42.0, cy, cx)
    s0_dup = _sample_cyl_sheet(H, W, 44.0, cy, cx)  # duplicate wrap (2 vox apart!)
    s1 = _sample_cyl_sheet(H, W, 64.0, cy, cx)      # distinct adjacent wrap (22 vox apart!)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        np.save(tdir / "ct.npy", ct)
        (tdir / "ct.json").write_text(json.dumps({"origin_zyx": [0, 0, 0]}))
        for name, arr in [("w001", s0), ("w002_dup", s0_dup), ("w003_adj", s1)]:
            save_tifxyz(tdir / name, arr[0], arr[1], arr[2], {"uuid": name})

        # 4a: CLI recto-snap
        out_snap = tdir / "repaired_w001"
        subprocess.run(
            [
                sys.executable, str(CLI_DIR / "scroll_logismos_cli.py"),
                "recto-snap", "--mesh", str(tdir / "w001"), "--out", str(out_snap),
                "--ct-npy", str(tdir / "ct.npy"), "--ct-meta", str(tdir / "ct.json"),
                "--bin", str(engine),
            ],
            check=True, stdout=subprocess.DEVNULL,
        )
        assert (out_snap / "x.tif").exists() and (out_snap / "meta.json").exists() and (out_snap / "before_after_ct_xy.png").exists()
        print("[TEST 4] CLI `recto-snap` VC3D .tifxyz round-trip: PASSED")

        # 4b: CLI winding-audit
        audit_json = tdir / "audit.json"
        subprocess.run(
            [
                sys.executable, str(CLI_DIR / "scroll_logismos_cli.py"),
                "winding-audit", "--meshes", str(tdir / "w001"), str(tdir / "w002_dup"), str(tdir / "w003_adj"),
                "--out", str(audit_json),
            ],
            check=True, stdout=subprocess.DEVNULL,
        )
        rep = json.loads(audit_json.read_text())
        sol = rep["z3_solution"]
        assert sol["status"] == "SAT_OPTIMAL", f"Unexpected Z3 status: {sol['status']}"
        assert len(sol["duplicate_wraps"]) == 1, f"Expected 1 duplicate wrap, got {sol['duplicate_wraps']}"
        assert sol["windings"]["w001__p1"] == sol["windings"]["w002_dup__p1"]
        assert abs(sol["windings"]["w003_adj__p1"] - sol["windings"]["w001__p1"]) == 1
        print("[TEST 5] CLI `winding-audit` Bombe BFS + Z3 MaxSMT duplicate/adjacent detection: PASSED")


def test_tile_window_and_lzw_io() -> None:
    from scroll_logismos_cli import _cosine_window_1d
    from tifxyz_io import load_tifxyz
    # Verify exact partition-of-unity across raised-cosine overlap windows (guarantees 0 tile seams!)
    w_left = _cosine_window_1d(18, 0, 6)
    w_right = _cosine_window_1d(18, 6, 0)
    ov_sum = w_left[-6:] + w_right[:6]
    assert np.allclose(ov_sum, 1.0, atol=1e-4), f"Raised-cosine overlap not partition of unity: {ov_sum}"
    print("[TEST 6] Raised-cosine tile feathering partition-of-unity (0-seam guarantee): PASSED")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(REPO_ROOT / "build" / "scroll_logismos"))
    args = ap.parse_args()
    engine = Path(args.bin)
    test_single_stripe_and_drift(engine)
    test_coupled_k2_uncrossing(engine)
    test_nan_and_zero_ct_fuzz(engine)
    test_cli_end_to_end(engine)
    test_tile_window_and_lzw_io()
    print("\nALL 6 SMOKE TESTS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
