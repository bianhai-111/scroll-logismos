#!/usr/bin/env python3
"""Standalone VC3D `.tifxyz` I/O, Geometric Diagnostics, Physical CT Metrics & Visualization."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates
import tifffile


def _read_tif_f32(path: Path) -> np.ndarray:
    try:
        return tifffile.imread(path).astype(np.float32)
    except Exception:
        pass
    try:
        import cv2
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is not None:
            return arr.astype(np.float32)
    except Exception:
        pass
    from PIL import Image
    return np.array(Image.open(path), dtype=np.float32)


def load_tifxyz(mesh_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    meta_path = mesh_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    x = _read_tif_f32(mesh_dir / "x.tif")
    y = _read_tif_f32(mesh_dir / "y.tif")
    z = _read_tif_f32(mesh_dir / "z.tif")
    return x, y, z, meta


def save_tifxyz(out_dir: Path, x: np.ndarray, y: np.ndarray, z: np.ndarray, meta: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(out_dir / "x.tif", np.ascontiguousarray(x, dtype=np.float32))
    tifffile.imwrite(out_dir / "y.tif", np.ascontiguousarray(y, dtype=np.float32))
    tifffile.imwrite(out_dir / "z.tif", np.ascontiguousarray(z, dtype=np.float32))
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x > 0) & (y > 0) & (z > 0)
    out_meta = dict(meta)
    if valid.any():
        out_meta["bbox"] = [
            [float(x[valid].min()), float(y[valid].min()), float(z[valid].min())],
            [float(x[valid].max()), float(y[valid].max()), float(z[valid].max())],
        ]
    out_meta["repaired_by"] = "ScrollLOGISMOS v2.2"
    (out_dir / "meta.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")


def manifold_normals(mesh_3hw: np.ndarray, valid_hw: np.ndarray) -> np.ndarray:
    """360-deg hairpin-safe intrinsic parametric normals (du x dv) with BFS orientation continuity."""
    H, W = valid_hw.shape
    du = np.zeros((3, H, W), dtype=np.float32)
    dv = np.zeros((3, H, W), dtype=np.float32)
    du[:, :, 1:-1] = mesh_3hw[:, :, 2:] - mesh_3hw[:, :, :-2]
    if W > 1:
        du[:, :, 0] = mesh_3hw[:, :, 1] - mesh_3hw[:, :, 0]
        du[:, :, -1] = mesh_3hw[:, :, -1] - mesh_3hw[:, :, -2]
    dv[:, 1:-1, :] = mesh_3hw[:, 2:, :] - mesh_3hw[:, :-2, :]
    if H > 1:
        dv[:, 0, :] = mesh_3hw[:, 1, :] - mesh_3hw[:, 0, :]
        dv[:, -1, :] = mesh_3hw[:, -1, :] - mesh_3hw[:, -2, :]
    n = np.cross(du, dv, axis=0)
    nl = np.linalg.norm(n, axis=0)
    good = (valid_hw > 0) & (nl > 1e-4)
    n[:, good] /= nl[good][None, :]
    n[:, ~good] = 0.0

    vis = np.zeros((H, W), dtype=bool)
    rr, cc = np.where(good)
    if rr.size > 0:
        q = deque([(int(rr[0]), int(cc[0]))])
        vis[rr[0], cc[0]] = True
        while q:
            r, c = q.popleft()
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < H and 0 <= nc < W and not vis[nr, nc]:
                    if good[nr, nc]:
                        if float(np.dot(n[:, nr, nc], n[:, r, c])) < 0.0:
                            n[:, nr, nc] *= -1.0
                    else:
                        n[:, nr, nc] = n[:, r, c]
                    vis[nr, nc] = True
                    q.append((nr, nc))
    return n


def compute_geom_metrics(mesh_3hw: np.ndarray, med_u: float, med_v: float) -> dict[str, Any]:
    x, y, z = mesh_3hw[0], mesh_3hw[1], mesh_3hw[2]
    v = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x > 0) & (y > 0) & (z > 0)
    vu = v[:, 1:] & v[:, :-1]
    vv = v[1:, :] & v[:-1, :]
    du = np.linalg.norm(mesh_3hw[:, :, 1:] - mesh_3hw[:, :, :-1], axis=0)
    dv = np.linalg.norm(mesh_3hw[:, 1:, :] - mesh_3hw[:, :-1, :], axis=0)
    jumps_u = int((vu & (du > max(3.5, 2.3 * med_u))).sum())
    jumps_v = int((vv & (dv > max(3.5, 2.3 * med_v))).sum())

    iso_terms = []
    if vu.any() and med_u > 1e-4:
        iso_terms.append(np.abs(du[vu] - med_u) / med_u)
    if vv.any() and med_v > 1e-4:
        iso_terms.append(np.abs(dv[vv] - med_v) / med_v)
    iso_err = float(np.mean(np.concatenate(iso_terms))) if iso_terms else 1.0

    n = manifold_normals(mesh_3hw, v.astype(np.uint8))
    dot_u = np.sum(n[:, :, :-1] * n[:, :, 1:], axis=0)
    dot_v = np.sum(n[:, :-1, :] * n[:, 1:, :], axis=0)
    bends = int((vu & (dot_u < 0.60)).sum() + (vv & (dot_v < 0.60)).sum())
    return {
        "valid_vertices": int(v.sum()),
        "total_vertices": int(v.size),
        "jumps": jumps_u + jumps_v,
        "jumps_u": jumps_u,
        "jumps_v": jumps_v,
        "sharp_bends": bends,
        "isometry_err": round(iso_err, 4),
    }


def compute_ct_physics(mesh_3hw: np.ndarray, ct_zyx: np.ndarray, origin_zyx: tuple[float, float, float]) -> dict[str, Any]:
    Z, Y, X = ct_zyx.shape
    oz, oy, ox = origin_zyx
    x, y, z = mesh_3hw[0], mesh_3hw[1], mesh_3hw[2]
    v = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        & (x >= ox + 4) & (x < ox + X - 4)
        & (y >= oy + 4) & (y < oy + Y - 4)
        & (z >= oz + 2) & (z < oz + Z - 2)
    )
    if not v.any():
        return {"n_in_ct": 0, "mean_clamped_ct": 0.0, "two_sided_contrast": 0.0, "air_frac": 1.0}

    n = manifold_normals(mesh_3hw, v.astype(np.uint8))
    ct_f = ct_zyx.astype(np.float32)
    nz_vals = ct_f[ct_f > 0]
    p_air = float(np.percentile(nz_vals, 20)) if nz_vals.size >= 64 else 55.0
    p_clamp = float(np.percentile(nz_vals, 98.5)) if nz_vals.size >= 64 else 195.0

    def sample(off: float) -> np.ndarray:
        coords = np.stack([
            (z[v] + off * n[2, v]) - oz,
            (y[v] + off * n[1, v]) - oy,
            (x[v] + off * n[0, v]) - ox,
        ], axis=0)
        return np.minimum(map_coordinates(ct_f, coords, order=1, mode="nearest"), p_clamp)

    c0 = sample(0.0)
    cp = 0.5 * (sample(3.5) + sample(5.0))
    cm = 0.5 * (sample(-3.5) + sample(-5.0))
    flank = np.minimum(cp, cm)
    return {
        "n_in_ct": int(v.sum()),
        "mean_clamped_ct": round(float(c0.mean()), 3),
        "two_sided_contrast": round(float((c0 - flank).mean()), 3),
        "air_frac": round(float((c0 < max(45.0, p_air)).mean()), 4),
    }


def _contour_xy(m3: np.ndarray, tz: float, ox: float, oy: float, X: int, Y: int) -> tuple[np.ndarray, np.ndarray]:
    mx, my, mz = m3[0], m3[1], m3[2]
    v = np.isfinite(mx) & (mx > 0) & (my > 0) & (mz > 0)
    pxs, pys = [], []
    for a, b, xa, xb, ya, yb in [
        (mz[:-1, :], mz[1:, :], mx[:-1, :], mx[1:, :], my[:-1, :], my[1:, :]),
        (mz[:, :-1], mz[:, 1:], mx[:, :-1], mx[:, 1:], my[:, :-1], my[:, 1:]),
    ]:
        va = v[: a.shape[0], : a.shape[1]] & v[v.shape[0] - b.shape[0] :, v.shape[1] - b.shape[1] :]
        cr = va & (((a <= tz) & (b >= tz)) | ((a >= tz) & (b <= tz))) & (np.abs(b - a) > 1e-5)
        if cr.any():
            t = (tz - a[cr]) / (b[cr] - a[cr])
            pxs.append(xa[cr] + t * (xb[cr] - xa[cr]) - ox)
            pys.append(ya[cr] + t * (yb[cr] - ya[cr]) - oy)
    if not pxs:
        return np.array([]), np.array([])
    ax, ay = np.concatenate(pxs), np.concatenate(pys)
    ok = (ax >= 0) & (ax < X) & (ay >= 0) & (ay < Y)
    return ax[ok], ay[ok]


def render_before_after_ct(
    title: str,
    ct_zyx: np.ndarray,
    origin_zyx: tuple[float, float, float],
    sheets_in: np.ndarray,   # (K, 3, H, W)
    sheets_out: np.ndarray,  # (K, 3, H, W)
    out_png: Path,
    subtitle_before: str = "",
    subtitle_after: str = "",
) -> None:
    Z, Y, X = ct_zyx.shape
    oz, oy, ox = origin_zyx
    # Slice at the median Z of the actual valid sheets inside the CT cube (guarantees non-empty trace!)
    zs = sheets_in[:, 2, :, :]
    vz = np.isfinite(zs) & (zs >= oz + 1) & (zs < oz + Z - 1)
    tz_local = int(np.clip(round(float(np.median(zs[vz])) - oz), 0, Z - 1)) if vz.any() else (Z // 2)
    tz = oz + tz_local
    slc = ct_zyx[tz_local]
    vmin, vmax = np.percentile(slc, 2), np.percentile(slc, 99)
    K = sheets_in.shape[0]
    in_cols = ["#ff3b30", "#ff9500", "#ffd60a", "#ff6b81"]
    out_cols = ["#00ff88", "#00e5ff", "#ff4dff", "#70a1ff"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), dpi=140)
    for ax, stitle, sh, cols in [
        (axes[0], f"BEFORE — {title}\n{subtitle_before}".strip(), sheets_in, in_cols),
        (axes[1], f"AFTER ScrollLOGISMOS — {title}\n{subtitle_after}".strip(), sheets_out, out_cols),
    ]:
        ax.imshow(slc, cmap="gray", origin="upper", vmin=vmin, vmax=vmax)
        has_pts = False
        for k in range(K):
            px, py = _contour_xy(sh[k], tz, ox, oy, X, Y)
            if px.size:
                ax.scatter(px, py, s=8, c=cols[k % len(cols)], alpha=0.92, label=f"Wrap {k}")
                has_pts = True
        ax.set_title(stitle, fontsize=9)
        if has_pts:
            ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
