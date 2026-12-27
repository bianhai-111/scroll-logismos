#!/usr/bin/env python3
"""Global Z3 MaxSMT + Bombe BFS Winding-Consistency & Duplicate-Wrap Surgeon.

Splits each `.tifxyz` surface into jump/fold-free connected sub-patches, measures signed
normal-ray distances across a multi-wrap bundle (`wNNN`), runs instant O(V+E) Bombe BFS
cycle conflict detection, and solves exact Z3 `Optimize` MaxSMT integer winding numbers:
  - Flags verified duplicate/coinciding wraps (`w_A == w_B`, median dist < 0.35 * pitch)
  - Flags internal sheet switches (sub-patches of one `.tifxyz` assigned distinct windings)
  - Emits contradiction-free `relative_windings` JSON ready for `ScrollPrize/villa/spiral-fitting`
"""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import label as cc_label
from scipy.spatial import cKDTree
import z3

from tifxyz_io import load_tifxyz


def estimate_outward_normals(x: np.ndarray, y: np.ndarray, z: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vx_u = np.zeros_like(x); vy_u = np.zeros_like(y); vz_u = np.zeros_like(z)
    vx_u[:, 1:-1] = x[:, 2:] - x[:, :-2]
    vy_u[:, 1:-1] = y[:, 2:] - y[:, :-2]
    vz_u[:, 1:-1] = z[:, 2:] - z[:, :-2]

    vx_v = np.zeros_like(x); vy_v = np.zeros_like(y); vz_v = np.zeros_like(z)
    vx_v[1:-1, :] = x[2:, :] - x[:-2, :]
    vy_v[1:-1, :] = y[2:, :] - y[:-2, :]
    vz_v[1:-1, :] = z[2:, :] - z[:-2, :]

    nx = vy_u * vz_v - vz_u * vy_v
    ny = vz_u * vx_v - vx_u * vz_v
    nz = vx_u * vy_v - vy_u * vx_v
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx /= norm; ny /= norm; nz /= norm

    if valid.any():
        cx = float(np.median(x[valid]))
        cy = float(np.median(y[valid]))
        dot_r = nx * (x - cx) + ny * (y - cy)
        if float(np.median(dot_r[valid])) < 0:
            nx, ny, nz = -nx, -ny, -nz
    return nx, ny, nz


def partition_mesh_into_smooth_patches(mesh_dir: Path, min_cells: int = 80) -> list[dict[str, Any]]:
    x, y, z, _ = load_tifxyz(mesh_dir)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x > 0) & (y > 0) & (z > 0)
    if int(valid.sum()) < min_cells:
        return []

    dx_u = np.sqrt((x[:, 1:] - x[:, :-1]) ** 2 + (y[:, 1:] - y[:, :-1]) ** 2 + (z[:, 1:] - z[:, :-1]) ** 2)
    dx_v = np.sqrt((x[1:, :] - x[:-1, :]) ** 2 + (y[1:, :] - y[:-1, :]) ** 2 + (z[1:, :] - z[:-1, :]) ** 2)
    vu = valid[:, 1:] & valid[:, :-1]
    vv = valid[1:, :] & valid[:-1, :]
    med_u = float(np.median(dx_u[vu])) if vu.any() else 20.0
    med_v = float(np.median(dx_v[vv])) if vv.any() else 20.0

    nx, ny, nz = estimate_outward_normals(x, y, z, valid)
    clean = valid.copy()
    bad_u = vu & (dx_u > max(3.5, 2.3 * med_u))
    bad_v = vv & (dx_v > max(3.5, 2.3 * med_v))
    clean[:, :-1] &= ~bad_u; clean[:, 1:] &= ~bad_u
    clean[:-1, :] &= ~bad_v; clean[1:, :] &= ~bad_v

    dot_u = nx[:, :-1] * nx[:, 1:] + ny[:, :-1] * ny[:, 1:] + nz[:, :-1] * nz[:, 1:]
    dot_v = nx[:-1, :] * nx[1:, :] + ny[:-1, :] * ny[1:, :] + nz[:-1, :] * nz[1:, :]
    fold_u = vu & (dot_u < 0.65)
    fold_v = vv & (dot_v < 0.65)
    clean[:, :-1] &= ~fold_u; clean[:, 1:] &= ~fold_u
    clean[:-1, :] &= ~fold_v; clean[1:, :] &= ~fold_v

    labels, n_comp = cc_label(clean)
    patches = []
    for cid in range(1, n_comp + 1):
        mask = labels == cid
        cnt = int(mask.sum())
        if cnt < min_cells:
            continue
        pts = np.stack([x[mask], y[mask], z[mask]], axis=1)
        nrm = np.stack([nx[mask], ny[mask], nz[mask]], axis=1)
        stride = max(1, cnt // 12000)
        patches.append(
            {
                "patch_id": f"{mesh_dir.name}__p{cid}",
                "mesh_name": mesh_dir.name,
                "comp_id": cid,
                "cell_count": cnt,
                "med_step": round(0.5 * (med_u + med_v), 3),
                "pts": pts[::stride],
                "nrm": nrm[::stride],
                "centroid": [round(float(pts[:, i].mean()), 1) for i in range(3)],
            }
        )
    return patches


def audit_winding_bundle(
    mesh_dirs: list[Path],
    sheet_pitch_vox: float | None = None,
    max_search_vox: float = 95.0,
    min_cells: int = 80,
) -> dict[str, Any]:
    all_patches: list[dict[str, Any]] = []
    for m in mesh_dirs:
        all_patches.extend(partition_mesh_into_smooth_patches(m, min_cells=min_cells))

    trees = [cKDTree(p["pts"]) for p in all_patches]
    raw_pairs = []
    for i in range(len(all_patches)):
        for j in range(i + 1, len(all_patches)):
            d, idx = trees[j].query(all_patches[i]["pts"], k=1, distance_upper_bound=max_search_vox)
            ok = np.isfinite(d) & (idx < len(all_patches[j]["pts"]))
            if int(ok.sum()) < 25:
                continue
            pts_i, nrm_i = all_patches[i]["pts"][ok], all_patches[i]["nrm"][ok]
            pts_j, nrm_j = all_patches[j]["pts"][idx[ok]], all_patches[j]["nrm"][idx[ok]]
            diff = pts_j - pts_i
            dist = np.linalg.norm(diff, axis=1)
            signed = np.sum(diff * nrm_i, axis=1)
            parallel = np.abs(np.sum(nrm_i * nrm_j, axis=1)) > 0.70
            along_nrm = (dist < 9.0) | (np.abs(signed) / (dist + 1e-6) > 0.60)
            good = parallel & along_nrm
            if int(good.sum()) < 20:
                continue
            s_vals, d_vals = signed[good], dist[good]
            med_signed = float(np.median(s_vals))
            iqr = float(np.percentile(s_vals, 75) - np.percentile(s_vals, 25))
            raw_pairs.append(
                {
                    "i": i,
                    "j": j,
                    "u": all_patches[i]["patch_id"],
                    "v": all_patches[j]["patch_id"],
                    "same_mesh": all_patches[i]["mesh_name"] == all_patches[j]["mesh_name"],
                    "n_samples": int(good.sum()),
                    "median_dist": round(float(np.median(d_vals)), 3),
                    "median_signed": round(med_signed, 3),
                    "iqr_signed": round(iqr, 3),
                    "frac_lt_5vox": round(float((d_vals < 5.0).mean()), 4),
                }
            )

    if sheet_pitch_vox is None:
        non_dup = [abs(e["median_signed"]) for e in raw_pairs if 9.0 <= abs(e["median_signed"]) <= 45.0]
        sheet_pitch_vox = float(np.percentile(non_dup, 35)) if non_dup else 20.0

    edges = []
    for e in raw_pairs:
        ratio = e["median_signed"] / max(1e-6, sheet_pitch_vox)
        if e["median_dist"] < 0.35 * sheet_pitch_vox or e["frac_lt_5vox"] > 0.45:
            delta_w = 0
            kind = "DUPLICATE_OR_SAME_SHEET"
            resid = e["median_dist"] / sheet_pitch_vox
        else:
            delta_w = int(round(ratio))
            resid = abs(ratio - delta_w)
            kind = "ADJACENT_WRAP" if abs(delta_w) == 1 else ("MULTI_WRAP_GAP" if abs(delta_w) >= 2 else "NEAR_ZERO")
        conf = max(
            1,
            int(
                round(
                    100.0
                    * min(1.0, e["n_samples"] / 150.0)
                    * max(0.1, 1.0 - resid)
                    * max(0.2, 1.0 - e["iqr_signed"] / (sheet_pitch_vox + 1.0))
                )
            ),
        )
        edges.append({**e, "delta_w": delta_w, "pitch_ratio": round(ratio, 3), "kind": kind, "weight": conf})

    # Bombe BFS cycle-conflict scan
    adj: dict[int, list[tuple[int, int, int]]] = collections.defaultdict(list)
    for eid, e in enumerate(edges):
        adj[e["i"]].append((e["j"], e["delta_w"], eid))
        adj[e["j"]].append((e["i"], -e["delta_w"], eid))
    visited: dict[int, int] = {}
    bfs_conflicts = []
    for root in sorted(range(len(all_patches)), key=lambda u: -len(adj[u])):
        if root in visited:
            continue
        visited[root] = 0
        q = collections.deque([root])
        while q:
            u = q.popleft()
            for v, dw, eid in adj[u]:
                exp = visited[u] + dw
                if v not in visited:
                    visited[v] = exp
                    q.append(v)
                elif visited[v] != exp:
                    bfs_conflicts.append(
                        {
                            "edge_idx": eid,
                            "u": edges[eid]["u"],
                            "v": edges[eid]["v"],
                            "observed_delta_w": edges[eid]["delta_w"],
                            "bfs_implied_delta_w": visited[edges[eid]["j"]] - visited[edges[eid]["i"]],
                        }
                    )

    # Exact Z3 Optimize MaxSMT
    opt = z3.Optimize()
    opt.set("timeout", 15000)
    w_vars = [z3.Int(f"w_{i}") for i in range(len(all_patches))]
    if w_vars:
        opt.add(w_vars[0] == 0)
    for eid, e in enumerate(edges):
        opt.add_soft(w_vars[e["j"]] - w_vars[e["i"]] == e["delta_w"], weight=int(e["weight"]), id=f"e_{eid}")
    status = opt.check()
    if status != z3.sat:
        z3_res: dict[str, Any] = {"status": str(status), "windings": {}, "violated_edges": []}
    else:
        model = opt.model()
        vals = {p["patch_id"]: int(model.evaluate(w_vars[i], model_completion=True).as_long()) for i, p in enumerate(all_patches)}
        if vals:
            mn = min(vals.values())
            vals = {k: v - mn for k, v in vals.items()}
        violated = [
            {
                "u": e["u"],
                "v": e["v"],
                "measured_delta_w": e["delta_w"],
                "solved_delta_w": vals[e["v"]] - vals[e["u"]],
                "weight": e["weight"],
            }
            for e in edges
            if (vals[e["v"]] - vals[e["u"]]) != e["delta_w"]
        ]
        by_mesh: dict[str, list[tuple[str, int, int]]] = collections.defaultdict(list)
        for p in all_patches:
            by_mesh[p["mesh_name"]].append((p["patch_id"], vals[p["patch_id"]], p["cell_count"]))
        internal_switches = []
        for mname, items in by_mesh.items():
            if len(set(w for _, w, _ in items)) > 1:
                dom_w = max(items, key=lambda t: t[2])[1]
                internal_switches.append(
                    {
                        "mesh_name": mname,
                        "dominant_winding": dom_w,
                        "subpatches": [
                            {"patch_id": pid, "winding": w, "cells": c, "recommended_shift_dw": dom_w - w}
                            for pid, w, c in items
                        ],
                    }
                )
        duplicates = [
            {
                "mesh_a": e["u"].split("__p")[0],
                "mesh_b": e["v"].split("__p")[0],
                "median_dist_vox": e["median_dist"],
                "frac_lt_5vox": e["frac_lt_5vox"],
                "solved_winding": vals[e["u"]],
            }
            for e in edges
            if (not e["same_mesh"]) and vals[e["u"]] == vals[e["v"]] and e["median_dist"] < 10.0
        ]
        clean_constraints = [
            {
                "patch_a": e["u"],
                "patch_b": e["v"],
                "relative_winding": vals[e["v"]] - vals[e["u"]],
                "confidence_weight": e["weight"],
            }
            for e in edges
            if (vals[e["v"]] - vals[e["u"]]) == e["delta_w"]
        ]
        z3_res = {
            "status": "SAT_OPTIMAL",
            "windings": vals,
            "violated_edges": violated,
            "internal_sheet_switches": internal_switches,
            "duplicate_wraps": duplicates,
            "verified_relative_windings_count": len(clean_constraints),
            "verified_relative_windings": clean_constraints[:50],
        }

    patch_meta = [{k: v for k, v in p.items() if k not in ("pts", "nrm")} for p in all_patches]
    return {
        "mesh_count": len(mesh_dirs),
        "patch_count": len(patch_meta),
        "estimated_sheet_pitch_vox": round(sheet_pitch_vox, 3),
        "edge_count": len(edges),
        "bombe_bfs_conflict_count": len(bfs_conflicts),
        "bombe_bfs_conflicts": bfs_conflicts[:20],
        "z3_solution": z3_res,
        "patches": patch_meta,
    }
