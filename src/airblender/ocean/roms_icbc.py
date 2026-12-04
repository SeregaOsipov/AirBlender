"""ROMS initial (`ocean_ini.nc`) and open boundary (`ocean_bdy.nc`) generator from 3D global ocean donors."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from typing import Sequence

import netCDF4
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
import xarray as xr

from airblender.ocean.vgrid import compute_depths_and_hz, compute_roms_stretching

ROMS_TIME_REF = datetime(2000, 1, 1, tzinfo=timezone.utc)


def _flood_2d_horizontal(arr: np.ndarray, *, fallback: float = 0.0) -> np.ndarray:
    """Fill NaN/non-finite entries with nearest valid 2D value."""
    out = np.asarray(arr, dtype=np.float64).copy()
    valid = np.isfinite(out)
    if np.all(valid):
        return out
    if not np.any(valid):
        out.fill(fallback)
        return out
    _, idx = distance_transform_edt(~valid, return_indices=True)
    return out[idx[0], idx[1]]


def _prepare_donor_3d(
    depths: np.ndarray,
    temp_3d: np.ndarray,
    salt_3d: np.ndarray,
    u_3d: np.ndarray,
    v_3d: np.ndarray,
    zeta_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Flood-fill donor fields horizontally on each z-level and cleanly extrapolate vertically
    below the donor seafloor (`ffill` for T/S; gentle decay toward zero for u/v below bottom).
    """
    nz = len(depths)
    z_out = _flood_2d_horizontal(zeta_2d, fallback=0.0)
    t_out = np.empty_like(temp_3d, dtype=np.float64)
    s_out = np.empty_like(salt_3d, dtype=np.float64)
    u_out = np.empty_like(u_3d, dtype=np.float64)
    v_out = np.empty_like(v_3d, dtype=np.float64)

    # First vertical ffill at each wet horizontal column for T/S, zero-fill for deep u/v
    t_work = np.asarray(temp_3d, dtype=np.float64).copy()
    s_work = np.asarray(salt_3d, dtype=np.float64).copy()
    u_work = np.asarray(u_3d, dtype=np.float64).copy()
    v_work = np.asarray(v_3d, dtype=np.float64).copy()

    for k in range(1, nz):
        miss_t = ~np.isfinite(t_work[k]) & np.isfinite(t_work[k - 1])
        if np.any(miss_t):
            t_work[k, miss_t] = t_work[k - 1, miss_t]
        miss_s = ~np.isfinite(s_work[k]) & np.isfinite(s_work[k - 1])
        if np.any(miss_s):
            s_work[k, miss_s] = s_work[k - 1, miss_s]
        # Decay velocity into donor bathymetry to avoid artificial deep bottom jets
        miss_u = ~np.isfinite(u_work[k]) & np.isfinite(u_work[k - 1])
        if np.any(miss_u):
            u_work[k, miss_u] = 0.5 * u_work[k - 1, miss_u]
        miss_v = ~np.isfinite(v_work[k]) & np.isfinite(v_work[k - 1])
        if np.any(miss_v):
            v_work[k, miss_v] = 0.5 * v_work[k - 1, miss_v]

    for k in range(nz):
        fb_t = float(np.nanmedian(t_out[k - 1])) if k > 0 else 25.0
        fb_s = float(np.nanmedian(s_out[k - 1])) if k > 0 else 37.0
        t_out[k] = _flood_2d_horizontal(t_work[k], fallback=fb_t)
        s_out[k] = _flood_2d_horizontal(s_work[k], fallback=fb_s)
        u_out[k] = _flood_2d_horizontal(u_work[k], fallback=0.0)
        v_out[k] = _flood_2d_horizontal(v_work[k], fallback=0.0)

    return z_out, t_out, s_out, u_out, v_out


def _interp_vertical_vectorized(
    donor_depths: np.ndarray,
    donor_field: np.ndarray,
    target_depths_pos: np.ndarray,
) -> np.ndarray:
    """
    Interpolate `donor_field(K_donor, ...)` at positive downward depths `donor_depths(K_donor,)`
    onto `target_depths_pos(N_s, ...)` vectorized across all trailing spatial points.
    """
    z_src = np.asarray(donor_depths, dtype=np.float64)
    src_flat = donor_field.reshape(len(z_src), -1)
    tgt_flat = np.clip(target_depths_pos.reshape(target_depths_pos.shape[0], -1), z_src[0], z_src[-1])
    n_s, n_pts = tgt_flat.shape
    out = np.empty((n_s, n_pts), dtype=np.float64)

    cols = np.arange(n_pts)
    for k in range(n_s):
        zk = tgt_flat[k]
        hi = np.clip(np.searchsorted(z_src, zk, side="right"), 1, len(z_src) - 1)
        lo = hi - 1
        dz = np.maximum(z_src[hi] - z_src[lo], 1e-8)
        w = np.clip((zk - z_src[lo]) / dz, 0.0, 1.0)
        out[k] = (1.0 - w) * src_flat[lo, cols] + w * src_flat[hi, cols]

    return out.reshape(target_depths_pos.shape)


def _interp_donor_slice_to_points(
    donor_ds: xr.Dataset,
    t_idx: int,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    target_h: np.ndarray,
    target_angle: np.ndarray,
    *,
    vtransform: int,
    hc: float,
    s_rho: np.ndarray,
    s_w: np.ndarray,
    cs_r: np.ndarray,
    cs_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate 1 donor time slice onto horizontal target points + vertical s-levels (RHO grid)."""
    d_lats = np.asarray(donor_ds["lat"].values, dtype=np.float64)
    d_lons = np.asarray(donor_ds["lon"].values, dtype=np.float64)
    depths = np.asarray(donor_ds["depth"].values, dtype=np.float64)

    zeta_2d = np.asarray(donor_ds["zeta"].isel(time=t_idx).values, dtype=np.float64)
    temp_3d = np.asarray(donor_ds["temp"].isel(time=t_idx).values, dtype=np.float64)
    salt_3d = np.asarray(donor_ds["salt"].isel(time=t_idx).values, dtype=np.float64)
    u_3d = np.asarray(donor_ds["u"].isel(time=t_idx).values, dtype=np.float64)
    v_3d = np.asarray(donor_ds["v"].isel(time=t_idx).values, dtype=np.float64)

    if len(d_lats) > 1 and d_lats[0] > d_lats[-1]:
        d_lats = d_lats[::-1]
        zeta_2d = zeta_2d[::-1, :]
        temp_3d, salt_3d, u_3d, v_3d = [a[:, ::-1, :] for a in (temp_3d, salt_3d, u_3d, v_3d)]
    if len(d_lons) > 1 and d_lons[0] > d_lons[-1]:
        d_lons = d_lons[::-1]
        zeta_2d = zeta_2d[:, ::-1]
        temp_3d, salt_3d, u_3d, v_3d = [a[:, :, ::-1] for a in (temp_3d, salt_3d, u_3d, v_3d)]
    if len(depths) > 1 and depths[0] > depths[-1]:
        depths = depths[::-1]
        temp_3d, salt_3d, u_3d, v_3d = [a[::-1, :, :] for a in (temp_3d, salt_3d, u_3d, v_3d)]

    z_clean, t_clean, s_clean, u_clean, v_clean = _prepare_donor_3d(
        depths, temp_3d, salt_3d, u_3d, v_3d, zeta_2d
    )

    tgt_lon_adj = np.asarray(target_lon, dtype=np.float64).copy()
    if d_lons.max() > 180.0 and tgt_lon_adj.min() < 0.0:
        tgt_lon_adj = tgt_lon_adj % 360.0
    elif d_lons.min() < 0.0 and tgt_lon_adj.max() > 180.0:
        tgt_lon_adj = ((tgt_lon_adj + 180.0) % 360.0) - 180.0

    # Clamp slightly outside edge points to donor domain bounds cleanly
    lat_cl = np.clip(target_lat, d_lats[0], d_lats[-1])
    lon_cl = np.clip(tgt_lon_adj, d_lons[0], d_lons[-1])
    pts = np.column_stack([lat_cl.ravel(), lon_cl.ravel()])

    zeta_h = RegularGridInterpolator((d_lats, d_lons), z_clean, method="linear")(pts).reshape(target_lat.shape)

    nz = len(depths)
    shape_3d = (nz,) + target_lat.shape
    t_h = np.empty(shape_3d, dtype=np.float64)
    s_h = np.empty(shape_3d, dtype=np.float64)
    u_h = np.empty(shape_3d, dtype=np.float64)
    v_h = np.empty(shape_3d, dtype=np.float64)
    for k in range(nz):
        t_h[k] = RegularGridInterpolator((d_lats, d_lons), t_clean[k], method="linear")(pts).reshape(target_lat.shape)
        s_h[k] = RegularGridInterpolator((d_lats, d_lons), s_clean[k], method="linear")(pts).reshape(target_lat.shape)
        u_h[k] = RegularGridInterpolator((d_lats, d_lons), u_clean[k], method="linear")(pts).reshape(target_lat.shape)
        v_h[k] = RegularGridInterpolator((d_lats, d_lons), v_clean[k], method="linear")(pts).reshape(target_lat.shape)

    z_rho, _, _ = compute_depths_and_hz(
        target_h, zeta_h, hc, s_rho, s_w, cs_r, cs_w, vtransform=vtransform
    )
    depth_pos = np.maximum(-z_rho, 0.0)

    temp_s = np.clip(_interp_vertical_vectorized(depths, t_h, depth_pos), -2.5, 45.0)
    salt_s = np.clip(_interp_vertical_vectorized(depths, s_h, depth_pos), 0.0, 50.0)
    u_east_s = _interp_vertical_vectorized(depths, u_h, depth_pos)
    v_north_s = _interp_vertical_vectorized(depths, v_h, depth_pos)

    cos_a = np.cos(target_angle)[None, ...]
    sin_a = np.sin(target_angle)[None, ...]
    u_rot = u_east_s * cos_a + v_north_s * sin_a
    v_rot = -u_east_s * sin_a + v_north_s * cos_a
    return zeta_h, temp_s, salt_s, u_rot, v_rot


def _try_extract_warm_restart(
    warm_rst_path: Path,
    cycle_dt: datetime,
    *,
    n_s: int,
    mask_rho: np.ndarray,
    tolerance_sec: float = 1800.0,
) -> dict[str, np.ndarray] | None:
    """Return warm-start state dict if `warm_rst_path` contains a valid finite slice near `cycle_dt`."""
    if not warm_rst_path.is_file() or warm_rst_path.stat().st_size == 0:
        return None
    try:
        with xr.open_dataset(warm_rst_path, decode_times=True) as ds:
            if "ocean_time" not in ds:
                return None
            otimes = pd.to_datetime(np.atleast_1d(ds["ocean_time"].values), utc=True)
            diffs = np.abs((otimes - pd.Timestamp(cycle_dt)).total_seconds())
            best = int(np.argmin(diffs))
            if diffs[best] > tolerance_sec:
                return None
            rec = ds.isel(ocean_time=best) if "ocean_time" in ds["temp"].dims else ds
            if "ocean_time" in rec["zeta"].dims:
                rec = rec.isel(ocean_time=0)
            if "two" in rec["temp"].dims:
                rec = rec.isel(two=0)
            if "three" in rec["zeta"].dims:
                rec = rec.isel(three=0)

            zeta = np.asarray(rec["zeta"].values, dtype=np.float64)
            ubar = np.asarray(rec["ubar"].values, dtype=np.float64)
            vbar = np.asarray(rec["vbar"].values, dtype=np.float64)
            u = np.asarray(rec["u"].values, dtype=np.float64)
            v = np.asarray(rec["v"].values, dtype=np.float64)
            temp = np.asarray(rec["temp"].values, dtype=np.float64)
            salt = np.asarray(rec["salt"].values, dtype=np.float64)

            if temp.shape[0] != n_s or zeta.shape != mask_rho.shape:
                return None
            wet = mask_rho > 0.5
            s_wet = salt[:, wet]
            t_wet = temp[:, wet]
            if not (np.all(np.isfinite(t_wet)) and np.all(np.isfinite(s_wet))):
                return None
            if float(np.nanmax(s_wet)) > 55.0 or float(np.nanmin(s_wet)) < 0.0:
                return None
            if float(np.nanmax(t_wet)) > 45.0 or float(np.nanmin(t_wet)) < -3.0:
                return None
            return {
                "zeta": np.nan_to_num(zeta, nan=0.0),
                "ubar": np.nan_to_num(ubar, nan=0.0),
                "vbar": np.nan_to_num(vbar, nan=0.0),
                "u": np.nan_to_num(u, nan=0.0),
                "v": np.nan_to_num(v, nan=0.0),
                "temp": np.nan_to_num(temp, nan=20.0),
                "salt": np.nan_to_num(salt, nan=37.0),
            }
    except Exception:
        return None


def _write_roms_ini(
    out_ini_nc: Path,
    *,
    cycle_dt: datetime,
    time_ref: datetime,
    vtransform: int,
    vstretching: int,
    theta_s: float,
    theta_b: float,
    tcline: float,
    hc: float,
    s_rho: np.ndarray,
    s_w: np.ndarray,
    cs_r: np.ndarray,
    cs_w: np.ndarray,
    state: dict[str, np.ndarray],
) -> Path:
    n_s = len(s_rho)
    n_eta, n_xi = state["zeta"].shape
    out_ini_nc.parent.mkdir(parents=True, exist_ok=True)
    tmp_fp = out_ini_nc.with_suffix(f".nc.tmp.{os.getpid()}")
    t_sec = (cycle_dt - time_ref).total_seconds()
    time_units = f"seconds since {time_ref.strftime('%Y-%m-%d %H:%M:%S')}"

    try:
        with netCDF4.Dataset(tmp_fp, "w", format="NETCDF4") as nc:
            nc.setncattr("type", "ROMS initial conditions file (airblender.ocean.roms_icbc)")
            nc.createDimension("xi_rho", n_xi)
            nc.createDimension("xi_u", n_xi - 1)
            nc.createDimension("xi_v", n_xi)
            nc.createDimension("eta_rho", n_eta)
            nc.createDimension("eta_u", n_eta)
            nc.createDimension("eta_v", n_eta - 1)
            nc.createDimension("s_rho", n_s)
            nc.createDimension("s_w", n_s + 1)
            nc.createDimension("ocean_time", 1)

            for sname, dtype, sval in (
                ("spherical", "i4", 1),
                ("Vtransform", "i4", int(vtransform)),
                ("Vstretching", "i4", int(vstretching)),
                ("theta_s", "f8", float(theta_s)),
                ("theta_b", "f8", float(theta_b)),
                ("Tcline", "f8", float(tcline)),
                ("hc", "f8", float(hc)),
            ):
                nc.createVariable(sname, dtype, ())[...] = sval

            for cname, dim, vals in (
                ("s_rho", "s_rho", s_rho),
                ("s_w", "s_w", s_w),
                ("Cs_r", "s_rho", cs_r),
                ("Cs_w", "s_w", cs_w),
            ):
                nc.createVariable(cname, "f8", (dim,))[:] = vals

            vt = nc.createVariable("ocean_time", "f8", ("ocean_time",))
            vt.units = time_units
            vt.calendar = "standard"
            vt[:] = [t_sec]

            specs = [
                ("zeta", ("ocean_time", "eta_rho", "xi_rho"), "meter"),
                ("ubar", ("ocean_time", "eta_u", "xi_u"), "meter second-1"),
                ("vbar", ("ocean_time", "eta_v", "xi_v"), "meter second-1"),
                ("u", ("ocean_time", "s_rho", "eta_u", "xi_u"), "meter second-1"),
                ("v", ("ocean_time", "s_rho", "eta_v", "xi_v"), "meter second-1"),
                ("temp", ("ocean_time", "s_rho", "eta_rho", "xi_rho"), "Celsius"),
                ("salt", ("ocean_time", "s_rho", "eta_rho", "xi_rho"), "PSU"),
            ]
            for vname, dims, units in specs:
                var = nc.createVariable(vname, "f4", dims, zlib=True, complevel=1)
                var.units = units
                var.time = "ocean_time"
                var[0] = np.asarray(np.nan_to_num(state[vname], nan=0.0), dtype=np.float32)
        os.replace(tmp_fp, out_ini_nc)
    finally:
        if tmp_fp.exists():
            try:
                tmp_fp.unlink()
            except OSError:
                pass
    return out_ini_nc


def _build_bdy_side_vars(
    side: str,
    lon_rho: np.ndarray,
    lat_rho: np.ndarray,
    lon_u: np.ndarray,
    lat_u: np.ndarray,
    lon_v: np.ndarray,
    lat_v: np.ndarray,
    h: np.ndarray,
    angle: np.ndarray,
    mask_rho: np.ndarray,
    mask_u: np.ndarray,
    mask_v: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return 1D strip slices along `side` in `west/east/south/north`."""
    if side == "east":
        return {
            "axis": "eta",
            "lon_r": lon_rho[:, -1], "lat_r": lat_rho[:, -1],
            "lon_u": lon_u[:, -1], "lat_u": lat_u[:, -1],
            "lon_v": lon_v[:, -1], "lat_v": lat_v[:, -1],
            "h_r": h[:, -1], "h_u": 0.5 * (h[:, -2] + h[:, -1]), "h_v": 0.5 * (h[:-1, -1] + h[1:, -1]),
            "ang_r": angle[:, -1], "ang_u": 0.5 * (angle[:, -2] + angle[:, -1]), "ang_v": 0.5 * (angle[:-1, -1] + angle[1:, -1]),
            "m_r": mask_rho[:, -1], "m_u": mask_u[:, -1], "m_v": mask_v[:, -1],
        }
    if side == "west":
        return {
            "axis": "eta",
            "lon_r": lon_rho[:, 0], "lat_r": lat_rho[:, 0],
            "lon_u": lon_u[:, 0], "lat_u": lat_u[:, 0],
            "lon_v": lon_v[:, 0], "lat_v": lat_v[:, 0],
            "h_r": h[:, 0], "h_u": 0.5 * (h[:, 0] + h[:, 1]), "h_v": 0.5 * (h[:-1, 0] + h[1:, 0]),
            "ang_r": angle[:, 0], "ang_u": 0.5 * (angle[:, 0] + angle[:, 1]), "ang_v": 0.5 * (angle[:-1, 0] + angle[1:, 0]),
            "m_r": mask_rho[:, 0], "m_u": mask_u[:, 0], "m_v": mask_v[:, 0],
        }
    if side == "south":
        return {
            "axis": "xi",
            "lon_r": lon_rho[0, :], "lat_r": lat_rho[0, :],
            "lon_u": lon_u[0, :], "lat_u": lat_u[0, :],
            "lon_v": lon_v[0, :], "lat_v": lat_v[0, :],
            "h_r": h[0, :], "h_u": 0.5 * (h[0, :-1] + h[0, 1:]), "h_v": 0.5 * (h[0, :] + h[1, :]),
            "ang_r": angle[0, :], "ang_u": 0.5 * (angle[0, :-1] + angle[0, 1:]), "ang_v": 0.5 * (angle[0, :] + angle[1, :]),
            "m_r": mask_rho[0, :], "m_u": mask_u[0, :], "m_v": mask_v[0, :],
        }
    if side == "north":
        return {
            "axis": "xi",
            "lon_r": lon_rho[-1, :], "lat_r": lat_rho[-1, :],
            "lon_u": lon_u[-1, :], "lat_u": lat_u[-1, :],
            "lon_v": lon_v[-1, :], "lat_v": lat_v[-1, :],
            "h_r": h[-1, :], "h_u": 0.5 * (h[-1, :-1] + h[-1, 1:]), "h_v": 0.5 * (h[-2, :] + h[-1, :]),
            "ang_r": angle[-1, :], "ang_u": 0.5 * (angle[-1, :-1] + angle[-1, 1:]), "ang_v": 0.5 * (angle[-2, :] + angle[-1, :]),
            "m_r": mask_rho[-1, :], "m_u": mask_u[-1, :], "m_v": mask_v[-1, :],
        }
    raise ValueError(f"Unsupported boundary side: {side!r}")


def _depth_avg_transport(u_3d: np.ndarray, h_edge: np.ndarray, zeta_edge: np.ndarray, *, vtransform: int, hc: float, s_rho: np.ndarray, s_w: np.ndarray, cs_r: np.ndarray, cs_w: np.ndarray, mask_edge: np.ndarray) -> np.ndarray:
    _, _, hz = compute_depths_and_hz(
        h_edge, zeta_edge, hc, s_rho, s_w, cs_r, cs_w, vtransform=vtransform
    )
    bar = np.sum(u_3d * hz, axis=0) / np.maximum(np.sum(hz, axis=0), 1e-4)
    return bar * (mask_edge > 0.5)


def build_roms_icbc(
    grid_nc: str | Path,
    ocean_files: Sequence[str | Path],
    out_ini_nc: str | Path,
    out_bdy_nc: str | Path,
    *,
    cycle_dt: str | datetime,
    end_dt: str | datetime,
    vtransform: int = 2,
    vstretching: int = 4,
    theta_s: float = 7.0,
    theta_b: float = 2.0,
    tcline: float = 25.0,
    n_levels: int = 40,
    open_boundaries: Sequence[str] = ("east",),
    warm_rst_path: str | Path | None = None,
    time_ref: datetime = ROMS_TIME_REF,
) -> tuple[Path, Path, bool]:
    """
    Build `ocean_ini.nc` and `ocean_bdy.nc` from daily `OCEAN_*.nc` files (plus optional warm restart).

    Returns `(ini_path, bdy_path, used_warm_restart)`.
    """
    c_dt = (
        cycle_dt.astimezone(timezone.utc)
        if isinstance(cycle_dt, datetime) and cycle_dt.tzinfo
        else pd.to_datetime(cycle_dt, utc=True).to_pydatetime()
    )
    e_dt = (
        end_dt.astimezone(timezone.utc)
        if isinstance(end_dt, datetime) and end_dt.tzinfo
        else pd.to_datetime(end_dt, utc=True).to_pydatetime()
    )

    with netCDF4.Dataset(grid_nc, "r") as gnc:
        lon_rho = np.asarray(gnc.variables["lon_rho"][:], dtype=np.float64)
        lat_rho = np.asarray(gnc.variables["lat_rho"][:], dtype=np.float64)
        lon_u = np.asarray(gnc.variables["lon_u"][:], dtype=np.float64)
        lat_u = np.asarray(gnc.variables["lat_u"][:], dtype=np.float64)
        lon_v = np.asarray(gnc.variables["lon_v"][:], dtype=np.float64)
        lat_v = np.asarray(gnc.variables["lat_v"][:], dtype=np.float64)
        h = np.asarray(gnc.variables["h"][:], dtype=np.float64)
        angle = np.asarray(gnc.variables["angle"][:], dtype=np.float64)
        mask_rho = np.asarray(gnc.variables["mask_rho"][:], dtype=np.float64)
        mask_u = np.asarray(gnc.variables["mask_u"][:], dtype=np.float64)
        mask_v = np.asarray(gnc.variables["mask_v"][:], dtype=np.float64)

    hmin = float(np.nanmin(h[mask_rho > 0.5])) if np.any(mask_rho > 0.5) else float(np.nanmin(h))
    s_rho, s_w, cs_r, cs_w, hc = compute_roms_stretching(
        n_levels,
        vtransform=vtransform,
        vstretching=vstretching,
        theta_s=theta_s,
        theta_b=theta_b,
        tcline=tcline,
        hmin=hmin,
    )

    sorted_files = sorted(Path(p) for p in ocean_files)
    ds_donor = xr.open_mfdataset(
        [str(p) for p in sorted_files],
        combine="by_coords",
        data_vars="minimal",
        coords="minimal",
        compat="override",
    )

    used_warm = False
    try:
        donor_times = pd.to_datetime(ds_donor["time"].values, utc=True)

        # 1. Initial Conditions (warm restart preferred, otherwise cold-start from donor time 0)
        warm_state = (
            _try_extract_warm_restart(Path(warm_rst_path), c_dt, n_s=n_levels, mask_rho=mask_rho)
            if warm_rst_path
            else None
        )
        if warm_state is not None:
            print(f"[OceanICBC] Warm-restarting ocean_ini.nc from {warm_rst_path}")
            used_warm = True
            ini_state = warm_state
        else:
            t0_idx = int(np.argmin(np.abs((donor_times - pd.Timestamp(c_dt)).total_seconds())))
            print(f"[OceanICBC] Cold-starting ocean_ini.nc from donor slice {donor_times[t0_idx].isoformat()}")
            zeta_r, temp_r, salt_r, u_r, v_r = _interp_donor_slice_to_points(
                ds_donor,
                t0_idx,
                lat_rho,
                lon_rho,
                h,
                angle,
                vtransform=vtransform,
                hc=hc,
                s_rho=s_rho,
                s_w=s_w,
                cs_r=cs_r,
                cs_w=cs_w,
            )
            zeta_m = zeta_r * (mask_rho > 0.5)
            temp_m = np.where(mask_rho[None, :, :] > 0.5, temp_r, 0.0)
            salt_m = np.where(mask_rho[None, :, :] > 0.5, salt_r, 0.0)
            u_s = 0.5 * (u_r[:, :, :-1] + u_r[:, :, 1:]) * (mask_u[None, :, :] > 0.5)
            v_s = 0.5 * (v_r[:, :-1, :] + v_r[:, 1:, :]) * (mask_v[None, :, :] > 0.5)
            h_u = 0.5 * (h[:, :-1] + h[:, 1:])
            h_v = 0.5 * (h[:-1, :] + h[1:, :])
            z_u = 0.5 * (zeta_m[:, :-1] + zeta_m[:, 1:])
            z_v = 0.5 * (zeta_m[:-1, :] + zeta_m[1:, :])
            ubar = _depth_avg_transport(
                u_s, h_u, z_u, vtransform=vtransform, hc=hc, s_rho=s_rho, s_w=s_w, cs_r=cs_r, cs_w=cs_w, mask_edge=mask_u
            )
            vbar = _depth_avg_transport(
                v_s, h_v, z_v, vtransform=vtransform, hc=hc, s_rho=s_rho, s_w=s_w, cs_r=cs_r, cs_w=cs_w, mask_edge=mask_v
            )
            ini_state = {
                "zeta": zeta_m,
                "ubar": ubar,
                "vbar": vbar,
                "u": u_s,
                "v": v_s,
                "temp": temp_m,
                "salt": salt_m,
            }

        ini_fp = _write_roms_ini(
            Path(out_ini_nc),
            cycle_dt=c_dt,
            time_ref=time_ref,
            vtransform=vtransform,
            vstretching=vstretching,
            theta_s=theta_s,
            theta_b=theta_b,
            tcline=tcline,
            hc=hc,
            s_rho=s_rho,
            s_w=s_w,
            cs_r=cs_r,
            cs_w=cs_w,
            state=ini_state,
        )

        # 2. Lateral Open Boundaries (ocean_bdy.nc)
        bdy_indices = [
            i
            for i, ts in enumerate(donor_times)
            if c_dt - timedelta(hours=3) <= ts.to_pydatetime() <= e_dt + timedelta(hours=3)
        ]
        if not bdy_indices:
            bdy_indices = list(range(len(donor_times)))
        bry_days = np.array(
            [(donor_times[i].to_pydatetime() - time_ref).total_seconds() / 86400.0 for i in bdy_indices],
            dtype=np.float64,
        )

        bdy_fp = Path(out_bdy_nc)
        bdy_fp.parent.mkdir(parents=True, exist_ok=True)
        tmp_bdy = bdy_fp.with_suffix(f".nc.tmp.{os.getpid()}")
        sides = [str(s).strip().lower() for s in open_boundaries]
        side_geoms = {
            side: _build_bdy_side_vars(
                side, lon_rho, lat_rho, lon_u, lat_u, lon_v, lat_v, h, angle, mask_rho, mask_u, mask_v
            )
            for side in sides
        }

        try:
            with netCDF4.Dataset(tmp_bdy, "w", format="NETCDF4") as nc:
                nc.setncattr("type", "ROMS lateral boundary file (airblender.ocean.roms_icbc)")
                n_eta, n_xi = lon_rho.shape
                nc.createDimension("xi_rho", n_xi)
                nc.createDimension("xi_u", n_xi - 1)
                nc.createDimension("xi_v", n_xi)
                nc.createDimension("eta_rho", n_eta)
                nc.createDimension("eta_u", n_eta)
                nc.createDimension("eta_v", n_eta - 1)
                nc.createDimension("s_rho", n_levels)
                nc.createDimension("s_w", n_levels + 1)
                nc.createDimension("bry_time", len(bry_days))

                for sname, dtype, sval in (
                    ("spherical", "i4", 1),
                    ("Vtransform", "i4", int(vtransform)),
                    ("Vstretching", "i4", int(vstretching)),
                    ("theta_s", "f8", float(theta_s)),
                    ("theta_b", "f8", float(theta_b)),
                    ("Tcline", "f8", float(tcline)),
                    ("hc", "f8", float(hc)),
                ):
                    nc.createVariable(sname, dtype, ())[...] = sval
                for cname, dim, vals in (
                    ("s_rho", "s_rho", s_rho),
                    ("s_w", "s_w", s_w),
                    ("Cs_r", "s_rho", cs_r),
                    ("Cs_w", "s_w", cs_w),
                ):
                    nc.createVariable(cname, "f8", (dim,))[:] = vals

                vb = nc.createVariable("bry_time", "f8", ("bry_time",))
                vb.units = f"days since {time_ref.strftime('%Y-%m-%d %H:%M:%S')}"
                vb.calendar = "standard"
                vb[:] = bry_days

                for side, geom in side_geoms.items():
                    axis = geom["axis"]
                    dim_r = f"{axis}_rho"
                    dim_u = f"{axis}_u"
                    dim_v = f"{axis}_v"

                    n_t = len(bdy_indices)
                    n_r = len(geom["lon_r"])
                    n_u = len(geom["lon_u"])
                    n_v = len(geom["lon_v"])

                    zeta_arr = np.zeros((n_t, n_r), dtype=np.float32)
                    ubar_arr = np.zeros((n_t, n_u), dtype=np.float32)
                    vbar_arr = np.zeros((n_t, n_v), dtype=np.float32)
                    u_arr = np.zeros((n_t, n_levels, n_u), dtype=np.float32)
                    v_arr = np.zeros((n_t, n_levels, n_v), dtype=np.float32)
                    temp_arr = np.zeros((n_t, n_levels, n_r), dtype=np.float32)
                    salt_arr = np.zeros((n_t, n_levels, n_r), dtype=np.float32)

                    for it_out, it_src in enumerate(bdy_indices):
                        zr, tr, sr, _, _ = _interp_donor_slice_to_points(
                            ds_donor,
                            it_src,
                            geom["lat_r"],
                            geom["lon_r"],
                            geom["h_r"],
                            geom["ang_r"],
                            vtransform=vtransform,
                            hc=hc,
                            s_rho=s_rho,
                            s_w=s_w,
                            cs_r=cs_r,
                            cs_w=cs_w,
                        )
                        zu, _, _, uu, _ = _interp_donor_slice_to_points(
                            ds_donor,
                            it_src,
                            geom["lat_u"],
                            geom["lon_u"],
                            geom["h_u"],
                            geom["ang_u"],
                            vtransform=vtransform,
                            hc=hc,
                            s_rho=s_rho,
                            s_w=s_w,
                            cs_r=cs_r,
                            cs_w=cs_w,
                        )
                        zv, _, _, _, vv = _interp_donor_slice_to_points(
                            ds_donor,
                            it_src,
                            geom["lat_v"],
                            geom["lon_v"],
                            geom["h_v"],
                            geom["ang_v"],
                            vtransform=vtransform,
                            hc=hc,
                            s_rho=s_rho,
                            s_w=s_w,
                            cs_r=cs_r,
                            cs_w=cs_w,
                        )

                        mr = geom["m_r"] > 0.5
                        mu = geom["m_u"] > 0.5
                        mv = geom["m_v"] > 0.5
                        zr_m = np.where(mr, zr, 0.0)
                        uu_m = np.where(mu[None, :], uu, 0.0)
                        vv_m = np.where(mv[None, :], vv, 0.0)

                        zeta_arr[it_out] = zr_m
                        temp_arr[it_out] = np.where(mr[None, :], tr, 0.0)
                        salt_arr[it_out] = np.where(mr[None, :], sr, 0.0)
                        u_arr[it_out] = uu_m
                        v_arr[it_out] = vv_m
                        ubar_arr[it_out] = _depth_avg_transport(
                            uu_m,
                            geom["h_u"],
                            np.where(mu, zu, 0.0),
                            vtransform=vtransform,
                            hc=hc,
                            s_rho=s_rho,
                            s_w=s_w,
                            cs_r=cs_r,
                            cs_w=cs_w,
                            mask_edge=geom["m_u"],
                        )
                        vbar_arr[it_out] = _depth_avg_transport(
                            vv_m,
                            geom["h_v"],
                            np.where(mv, zv, 0.0),
                            vtransform=vtransform,
                            hc=hc,
                            s_rho=s_rho,
                            s_w=s_w,
                            cs_r=cs_r,
                            cs_w=cs_w,
                            mask_edge=geom["m_v"],
                        )

                    bdy_vars = [
                        (f"zeta_{side}", ("bry_time", dim_r), zeta_arr, "meter"),
                        (f"ubar_{side}", ("bry_time", dim_u), ubar_arr, "meter second-1"),
                        (f"vbar_{side}", ("bry_time", dim_v), vbar_arr, "meter second-1"),
                        (f"u_{side}", ("bry_time", "s_rho", dim_u), u_arr, "meter second-1"),
                        (f"v_{side}", ("bry_time", "s_rho", dim_v), v_arr, "meter second-1"),
                        (f"temp_{side}", ("bry_time", "s_rho", dim_r), temp_arr, "Celsius"),
                        (f"salt_{side}", ("bry_time", "s_rho", dim_r), salt_arr, "PSU"),
                    ]
                    for vname, dims, arr, units in bdy_vars:
                        v = nc.createVariable(vname, "f4", dims, zlib=True, complevel=1)
                        v.units = units
                        v.time = "bry_time"
                        v[:] = np.nan_to_num(arr, nan=0.0)
            os.replace(tmp_bdy, bdy_fp)
        finally:
            if tmp_bdy.exists():
                try:
                    tmp_bdy.unlink()
                except OSError:
                    pass
    finally:
        ds_donor.close()

    print(f"[OceanICBC] Wrote {ini_fp.name} & {bdy_fp.name} ({len(bry_days)} bdy steps, warm_restart={used_warm})")
    return ini_fp, bdy_fp, used_warm


def build_arg_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    if parser is None:
        parser = argparse.ArgumentParser(
            prog="airblender prep-roms-icbc",
            description="Generate ROMS ocean_ini.nc and ocean_bdy.nc from daily global ocean NetCDFs.",
        )
    parser.add_argument("--grid", required=True)
    parser.add_argument("--ocean-files", nargs="+", required=True)
    parser.add_argument("--out-ini", required=True)
    parser.add_argument("--out-bdy", required=True)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--n-levels", type=int, default=40)
    parser.add_argument("--open-boundaries", nargs="+", default=["east"])
    parser.add_argument("--warm-rst", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    build_roms_icbc(
        args.grid,
        args.ocean_files,
        args.out_ini,
        args.out_bdy,
        cycle_dt=args.start_date,
        end_dt=args.end_date,
        n_levels=args.n_levels,
        open_boundaries=args.open_boundaries,
        warm_rst_path=args.warm_rst,
    )
