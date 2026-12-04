"""Offline 1-way ROMS2ROMS parent-to-child nesting (`ocean_ini.nc` and `ocean_bdy.nc`)."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from typing import Any, Sequence

import netCDF4
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from airblender.ocean.roms_icbc import (
    ROMS_TIME_REF,
    _build_bdy_side_vars,
    _depth_avg_transport,
    _flood_2d_horizontal,
    _interp_vertical_vectorized,
    _try_extract_warm_restart,
    _write_roms_ini,
)
from airblender.ocean.vgrid import compute_depths_and_hz, compute_roms_stretching


def _parse_utc(dt_val: str | datetime) -> datetime:
    if isinstance(dt_val, datetime):
        return dt_val.astimezone(timezone.utc) if dt_val.tzinfo else dt_val.replace(tzinfo=timezone.utc)
    return pd.to_datetime(dt_val, utc=True).to_pydatetime()


def _staggered_to_rho(
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    mask_u: np.ndarray,
    mask_v: np.ndarray,
    angle: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Average parent staggered C-grid `(u, v)` onto RHO points and rotate to `(east, north)`."""
    is_3d = u_arr.ndim == 3
    if not is_3d:
        u_arr = u_arr[None, :, :]
        v_arr = v_arr[None, :, :]

    nz, n_eta, _ = u_arr.shape
    n_xi = v_arr.shape[2]
    u_rho = np.full((nz, n_eta, n_xi), np.nan, dtype=np.float64)
    v_rho = np.full((nz, n_eta, n_xi), np.nan, dtype=np.float64)

    mu = mask_u > 0.5
    mv = mask_v > 0.5
    u_masked = np.where(mu[None, :, :], u_arr, np.nan)
    v_masked = np.where(mv[None, :, :], v_arr, np.nan)

    # Interior averages preserving wet-only neighbors when adjacent to coastline
    for k in range(nz):
        uk_l = u_masked[k, :, :-1]
        uk_r = u_masked[k, :, 1:]
        cnt_u = np.isfinite(uk_l).astype(np.float64) + np.isfinite(uk_r).astype(np.float64)
        sum_u = np.nan_to_num(uk_l, nan=0.0) + np.nan_to_num(uk_r, nan=0.0)
        u_rho[k, :, 1:-1] = np.where(cnt_u > 0, sum_u / np.maximum(cnt_u, 1.0), np.nan)
        u_rho[k, :, 0] = u_masked[k, :, 0]
        u_rho[k, :, -1] = u_masked[k, :, -1]

        vk_b = v_masked[k, :-1, :]
        vk_t = v_masked[k, 1:, :]
        cnt_v = np.isfinite(vk_b).astype(np.float64) + np.isfinite(vk_t).astype(np.float64)
        sum_v = np.nan_to_num(vk_b, nan=0.0) + np.nan_to_num(vk_t, nan=0.0)
        v_rho[k, 1:-1, :] = np.where(cnt_v > 0, sum_v / np.maximum(cnt_v, 1.0), np.nan)
        v_rho[k, 0, :] = v_masked[k, 0, :]
        v_rho[k, -1, :] = v_masked[k, -1, :]

        u_rho[k] = _flood_2d_horizontal(u_rho[k], fallback=0.0)
        v_rho[k] = _flood_2d_horizontal(v_rho[k], fallback=0.0)

    cos_a = np.cos(angle)[None, :, :]
    sin_a = np.sin(angle)[None, :, :]
    u_east = u_rho * cos_a - v_rho * sin_a
    v_north = u_rho * sin_a + v_rho * cos_a
    if not is_3d:
        return u_east[0], v_north[0]
    return u_east, v_north


class _HorizInterpolator:
    """Fast horizontal interpolator (separable RegularGrid when rectilinear, else cKDTree IDW)."""

    def __init__(self, p_lat: np.ndarray, p_lon: np.ndarray) -> None:
        lat_1d = p_lat[:, 0]
        lon_1d = p_lon[0, :]
        is_rect = (
            len(lat_1d) > 1
            and len(lon_1d) > 1
            and float(np.max(np.abs(p_lat - lat_1d[:, None]))) < 1e-5
            and float(np.max(np.abs(p_lon - lon_1d[None, :]))) < 1e-5
            and bool(np.all(np.diff(lat_1d) > 0))
            and bool(np.all(np.diff(lon_1d) > 0))
        )
        self.is_rect = is_rect
        self.lat_1d = lat_1d
        self.lon_1d = lon_1d
        self.p_lat = p_lat
        self.p_lon = p_lon
        self._tree = None if is_rect else cKDTree(np.column_stack([p_lat.ravel(), p_lon.ravel()]))

    def interp(self, field: np.ndarray, tgt_lat: np.ndarray, tgt_lon: np.ndarray) -> np.ndarray:
        """Interpolate a 2D or 3D `(nz, eta, xi)` parent field onto `tgt_lat`/`tgt_lon` shape."""
        is_3d = field.ndim == 3
        arr = field if is_3d else field[None, :, :]
        lat_cl = np.clip(tgt_lat, float(self.p_lat.min()), float(self.p_lat.max()))
        lon_cl = np.clip(tgt_lon, float(self.p_lon.min()), float(self.p_lon.max()))
        pts = np.column_stack([lat_cl.ravel(), lon_cl.ravel()])

        out = np.empty((arr.shape[0],) + tgt_lat.shape, dtype=np.float64)
        if self.is_rect:
            for k in range(arr.shape[0]):
                rgi = RegularGridInterpolator((self.lat_1d, self.lon_1d), arr[k], method="linear")
                out[k] = rgi(pts).reshape(tgt_lat.shape)
        else:
            dists, idxs = self._tree.query(pts, k=4)
            w = 1.0 / np.maximum(dists, 1e-12) ** 2
            w /= np.sum(w, axis=1, keepdims=True)
            for k in range(arr.shape[0]):
                flat = arr[k].ravel()[idxs]
                out[k] = np.sum(flat * w, axis=1).reshape(tgt_lat.shape)

        return out if is_3d else out[0]


def _index_stream_records(files: Sequence[Path]) -> list[tuple[datetime, Path, int]]:
    """Index `(utc_datetime, file_path, time_idx)` across ROMS output files, newest file wins on ties."""
    by_iso: dict[str, tuple[datetime, Path, int]] = {}
    for fp in sorted(files):
        with netCDF4.Dataset(fp, "r") as ds:
            tvar = ds.variables["ocean_time"]
            t_units = str(getattr(tvar, "units", "seconds since 2000-01-01 00:00:00"))
            t_cal = str(getattr(tvar, "calendar", "standard"))
            dt_vals = netCDF4.num2date(tvar[:], units=t_units, calendar=t_cal)
            for idx, raw_dt in enumerate(dt_vals):
                iso_raw = raw_dt.isoformat() if hasattr(raw_dt, "isoformat") else str(raw_dt)
                ts = pd.Timestamp(iso_raw)
                ts = ts.tz_localize(timezone.utc) if ts.tzinfo is None else ts.tz_convert(timezone.utc)
                dt_py = ts.to_pydatetime()
                by_iso[dt_py.strftime("%Y-%m-%dT%H:%M:%SZ")] = (dt_py, fp, idx)
    return [by_iso[k] for k in sorted(by_iso)]


def _read_parent_3d_slab(
    rec: tuple[datetime, Path, int],
    *,
    j_sl: slice,
    i_sl: slice,
    j_v_sl: slice,
    i_u_sl: slice,
    p_mask_rho: np.ndarray,
    p_mask_u: np.ndarray,
    p_mask_v: np.ndarray,
    p_angle: np.ndarray,
) -> dict[str, np.ndarray]:
    """Read & horizontally flood-fill one cropped parent `ocean_his` 3D snapshot."""
    _, fp, ti = rec
    with netCDF4.Dataset(fp, "r") as ds:
        zeta_raw = np.asarray(np.ma.filled(ds.variables["zeta"][ti, j_sl, i_sl], np.nan), dtype=np.float64)
        temp_raw = np.asarray(np.ma.filled(ds.variables["temp"][ti, :, j_sl, i_sl], np.nan), dtype=np.float64)
        salt_raw = np.asarray(np.ma.filled(ds.variables["salt"][ti, :, j_sl, i_sl], np.nan), dtype=np.float64)
        u_raw = np.asarray(np.ma.filled(ds.variables["u"][ti, :, j_sl, i_u_sl], np.nan), dtype=np.float64)
        v_raw = np.asarray(np.ma.filled(ds.variables["v"][ti, :, j_v_sl, i_sl], np.nan), dtype=np.float64)

    wet_r = p_mask_rho > 0.5
    zeta = _flood_2d_horizontal(np.where(wet_r, zeta_raw, np.nan), fallback=0.0)
    nz = temp_raw.shape[0]
    temp = np.empty_like(temp_raw, dtype=np.float64)
    salt = np.empty_like(salt_raw, dtype=np.float64)
    for k in range(nz):
        temp[k] = _flood_2d_horizontal(np.where(wet_r, temp_raw[k], np.nan), fallback=24.0)
        salt[k] = _flood_2d_horizontal(np.where(wet_r, salt_raw[k], np.nan), fallback=39.0)

    u_east, v_north = _staggered_to_rho(u_raw, v_raw, p_mask_u, p_mask_v, p_angle)
    return {"zeta": zeta, "temp": temp, "salt": salt, "u_east": u_east, "v_north": v_north}


def _read_parent_2d_barotropic(
    rec: tuple[datetime, Path, int],
    *,
    j_sl: slice,
    i_sl: slice,
    j_v_sl: slice,
    i_u_sl: slice,
    p_mask_rho: np.ndarray,
    p_mask_u: np.ndarray,
    p_mask_v: np.ndarray,
    p_angle: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read `(zeta, ubar_east, vbar_north)` from cropped parent `ocean_qck` or `ocean_his`."""
    _, fp, ti = rec
    wet_r = p_mask_rho > 0.5
    with netCDF4.Dataset(fp, "r") as ds:
        zeta_raw = np.asarray(np.ma.filled(ds.variables["zeta"][ti, j_sl, i_sl], np.nan), dtype=np.float64)
        zeta = _flood_2d_horizontal(np.where(wet_r, zeta_raw, np.nan), fallback=0.0)
        if "ubar_eastward" in ds.variables and "vbar_northward" in ds.variables:
            ue_raw = np.asarray(np.ma.filled(ds.variables["ubar_eastward"][ti, j_sl, i_sl], np.nan), dtype=np.float64)
            vn_raw = np.asarray(np.ma.filled(ds.variables["vbar_northward"][ti, j_sl, i_sl], np.nan), dtype=np.float64)
            ubar_e = _flood_2d_horizontal(np.where(wet_r, ue_raw, np.nan), fallback=0.0)
            vbar_n = _flood_2d_horizontal(np.where(wet_r, vn_raw, np.nan), fallback=0.0)
        else:
            ubar_raw = np.asarray(np.ma.filled(ds.variables["ubar"][ti, j_sl, i_u_sl], np.nan), dtype=np.float64)
            vbar_raw = np.asarray(np.ma.filled(ds.variables["vbar"][ti, j_v_sl, i_sl], np.nan), dtype=np.float64)
            ubar_e, vbar_n = _staggered_to_rho(ubar_raw, vbar_raw, p_mask_u, p_mask_v, p_angle)
    return zeta, ubar_e, vbar_n


def build_roms_nested_icbc(
    child_grid_nc: str | Path,
    parent_run_dir: str | Path,
    out_ini_nc: str | Path,
    out_bdy_nc: str | Path,
    *,
    cycle_dt: str | datetime,
    end_dt: str | datetime,
    vtransform: int = 2,
    vstretching: int = 4,
    theta_s: float = 6.0,
    theta_b: float = 0.1,
    tcline: float = 15.0,
    n_levels: int = 24,
    open_boundaries: Sequence[str] = ("west", "south", "east", "north"),
    bdy_interval_minutes: int = 30,
    warm_rst_path: str | Path | None = None,
    time_ref: datetime = ROMS_TIME_REF,
) -> tuple[Path, Path, bool]:
    """
    Generate child `ocean_ini.nc` and `ocean_bdy.nc` from a coarser parent ROMS run.

    Uses barotropic/baroclinic splitting: high-frequency `(zeta, ubar, vbar)` is sampled
    from parent `ocean_qck*.nc` every `bdy_interval_minutes`, while 3D `(temp, salt, u, v)`
    is linearly interpolated in time from parent `ocean_his*.nc` and adjusted vertically so
    the boundary velocity integral matches parent barotropic transport identically.
    """
    c_dt = _parse_utc(cycle_dt)
    e_dt = _parse_utc(end_dt)
    p_dir = Path(parent_run_dir)
    p_grd = p_dir / "ocean_grd.nc"
    if not p_grd.is_file():
        raise FileNotFoundError(f"Parent ocean_grd.nc not found in {p_dir}")

    his_files = sorted(p_dir.glob("ocean_his*.nc"))
    if not his_files:
        raise FileNotFoundError(f"No parent ocean_his*.nc files found in {p_dir}")
    qck_files = sorted(p_dir.glob("ocean_qck*.nc"))

    with netCDF4.Dataset(child_grid_nc, "r") as gnc:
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

    c_hmin = float(np.nanmin(h[mask_rho > 0.5])) if np.any(mask_rho > 0.5) else float(np.nanmin(h))
    s_rho, s_w, cs_r, cs_w, hc = compute_roms_stretching(
        n_levels, vtransform=vtransform, vstretching=vstretching,
        theta_s=theta_s, theta_b=theta_b, tcline=tcline, hmin=c_hmin,
    )

    # Spatial bbox crop around child grid for fast parent slab extraction
    lat_lo, lat_hi = float(lat_rho.min()) - 0.15, float(lat_rho.max()) + 0.15
    lon_lo, lon_hi = float(lon_rho.min()) - 0.15, float(lon_rho.max()) + 0.15
    with netCDF4.Dataset(p_grd, "r") as pg:
        full_lat = np.asarray(pg.variables["lat_rho"][:], dtype=np.float64)
        full_lon = np.asarray(pg.variables["lon_rho"][:], dtype=np.float64)
        in_box = (full_lat >= lat_lo) & (full_lat <= lat_hi) & (full_lon >= lon_lo) & (full_lon <= lon_hi)
        if np.any(in_box):
            jj, ii = np.where(in_box)
            j0 = max(0, int(jj.min()) - 4)
            j1 = min(full_lat.shape[0], int(jj.max()) + 5)
            i0 = max(0, int(ii.min()) - 4)
            i1 = min(full_lat.shape[1], int(ii.max()) + 5)
        else:
            j0, j1 = 0, full_lat.shape[0]
            i0, i1 = 0, full_lat.shape[1]

        j_sl = slice(j0, j1)
        i_sl = slice(i0, i1)
        j_v_sl = slice(j0, j1 - 1)
        i_u_sl = slice(i0, i1 - 1)

        p_lat = full_lat[j_sl, i_sl]
        p_lon = full_lon[j_sl, i_sl]
        p_h = np.asarray(pg.variables["h"][j_sl, i_sl], dtype=np.float64)
        p_angle = np.asarray(pg.variables["angle"][j_sl, i_sl], dtype=np.float64)
        p_mask_rho = np.asarray(pg.variables["mask_rho"][j_sl, i_sl], dtype=np.float64)
        p_mask_u = np.asarray(pg.variables["mask_u"][j_sl, i_u_sl], dtype=np.float64)
        p_mask_v = np.asarray(pg.variables["mask_v"][j_v_sl, i_sl], dtype=np.float64)

    with netCDF4.Dataset(his_files[0], "r") as ph0:
        p_vtrans = int(ph0.variables["Vtransform"][:]) if "Vtransform" in ph0.variables else 2
        p_hc = float(ph0.variables["hc"][:]) if "hc" in ph0.variables else 25.0
        p_s_rho = np.asarray(ph0.variables["s_rho"][:], dtype=np.float64)
        p_cs_r = np.asarray(ph0.variables["Cs_r"][:], dtype=np.float64)
        p_s_w = np.asarray(ph0.variables["s_w"][:], dtype=np.float64) if "s_w" in ph0.variables else np.linspace(-1.0, 0.0, len(p_s_rho) + 1)
        p_cs_w = np.asarray(ph0.variables["Cs_w"][:], dtype=np.float64) if "Cs_w" in ph0.variables else np.linspace(-1.0, 0.0, len(p_s_rho) + 1)

    horiz = _HorizInterpolator(p_lat, p_lon)
    crop_kw: dict[str, Any] = {
        "j_sl": j_sl,
        "i_sl": i_sl,
        "j_v_sl": j_v_sl,
        "i_u_sl": i_u_sl,
        "p_mask_rho": p_mask_rho,
        "p_mask_u": p_mask_u,
        "p_mask_v": p_mask_v,
        "p_angle": p_angle,
    }

    his_records = _index_stream_records(his_files)
    qck_records = _index_stream_records(qck_files) if qck_files else []
    his_epochs = np.array([r[0].timestamp() for r in his_records], dtype=np.float64)

    def _interp_his_to_points(
        slab: dict[str, np.ndarray],
        tgt_lat: np.ndarray,
        tgt_lon: np.ndarray,
        tgt_h: np.ndarray,
        tgt_angle: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        zeta_t = horiz.interp(slab["zeta"], tgt_lat, tgt_lon)
        h_p_t = np.maximum(horiz.interp(p_h, tgt_lat, tgt_lon), 1.0)
        z_p, _, _ = compute_depths_and_hz(
            h_p_t, zeta_t, p_hc, p_s_rho, p_s_w, p_cs_r, p_cs_w, vtransform=p_vtrans
        )
        z_c, _, _ = compute_depths_and_hz(
            tgt_h, zeta_t, hc, s_rho, s_w, cs_r, cs_w, vtransform=vtransform
        )
        # Convert upward z to downward positive depth ordered shallow -> deep (`[::-1]`)
        depth_p = np.maximum(-z_p[::-1], 0.0)
        depth_c = np.maximum(-z_c, 0.0)

        t_h = horiz.interp(slab["temp"][::-1], tgt_lat, tgt_lon)
        s_h = horiz.interp(slab["salt"][::-1], tgt_lat, tgt_lon)
        ue_h = horiz.interp(slab["u_east"][::-1], tgt_lat, tgt_lon)
        vn_h = horiz.interp(slab["v_north"][::-1], tgt_lat, tgt_lon)

        n_pts = tgt_lat.size
        dp_flat = depth_p.reshape(len(p_s_rho), n_pts)
        dc_flat = depth_c.reshape(n_levels, n_pts)
        t_out = np.empty((n_levels, n_pts), dtype=np.float64)
        s_out = np.empty((n_levels, n_pts), dtype=np.float64)
        ue_out = np.empty((n_levels, n_pts), dtype=np.float64)
        vn_out = np.empty((n_levels, n_pts), dtype=np.float64)

        tf = t_h.reshape(len(p_s_rho), n_pts)
        sf = s_h.reshape(len(p_s_rho), n_pts)
        uf = ue_h.reshape(len(p_s_rho), n_pts)
        vf = vn_h.reshape(len(p_s_rho), n_pts)
        for p in range(n_pts):
            zp = dp_flat[:, p]
            zc = np.clip(dc_flat[:, p], zp[0], zp[-1])
            t_out[:, p] = np.interp(zc, zp, tf[:, p])
            s_out[:, p] = np.interp(zc, zp, sf[:, p])
            ue_out[:, p] = np.interp(zc, zp, uf[:, p])
            vn_out[:, p] = np.interp(zc, zp, vf[:, p])

        sh = (n_levels,) + tgt_lat.shape
        t_s = np.clip(t_out.reshape(sh), -2.5, 45.0)
        s_s = np.clip(s_out.reshape(sh), 0.0, 50.0)
        ue_s = ue_out.reshape(sh)
        vn_s = vn_out.reshape(sh)
        cos_c = np.cos(tgt_angle)[None, ...]
        sin_c = np.sin(tgt_angle)[None, ...]
        u_rot = ue_s * cos_c + vn_s * sin_c
        v_rot = -ue_s * sin_c + vn_s * cos_c
        return zeta_t, t_s, s_s, u_rot, v_rot

    # 1. Initial Conditions (warm restart preferred, else parent ocean_his at cycle_dt)
    used_warm = False
    warm_state = (
        _try_extract_warm_restart(Path(warm_rst_path), c_dt, n_s=n_levels, mask_rho=mask_rho)
        if warm_rst_path
        else None
    )
    if warm_state is not None:
        print(f"[OceanNest] Warm-restarting child ocean_ini.nc from {warm_rst_path}")
        used_warm = True
        ini_state = warm_state
    else:
        t0_idx = int(np.argmin(np.abs(his_epochs - c_dt.timestamp())))
        print(f"[OceanNest] Cold-starting child ocean_ini.nc from parent slice {his_records[t0_idx][0].isoformat()}")
        slab0 = _read_parent_3d_slab(his_records[t0_idx], **crop_kw)
        zeta_r, temp_r, salt_r, u_r, v_r = _interp_his_to_points(slab0, lat_rho, lon_rho, h, angle)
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
        ini_state = {"zeta": zeta_m, "ubar": ubar, "vbar": vbar, "u": u_s, "v": v_s, "temp": temp_m, "salt": salt_m}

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

    # 2. Lateral Open Boundaries (high-freq ocean_qck barotropic + temporally bracketed 3D ocean_his)
    raw_bdy_src = qck_records if qck_records else his_records
    w_lo = c_dt - timedelta(hours=1)
    w_hi = e_dt + timedelta(hours=1)
    min_gap_sec = max(60.0, float(bdy_interval_minutes) * 60.0 - 5.0)
    bdy_records: list[tuple[datetime, Path, int]] = []
    last_kept: datetime | None = None
    for rec in raw_bdy_src:
        dt_r = rec[0]
        if w_lo <= dt_r <= w_hi:
            if last_kept is None or (dt_r - last_kept).total_seconds() >= min_gap_sec:
                bdy_records.append(rec)
                last_kept = dt_r
    if not bdy_records:
        bdy_records = raw_bdy_src

    bry_days = np.array([(r[0] - time_ref).total_seconds() / 86400.0 for r in bdy_records], dtype=np.float64)
    sides = [str(s).strip().lower() for s in open_boundaries]
    side_geoms = {
        side: _build_bdy_side_vars(
            side, lon_rho, lat_rho, lon_u, lat_u, lon_v, lat_v, h, angle, mask_rho, mask_u, mask_v
        )
        for side in sides
    }

    slab_cache: dict[int, dict[str, np.ndarray]] = {}

    def _get_his_slab(idx: int) -> dict[str, np.ndarray]:
        if idx not in slab_cache:
            if len(slab_cache) > 4:
                slab_cache.clear()
            slab_cache[idx] = _read_parent_3d_slab(his_records[idx], **crop_kw)
        return slab_cache[idx]

    side_buffers: dict[str, dict[str, np.ndarray]] = {}
    n_t = len(bdy_records)
    for side, geom in side_geoms.items():
        n_r = len(geom["lon_r"])
        n_u = len(geom["lon_u"])
        n_v = len(geom["lon_v"])
        side_buffers[side] = {
            "zeta": np.zeros((n_t, n_r), dtype=np.float32),
            "ubar": np.zeros((n_t, n_u), dtype=np.float32),
            "vbar": np.zeros((n_t, n_v), dtype=np.float32),
            "u": np.zeros((n_t, n_levels, n_u), dtype=np.float32),
            "v": np.zeros((n_t, n_levels, n_v), dtype=np.float32),
            "temp": np.zeros((n_t, n_levels, n_r), dtype=np.float32),
            "salt": np.zeros((n_t, n_levels, n_r), dtype=np.float32),
        }

    for it_out, b_rec in enumerate(bdy_records):
        t_epoch = b_rec[0].timestamp()
        z_qck, ue_bar_qck, vn_bar_qck = _read_parent_2d_barotropic(b_rec, **crop_kw)

        # Bracket between nearest parent ocean_his timestamps for smooth 3D baroclinic profiles
        hi_idx = int(np.searchsorted(his_epochs, t_epoch, side="right"))
        hi_idx = max(0, min(len(his_records) - 1, hi_idx))
        lo_idx = max(0, hi_idx - 1)
        if lo_idx == hi_idx or his_epochs[hi_idx] <= his_epochs[lo_idx]:
            alpha_t = 0.0
        else:
            alpha_t = float(np.clip((t_epoch - his_epochs[lo_idx]) / (his_epochs[hi_idx] - his_epochs[lo_idx]), 0.0, 1.0))

        slab_lo = _get_his_slab(lo_idx)
        slab_hi = _get_his_slab(hi_idx) if (hi_idx != lo_idx and alpha_t > 1e-6) else None
        if slab_hi is not None:
            slab_interp = {
                k: (1.0 - alpha_t) * slab_lo[k] + alpha_t * slab_hi[k]
                for k in ("zeta", "temp", "salt", "u_east", "v_north")
            }
        else:
            slab_interp = slab_lo

        for side, geom in side_geoms.items():
            mr = geom["m_r"] > 0.5
            mu = geom["m_u"] > 0.5
            mv = geom["m_v"] > 0.5

            zr_q = np.where(mr, horiz.interp(z_qck, geom["lat_r"], geom["lon_r"]), 0.0)
            zu_q = np.where(mu, horiz.interp(z_qck, geom["lat_u"], geom["lon_u"]), 0.0)
            zv_q = np.where(mv, horiz.interp(z_qck, geom["lat_v"], geom["lon_v"]), 0.0)

            ue_bar_u = horiz.interp(ue_bar_qck, geom["lat_u"], geom["lon_u"])
            vn_bar_u = horiz.interp(vn_bar_qck, geom["lat_u"], geom["lon_u"])
            ubar_q_rot = (ue_bar_u * np.cos(geom["ang_u"]) + vn_bar_u * np.sin(geom["ang_u"])) * mu

            ue_bar_v = horiz.interp(ue_bar_qck, geom["lat_v"], geom["lon_v"])
            vn_bar_v = horiz.interp(vn_bar_qck, geom["lat_v"], geom["lon_v"])
            vbar_q_rot = (-ue_bar_v * np.sin(geom["ang_v"]) + vn_bar_v * np.cos(geom["ang_v"])) * mv

            _, tr, sr, _, _ = _interp_his_to_points(slab_interp, geom["lat_r"], geom["lon_r"], geom["h_r"], geom["ang_r"])
            _, _, _, uu, _ = _interp_his_to_points(slab_interp, geom["lat_u"], geom["lon_u"], geom["h_u"], geom["ang_u"])
            _, _, _, _, vv = _interp_his_to_points(slab_interp, geom["lat_v"], geom["lon_v"], geom["h_v"], geom["ang_v"])

            uu_m = np.where(mu[None, :], uu, 0.0)
            vv_m = np.where(mv[None, :], vv, 0.0)
            ubar_his = _depth_avg_transport(
                uu_m, geom["h_u"], zu_q, vtransform=vtransform, hc=hc, s_rho=s_rho, s_w=s_w, cs_r=cs_r, cs_w=cs_w, mask_edge=geom["m_u"]
            )
            vbar_his = _depth_avg_transport(
                vv_m, geom["h_v"], zv_q, vtransform=vtransform, hc=hc, s_rho=s_rho, s_w=s_w, cs_r=cs_r, cs_w=cs_w, mask_edge=geom["m_v"]
            )

            # Barotropic/baroclinic transport match: 3D vertical integral == parent QCK barotropic transport
            u_bdy = np.where(mu[None, :], uu_m - ubar_his[None, :] + ubar_q_rot[None, :], 0.0)
            v_bdy = np.where(mv[None, :], vv_m - vbar_his[None, :] + vbar_q_rot[None, :], 0.0)

            buf = side_buffers[side]
            buf["zeta"][it_out] = zr_q
            buf["temp"][it_out] = np.where(mr[None, :], tr, 0.0)
            buf["salt"][it_out] = np.where(mr[None, :], sr, 0.0)
            buf["ubar"][it_out] = ubar_q_rot
            buf["vbar"][it_out] = vbar_q_rot
            buf["u"][it_out] = u_bdy
            buf["v"][it_out] = v_bdy

    bdy_fp = Path(out_bdy_nc)
    bdy_fp.parent.mkdir(parents=True, exist_ok=True)
    tmp_bdy = bdy_fp.with_suffix(f".nc.tmp.{os.getpid()}")
    try:
        with netCDF4.Dataset(tmp_bdy, "w", format="NETCDF4") as out_nc:
            out_nc.setncattr("type", "ROMS nested lateral boundary file (airblender.ocean.roms_nest)")
            n_eta, n_xi = lon_rho.shape
            out_nc.createDimension("xi_rho", n_xi)
            out_nc.createDimension("xi_u", n_xi - 1)
            out_nc.createDimension("xi_v", n_xi)
            out_nc.createDimension("eta_rho", n_eta)
            out_nc.createDimension("eta_u", n_eta)
            out_nc.createDimension("eta_v", n_eta - 1)
            out_nc.createDimension("s_rho", n_levels)
            out_nc.createDimension("s_w", n_levels + 1)
            out_nc.createDimension("bry_time", len(bry_days))

            for sname, dtype, sval in (
                ("spherical", "i4", 1),
                ("Vtransform", "i4", int(vtransform)),
                ("Vstretching", "i4", int(vstretching)),
                ("theta_s", "f8", float(theta_s)),
                ("theta_b", "f8", float(theta_b)),
                ("Tcline", "f8", float(tcline)),
                ("hc", "f8", float(hc)),
            ):
                out_nc.createVariable(sname, dtype, ())[...] = sval
            for cname, dim, vals in (
                ("s_rho", "s_rho", s_rho),
                ("s_w", "s_w", s_w),
                ("Cs_r", "s_rho", cs_r),
                ("Cs_w", "s_w", cs_w),
            ):
                out_nc.createVariable(cname, "f8", (dim,))[:] = vals

            vb = out_nc.createVariable("bry_time", "f8", ("bry_time",))
            vb.units = f"days since {time_ref.strftime('%Y-%m-%d %H:%M:%S')}"
            vb.calendar = "standard"
            vb[:] = bry_days

            for side, geom in side_geoms.items():
                axis = geom["axis"]
                dim_r = f"{axis}_rho"
                dim_u = f"{axis}_u"
                dim_v = f"{axis}_v"
                buf = side_buffers[side]
                for vname, dims, arr_key, units in (
                    (f"zeta_{side}", ("bry_time", dim_r), "zeta", "meter"),
                    (f"ubar_{side}", ("bry_time", dim_u), "ubar", "meter second-1"),
                    (f"vbar_{side}", ("bry_time", dim_v), "vbar", "meter second-1"),
                    (f"u_{side}", ("bry_time", "s_rho", dim_u), "u", "meter second-1"),
                    (f"v_{side}", ("bry_time", "s_rho", dim_v), "v", "meter second-1"),
                    (f"temp_{side}", ("bry_time", "s_rho", dim_r), "temp", "Celsius"),
                    (f"salt_{side}", ("bry_time", "s_rho", dim_r), "salt", "PSU"),
                ):
                    v = out_nc.createVariable(vname, "f4", dims, zlib=True, complevel=1)
                    v.units = units
                    v.time = "bry_time"
                    v[:] = np.nan_to_num(buf[arr_key], nan=0.0)
        os.replace(tmp_bdy, bdy_fp)
    finally:
        if tmp_bdy.exists():
            try:
                tmp_bdy.unlink()
            except OSError:
                pass

    print(
        f"[OceanNest] Wrote nested {ini_fp.name} & {bdy_fp.name} "
        f"({len(bry_days)} bdy steps from {'qck+his' if qck_records else 'his'}, warm_restart={used_warm})"
    )
    return ini_fp, bdy_fp, used_warm


def build_arg_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    if parser is None:
        parser = argparse.ArgumentParser(
            prog="airblender prep-roms-nest",
            description="Generate offline 1-way nested ROMS child ocean_ini.nc and ocean_bdy.nc from a parent ROMS run.",
        )
    parser.add_argument("--child-grid", required=True)
    parser.add_argument("--parent-run-dir", required=True)
    parser.add_argument("--out-ini", required=True)
    parser.add_argument("--out-bdy", required=True)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--n-levels", type=int, default=24)
    parser.add_argument("--vtransform", type=int, default=2)
    parser.add_argument("--vstretching", type=int, default=4)
    parser.add_argument("--theta-s", type=float, default=6.0)
    parser.add_argument("--theta-b", type=float, default=0.1)
    parser.add_argument("--tcline", type=float, default=15.0)
    parser.add_argument("--open-boundaries", nargs="+", default=["west", "south", "east", "north"])
    parser.add_argument("--bdy-interval-minutes", type=int, default=30)
    parser.add_argument("--warm-rst", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    build_roms_nested_icbc(
        args.child_grid,
        args.parent_run_dir,
        args.out_ini,
        args.out_bdy,
        cycle_dt=args.start_date,
        end_dt=args.end_date,
        vtransform=args.vtransform,
        vstretching=args.vstretching,
        theta_s=args.theta_s,
        theta_b=args.theta_b,
        tcline=args.tcline,
        n_levels=args.n_levels,
        open_boundaries=args.open_boundaries,
        bdy_interval_minutes=args.bdy_interval_minutes,
        warm_rst_path=args.warm_rst,
    )
