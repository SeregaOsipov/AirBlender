"""Keyless ECMWF OpenData `ifs/0p25/wave` S3 Byte-Range fetcher & Stokes drift builder."""
from __future__ import annotations

import concurrent.futures
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

import netCDF4
import numpy as np
import xarray as xr

from airblender.fetch.opendata import (
    OPENDATA_MIRROR_URLS,
    S3_OPENDATA_BASE_URL,
    _coalesce_byte_ranges,
    _http_get_rel,
    _normalize_date,
    _parse_hh,
)

OPENDATA_WAVE_PARAMS: tuple[str, ...] = ("swh", "mwp", "mp2", "pp1d", "mwd")
GRAVITY_M_S2 = 9.80665


def build_wave_rel_paths(clean_date: str, hh: str, step_h: int) -> tuple[str, str]:
    """Return relative `.index` and `.grib2` paths for ECMWF OpenData `ifs/0p25/wave`."""
    stem = f"{clean_date}/{hh}z/ifs/0p25/wave/{clean_date}{hh}0000-{int(step_h)}h-wave-fc"
    return f"{stem}.index", f"{stem}.grib2"


def compute_surface_stokes_drift(
    swh_m: np.ndarray,
    period_s: np.ndarray,
    mwd_deg_from: np.ndarray,
    *,
    max_speed_ms: float = 0.6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute surface Stokes drift components `(u_st, v_st)` [m/s] from spectral wave moments.

    Uses the deep/intermediate wave relationship:
        |u_st(0)| = (2 * pi^3 * H_s^2) / (g * max(T, 1.5)^3)
    oriented in the wave propagation *to* direction `theta_to = (mwd + 180) mod 360`.
    """
    hs = np.where(np.isfinite(swh_m), np.clip(np.asarray(swh_m, dtype=np.float64), 0.0, 25.0), np.nan)
    tm = np.where(np.isfinite(period_s), np.clip(np.asarray(period_s, dtype=np.float64), 1.5, 30.0), np.nan)
    mwd = np.asarray(mwd_deg_from, dtype=np.float64)

    theta_to_rad = np.deg2rad((mwd + 180.0) % 360.0)
    speed = (2.0 * (np.pi ** 3) * (hs ** 2)) / (GRAVITY_M_S2 * (tm ** 3))
    speed = np.clip(speed, 0.0, float(max_speed_ms))

    u_st = (speed * np.sin(theta_to_rad)).astype(np.float32)
    v_st = (speed * np.cos(theta_to_rad)).astype(np.float32)
    invalid = ~(np.isfinite(hs) & np.isfinite(tm) & np.isfinite(mwd))
    u_st = np.where(invalid, np.nan, u_st).astype(np.float32)
    v_st = np.where(invalid, np.nan, v_st).astype(np.float32)
    return u_st, v_st


def probe_opendata_wave(
    date_str: str,
    time_str: str = "00:00",
    max_step_h: int = 120,
    s3_base_url: str = S3_OPENDATA_BASE_URL,
    timeout: float = 10.0,
) -> tuple[bool, str]:
    """Check whether ECMWF OpenData `ifs/0p25/wave` GRIB2 `.index` sidecars exist."""
    _, clean_date = _normalize_date(date_str)
    hh = _parse_hh(time_str)
    steps = [0]
    probe_max = max(0, int(max_step_h))
    if probe_max > 0:
        steps.append((probe_max // 3) * 3)
    try:
        for step_h in steps:
            idx_rel, _ = build_wave_rel_paths(clean_date, hh, step_h)
            raw = _http_get_rel(idx_rel, s3_base_url=s3_base_url, timeout=timeout, retries=1).decode(
                "utf-8", errors="ignore"
            )
            lines = [ln for ln in raw.splitlines() if ln.strip()]
            if not lines:
                return False, f"Empty wave .index at {idx_rel}"
            json.loads(lines[0])
        return True, "ok"
    except Exception as exc:
        return False, str(exc)


def _wave_steps_for_horizon(forecast_hours: int, step_hours: int = 3) -> list[int]:
    """Return ECMWF OpenData 0p25 wave lead hours (`0..144` by `step_hours`, `6h` after `144`)."""
    horizon = max(0, int(forecast_hours))
    step = max(3, int(step_hours))
    steps = list(range(0, min(horizon, 144) + 1, step))
    if horizon > 144:
        steps.extend(range(150, horizon + 1, 6))
    return sorted(set(steps))


def _decode_wave_step_grib(
    grib_bytes: bytes,
    bbox: Sequence[float] | None,
) -> dict[str, xr.DataArray]:
    import cfgrib

    with tempfile.NamedTemporaryFile(prefix="ifswave_", suffix=".grib2", delete=False) as tf:
        tf.write(grib_bytes)
        tmp_path = tf.name
    idx_path = f"{tmp_path}.idx"
    out_vars: dict[str, xr.DataArray] = {}
    try:
        dsets = cfgrib.open_datasets(
            tmp_path,
            backend_kwargs={"indexpath": idx_path, "errors": "ignore"},
        )
        for ds in dsets:
            try:
                if "longitude" in ds.coords:
                    lon_vals = ((np.asarray(ds.longitude.values, dtype=np.float64) + 180.0) % 360.0) - 180.0
                    ds = ds.assign_coords(longitude=lon_vals).sortby("longitude")
                if "latitude" in ds.dims and len(ds.latitude) > 1:
                    if float(ds.latitude.values[0]) > float(ds.latitude.values[-1]):
                        ds = ds.sortby("latitude")
                if bbox is not None and len(bbox) == 4 and "latitude" in ds.coords and "longitude" in ds.coords:
                    lat_min, lat_max, lon_min, lon_max = [float(v) for v in bbox]
                    lats = np.asarray(ds.latitude.values, dtype=np.float64)
                    lons = np.asarray(ds.longitude.values, dtype=np.float64)
                    la_mask = (lats >= lat_min - 0.5) & (lats <= lat_max + 0.5)
                    lo_mask = (lons >= lon_min - 0.5) & (lons <= lon_max + 0.5)
                    if np.any(la_mask) and np.any(lo_mask):
                        ds = ds.isel(latitude=la_mask, longitude=lo_mask)

                for vname, da in ds.data_vars.items():
                    sub = da.squeeze(drop=True)
                    if sub.ndim != 2 or set(sub.dims) != {"latitude", "longitude"}:
                        continue
                    out_vars[str(vname)] = xr.DataArray(
                        np.asarray(sub.transpose("latitude", "longitude").values, dtype=np.float32),
                        dims=("latitude", "longitude"),
                        coords={
                            "latitude": np.asarray(ds.latitude.values, dtype=np.float64),
                            "longitude": np.asarray(ds.longitude.values, dtype=np.float64),
                        },
                    )
            finally:
                try:
                    ds.close()
                except Exception:
                    pass
    finally:
        for fp in (tmp_path, idx_path):
            if os.path.exists(fp):
                try:
                    os.remove(fp)
                except OSError:
                    pass
    return out_vars


def _fetch_single_wave_step(
    clean_date: str,
    hh: str,
    step_h: int,
    bbox: Sequence[float] | None,
    s3_base_url: str,
    timeout: float,
) -> tuple[int, dict[str, xr.DataArray]]:
    idx_rel, grib_rel = build_wave_rel_paths(clean_date, hh, step_h)
    idx_raw = _http_get_rel(idx_rel, s3_base_url=s3_base_url, timeout=timeout, retries=2).decode("utf-8")
    records = [json.loads(ln) for ln in idx_raw.splitlines() if ln.strip()]
    wanted = [r for r in records if r.get("param") in OPENDATA_WAVE_PARAMS]
    if not wanted:
        raise RuntimeError(f"No wave parameters {OPENDATA_WAVE_PARAMS} in {idx_rel}")
    chunks = [
        _http_get_rel(grib_rel, s3_base_url=s3_base_url, byte_range=(s_b, e_b), timeout=max(timeout, 30.0), retries=2)
        for s_b, e_b in _coalesce_byte_ranges(wanted)
    ]
    decoded = _decode_wave_step_grib(b"".join(chunks), bbox=bbox)
    return int(step_h), decoded


def _write_cf_wave_netcdf(
    out_path: Path,
    cycle_dt: datetime,
    step_map: dict[int, dict[str, xr.DataArray]],
) -> Path:
    steps = sorted(step_map.keys())
    if not steps:
        raise RuntimeError("No wave timesteps decoded to write NetCDF.")

    first_vars = step_map[steps[0]]
    ref_da = next(iter(first_vars.values()))
    lats = np.asarray(ref_da.coords["latitude"].values, dtype=np.float64)
    lons = np.asarray(ref_da.coords["longitude"].values, dtype=np.float64)
    nt, ny, nx = len(steps), len(lats), len(lons)

    def _stack(key: str, default_val: float = np.nan) -> np.ndarray:
        arr = np.full((nt, ny, nx), default_val, dtype=np.float32)
        for ti, sh in enumerate(steps):
            da = step_map[sh].get(key)
            if da is not None and da.shape == (ny, nx):
                arr[ti] = np.asarray(da.values, dtype=np.float32)
        return arr

    swh = _stack("swh")
    mp2 = _stack("mp2")
    mwp_raw = _stack("mwp")
    mwp = np.where(np.isfinite(mp2), mp2, mwp_raw).astype(np.float32)
    pp1d = _stack("pp1d")
    pp1d = np.where(np.isfinite(pp1d), pp1d, mwp).astype(np.float32)
    mwd = _stack("mwd")
    u_st, v_st = compute_surface_stokes_drift(swh, mwp, mwd)

    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    base_utc = cycle_dt.replace(tzinfo=timezone.utc) if cycle_dt.tzinfo is None else cycle_dt.astimezone(timezone.utc)
    times_sec = np.array([(base_utc + timedelta(hours=int(h)) - epoch).total_seconds() for h in steps], dtype=np.float64)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(f".nc.tmp.{os.getpid()}")
    if tmp_path.exists():
        tmp_path.unlink()

    specs: list[tuple[str, np.ndarray, str, str, str]] = [
        ("swh", swh, "sea_surface_wave_significant_height", "m", "Significant height of combined wind waves and swell"),
        (
            "mwp",
            mwp,
            "sea_surface_wave_mean_period_from_variance_spectral_density_second_frequency_moment",
            "s",
            "Mean zero-crossing wave period",
        ),
        (
            "pp1d",
            pp1d,
            "sea_surface_wave_period_at_variance_spectral_density_maximum",
            "s",
            "Peak wave period",
        ),
        ("mwd", mwd, "sea_surface_wave_from_direction", "degree", "Mean wave direction (from)"),
        ("ust", u_st, "sea_surface_wave_stokes_drift_x_velocity", "m s-1", "Surface Stokes drift eastward velocity"),
        ("vst", v_st, "sea_surface_wave_stokes_drift_y_velocity", "m s-1", "Surface Stokes drift northward velocity"),
    ]

    try:
        with netCDF4.Dataset(tmp_path, "w", format="NETCDF4") as nc:
            nc.Conventions = "CF-1.6"
            nc.title = "ECMWF OpenData IFS 0.25-deg Wave & Stokes Drift Forcing"
            nc.source = "ECMWF OpenData ifs/0p25/wave"
            nc.createDimension("time", nt)
            nc.createDimension("latitude", ny)
            nc.createDimension("longitude", nx)

            v_t = nc.createVariable("time", "f8", ("time",))
            v_t.standard_name = "time"
            v_t.units = "seconds since 1970-01-01 00:00:00"
            v_t.calendar = "proleptic_gregorian"
            v_t[:] = times_sec

            v_la = nc.createVariable("latitude", "f8", ("latitude",))
            v_la.standard_name = "latitude"
            v_la.units = "degrees_north"
            v_la[:] = lats

            v_lo = nc.createVariable("longitude", "f8", ("longitude",))
            v_lo.standard_name = "longitude"
            v_lo.units = "degrees_east"
            v_lo[:] = lons

            for vname, data, std_name, units, long_name in specs:
                v = nc.createVariable(
                    vname,
                    "f4",
                    ("time", "latitude", "longitude"),
                    fill_value=np.float32(np.nan),
                    zlib=True,
                    complevel=2,
                )
                v.standard_name = std_name
                v.units = units
                v.long_name = long_name
                v[:] = data
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return out_path


def fetch_opendata_wave(
    date_str: str,
    *,
    out_dir: str | Path,
    time_str: str = "00:00",
    forecast_hours: int = 120,
    step_hours: int = 3,
    bbox: Sequence[float] = (18.0, 32.0, 45.0, 62.0),
    s3_base_url: str = S3_OPENDATA_BASE_URL,
    max_workers: int = 4,
    timeout: float = 25.0,
    force: bool = False,
    allow_missing: bool = False,
) -> Path | None:
    """
    Download ECMWF OpenData `ifs/0p25/wave` surface fields (`swh, mwp, mp2, pp1d, mwd`)
    and write a CF-compliant NetCDF4 with derived `(ust, vst)` Stokes drift components.
    """
    _, clean_date = _normalize_date(date_str)
    hh = _parse_hh(time_str)
    cycle_dt = datetime.strptime(f"{clean_date}{hh}", "%Y%m%d%H").replace(tzinfo=timezone.utc)
    out_path = Path(out_dir) / f"ECMWF-IFS-0p25_wave_{clean_date}_{hh}Z.nc"
    steps = _wave_steps_for_horizon(forecast_hours, step_hours=step_hours)

    if not force and out_path.is_file() and out_path.stat().st_size > 0:
        try:
            with netCDF4.Dataset(out_path, "r") as ds:
                if "time" in ds.dimensions and len(ds.dimensions["time"]) >= len(steps) and "ust" in ds.variables:
                    print(f"[WaveFetch] Reusing cached wave forcing {out_path}")
                    return out_path
        except Exception:
            pass

    try:
        step_map: dict[int, dict[str, xr.DataArray]] = {}
        workers = max(1, min(int(max_workers), len(steps)))
        if workers == 1:
            for sh in steps:
                k, vals = _fetch_single_wave_step(clean_date, hh, sh, bbox, s3_base_url, timeout)
                step_map[k] = vals
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [
                    pool.submit(_fetch_single_wave_step, clean_date, hh, sh, bbox, s3_base_url, timeout)
                    for sh in steps
                ]
                for fut in concurrent.futures.as_completed(futs):
                    k, vals = fut.result()
                    step_map[k] = vals
        return _write_cf_wave_netcdf(out_path, cycle_dt, step_map)
    except Exception as exc:
        if allow_missing:
            print(f"[WaveFetch] Warning: wave download unavailable ({exc}); OpenOil will use wind-wave fallback.")
            return None
        raise


def build_arg_parser(parser: Any) -> Any:
    """Register CLI flags for `airblender fetch-wave`."""
    parser.add_argument("--date", required=True, help="Cycle date (YYYY-MM-DD)")
    parser.add_argument("--time", default="00:00", help="Cycle time UTC (default: 00:00)")
    parser.add_argument("--outdir", required=True, help="Output directory for ECMWF wave NetCDF")
    parser.add_argument("--hours", type=int, default=120, help="Forecast horizon hours (default: 120)")
    parser.add_argument("--step-hours", type=int, default=3, help="Lead step hours (default: 3)")
    parser.add_argument("--bbox", type=float, nargs=4, default=(18.0, 32.0, 45.0, 62.0), metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--allow-missing", action="store_true")
    return parser


__all__ = [
    "OPENDATA_MIRROR_URLS",
    "OPENDATA_WAVE_PARAMS",
    "build_arg_parser",
    "build_wave_rel_paths",
    "compute_surface_stokes_drift",
    "fetch_opendata_wave",
    "probe_opendata_wave",
]
