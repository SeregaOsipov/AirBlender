"""Atmospheric surface forcing (`ocean_frc.nc`) for ROMS BULK_FLUXES from ECMWF OpenData 0.1 deg."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from typing import Any, Sequence

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

from airblender.fetch import opendata

ROMS_TIME_REF = datetime(2000, 1, 1, tzinfo=timezone.utc)
OPENDATA_OCEAN_SFC_PARAMS = frozenset(
    {"10u", "10v", "msl", "sp", "2t", "2d", "ssr", "ssrd", "strd", "tp"}
)


_CF_TO_ECMWF = {
    "u10": "10u",
    "v10": "10v",
    "t2m": "2t",
    "d2m": "2d",
}


def _decode_0p1_ocean_step(grib_bytes: bytes, area: Sequence[float]) -> dict[str, xr.DataArray]:
    decoded = opendata._decode_0p1_step_grib(grib_bytes, area=area)
    out: dict[str, xr.DataArray] = {}
    for k, da in decoded.items():
        out[_CF_TO_ECMWF.get(k, k)] = da
    return out


def _fetch_0p1_ocean_raw_steps(
    cycle_dt: datetime,
    area: Sequence[float],
    steps: Sequence[int],
    cache_dir: Path,
    *,
    force: bool = False,
) -> Path:
    """Download/cache raw ECMWF OpenData 0.1 deg surface variables for ocean bulk fluxes."""
    import concurrent.futures

    clean_date = cycle_dt.strftime("%Y%m%d")
    hh = cycle_dt.strftime("%H")
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_nc = cache_dir / f"ECMWF-IFS-0p1_ocean_sfc_{clean_date}_{hh}Z.nc"

    if not force and out_nc.is_file() and out_nc.stat().st_size > 0:
        try:
            with netCDF4.Dataset(out_nc, "r") as ds:
                if "step_hours" in ds.variables and len(ds.variables["step_hours"][:]) >= len(steps):
                    have_all = all(k in ds.variables for k in ("10u", "10v", "msl", "2t", "2d", "ssr", "strd", "tp"))
                    if have_all:
                        print(f"[SKIPPED] Raw ocean forcing cache complete: {out_nc}")
                        return out_nc
        except Exception:
            pass

    def _get_step(step_h: int) -> tuple[int, dict[str, xr.DataArray]]:
        idx_rel, grib_rel = opendata._build_0p1_rel_paths(clean_date, hh, step_h, levtype_group="sfc")
        idx_raw = opendata._http_get_rel(idx_rel, timeout=20.0).decode("utf-8")
        records = [json.loads(line) for line in idx_raw.splitlines() if line.strip()]
        wanted = [r for r in records if r.get("param") in OPENDATA_OCEAN_SFC_PARAMS]
        ranges = opendata._coalesce_byte_ranges(wanted)
        if not ranges:
            raise RuntimeError(f"No OpenData ocean surface fields in {idx_rel}")
        chunks = [
            opendata._http_get_rel(grib_rel, byte_range=(s_b, e_b), timeout=30.0)
            for s_b, e_b in ranges
        ]
        return step_h, _decode_0p1_ocean_step(b"".join(chunks), area=area)

    print(
        f"[OceanForcing] Fetching ECMWF OpenData 0.1 deg ocean bulk fluxes "
        f"({clean_date} {hh}Z, {len(steps)} steps)..."
    )
    results: dict[int, dict[str, xr.DataArray]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, max(1, len(steps)))) as pool:
        futs = [pool.submit(_get_step, sh) for sh in steps]
        for fut in concurrent.futures.as_completed(futs):
            sh, decoded = fut.result()
            results[sh] = decoded

    ordered = [results[h] for h in steps]
    ref_da = next(iter(ordered[0].values()))
    lats = np.asarray(ref_da.coords["latitude"].values, dtype=np.float64)
    lons = np.asarray(ref_da.coords["longitude"].values, dtype=np.float64)

    # Ensure strictly ascending lat (S -> N) & lon (W -> E)
    lat_flip = len(lats) > 1 and lats[0] > lats[-1]
    if lat_flip:
        lats = lats[::-1]
    lon_flip = len(lons) > 1 and lons[0] > lons[-1]
    if lon_flip:
        lons = lons[::-1]

    tmp_fp = out_nc.with_suffix(f".nc.tmp.{os.getpid()}")
    try:
        with netCDF4.Dataset(tmp_fp, "w", format="NETCDF4") as nc:
            nc.setncattr("Conventions", "CF-1.8")
            nc.setncattr("cycle_utc", cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
            nc.createDimension("time", len(steps))
            nc.createDimension("latitude", len(lats))
            nc.createDimension("longitude", len(lons))

            vt = nc.createVariable("time", "f8", ("time",))
            vt.units = "seconds since 1970-01-01 00:00:00"
            epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
            vt[:] = np.array(
                [(cycle_dt + timedelta(hours=int(h)) - epoch).total_seconds() for h in steps],
                dtype=np.float64,
            )

            vs = nc.createVariable("step_hours", "i4", ("time",))
            vs[:] = np.asarray(steps, dtype=np.int32)

            vlat = nc.createVariable("latitude", "f8", ("latitude",))
            vlat.units = "degrees_north"
            vlat[:] = lats

            vlon = nc.createVariable("longitude", "f8", ("longitude",))
            vlon.units = "degrees_east"
            vlon[:] = lons

            vnames = sorted({k for sd in ordered for k in sd.keys()} & OPENDATA_OCEAN_SFC_PARAMS)
            for vn in vnames:
                var = nc.createVariable(vn, "f4", ("time", "latitude", "longitude"), zlib=True, complevel=1)
                for idx, sd in enumerate(ordered):
                    if vn in sd:
                        arr = np.asarray(sd[vn].values, dtype=np.float32)
                    else:
                        # Handle step-0 accumulated fluxes (`ssr`, `strd`, `tp` start at 0 at step=0)
                        arr = np.zeros((len(lats), len(lons)), dtype=np.float32)
                    if lat_flip:
                        arr = arr[::-1, :]
                    if lon_flip:
                        arr = arr[:, ::-1]
                    var[idx, :, :] = arr
        os.replace(tmp_fp, out_nc)
    finally:
        if tmp_fp.exists():
            try:
                tmp_fp.unlink()
            except OSError:
                pass
    return out_nc


def _deaccumulate_steps(accum: np.ndarray, step_hours: Sequence[float]) -> np.ndarray:
    """Convert step-0 accumulated ECMWF IFS values (`J m-2` or `m`) to instantaneous rates."""
    arr = np.asarray(accum, dtype=np.float64)
    out = np.zeros_like(arr)
    if arr.shape[0] <= 1:
        return out
    dt_sec = np.diff(np.asarray(step_hours, dtype=np.float64)) * 3600.0
    dt_sec = np.maximum(dt_sec, 1.0)
    rates = np.maximum(0.0, (arr[1:] - arr[:-1]) / dt_sec[:, None, None])
    out[1:] = rates
    out[0] = rates[0]
    return out


def compute_relative_humidity_pct(temp_c: np.ndarray, dewpoint_c: np.ndarray) -> np.ndarray:
    """Magnus-Tetens relative humidity [1..100 %] from T(C) and Td(C)."""
    es_t = np.exp((17.625 * temp_c) / (243.04 + temp_c))
    es_d = np.exp((17.625 * dewpoint_c) / (243.04 + dewpoint_c))
    return np.clip(100.0 * es_d / np.maximum(es_t, 1e-6), 1.0, 100.0)


def convert_raw_forcing_to_roms(
    raw_nc: str | Path,
    out_frc_nc: str | Path,
    *,
    time_ref: datetime = ROMS_TIME_REF,
    wrf_overlay_dir: str | Path | None = None,
) -> Path:
    """Convert raw ECMWF OpenData 0.1 deg cache into ROMS `ocean_frc.nc` (`regrid=T` ready)."""
    del wrf_overlay_dir  # Reserved for future WRF-Chem d01/d02 high-res surface overlay
    with xr.open_dataset(raw_nc, decode_times=False) as ds:
        lats = np.asarray(ds["latitude"].values, dtype=np.float64)
        lons = np.asarray(ds["longitude"].values, dtype=np.float64)
        t_sec = np.asarray(ds["time"].values, dtype=np.float64)
        steps = np.asarray(ds["step_hours"].values, dtype=np.float64)

        u10 = np.asarray(ds["10u"].values, dtype=np.float64)
        v10 = np.asarray(ds["10v"].values, dtype=np.float64)
        msl = np.asarray(ds["msl"].values if "msl" in ds else ds["sp"].values, dtype=np.float64)
        t2k = np.asarray(ds["2t"].values, dtype=np.float64)
        d2k = np.asarray(ds["2d"].values, dtype=np.float64)
        ssr = np.asarray(ds["ssr"].values if "ssr" in ds else ds["ssrd"].values * 0.94, dtype=np.float64)
        strd = np.asarray(ds["strd"].values, dtype=np.float64)
        tp = np.asarray(ds["tp"].values, dtype=np.float64)

    if len(lats) > 1 and lats[0] > lats[-1]:
        lats = lats[::-1]
        u10, v10, msl, t2k, d2k, ssr, strd, tp = [
            a[:, ::-1, :] for a in (u10, v10, msl, t2k, d2k, ssr, strd, tp)
        ]
    if len(lons) > 1 and lons[0] > lons[-1]:
        lons = lons[::-1]
        u10, v10, msl, t2k, d2k, ssr, strd, tp = [
            a[:, :, ::-1] for a in (u10, v10, msl, t2k, d2k, ssr, strd, tp)
        ]

    tair_c = t2k - 273.15
    td_c = d2k - 273.15
    qair_pct = compute_relative_humidity_pct(tair_c, td_c)
    pair_mb = np.clip(msl / 100.0, 850.0, 1080.0)
    swrad = np.clip(_deaccumulate_steps(ssr, steps), 0.0, 1300.0)
    lwrad_down = np.clip(_deaccumulate_steps(strd, steps), 80.0, 700.0)
    rain = np.clip(1000.0 * _deaccumulate_steps(tp, steps), 0.0, 0.05)

    # Convert unix epoch seconds to ROMS days since time_ref
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    offset_days = (epoch - time_ref).total_seconds() / 86400.0
    roms_days = t_sec / 86400.0 + offset_days
    time_units = f"days since {time_ref.strftime('%Y-%m-%d %H:%M:%S')}"

    lon2d, lat2d = np.meshgrid(lons, lats)
    out_fp = Path(out_frc_nc)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    tmp_fp = out_fp.with_suffix(f".nc.tmp.{os.getpid()}")

    try:
        with netCDF4.Dataset(tmp_fp, "w", format="NETCDF4") as nc:
            nc.setncattr("type", "ROMS surface forcing file (airblender.ocean.roms_frc)")
            nc.setncattr("Conventions", "CF-1.6")
            nc.createDimension("xr", len(lons))
            nc.createDimension("er", len(lats))

            time_names = ("wind_time", "pair_time", "tair_time", "qair_time", "rain_time", "srf_time", "lrf_time")
            for tname in time_names:
                nc.createDimension(tname, len(roms_days))
                tv = nc.createVariable(tname, "f8", (tname,))
                tv.units = time_units
                tv.calendar = "standard"
                tv[:] = roms_days

            vlon = nc.createVariable("lon", "f8", ("er", "xr"))
            vlon.units = "degrees_east"
            vlon[:] = lon2d

            vlat = nc.createVariable("lat", "f8", ("er", "xr"))
            vlat.units = "degrees_north"
            vlat[:] = lat2d

            fields = [
                ("Uwind", "wind_time", u10, "meter second-1", "surface u-wind component"),
                ("Vwind", "wind_time", v10, "meter second-1", "surface v-wind component"),
                ("Pair", "pair_time", pair_mb, "millibar", "surface air pressure"),
                ("Tair", "tair_time", tair_c, "Celsius", "surface air temperature"),
                ("Qair", "qair_time", qair_pct, "percentage", "surface air relative humidity"),
                ("rain", "rain_time", rain, "kilogram meter-2 second-1", "rain fall rate"),
                ("swrad", "srf_time", swrad, "Watts meter-2", "solar shortwave radiation flux"),
                ("lwrad_down", "lrf_time", lwrad_down, "Watts meter-2", "downward longwave radiation flux"),
            ]
            for vname, tdim, arr, units, lname in fields:
                var = nc.createVariable(vname, "f4", (tdim, "er", "xr"), zlib=True, complevel=1)
                var.units = units
                var.long_name = lname
                var.time = tdim
                var.coordinates = "lon lat"
                var[:] = np.asarray(np.nan_to_num(arr, nan=0.0), dtype=np.float32)
        os.replace(tmp_fp, out_fp)
    finally:
        if tmp_fp.exists():
            try:
                tmp_fp.unlink()
            except OSError:
                pass
    print(f"[OceanForcing] Wrote {out_fp} ({len(roms_days)} frames, swrad max={swrad.max():.1f} W/m2)")
    return out_fp


def build_roms_frc(
    cycle_dt: str | datetime,
    forecast_hours: int,
    bbox: Sequence[float],
    out_frc_nc: str | Path,
    *,
    cache_dir: str | Path | None = None,
    step_interval_h: int = 3,
    force: bool = False,
    time_ref: datetime = ROMS_TIME_REF,
    wrf_overlay_dir: str | Path | None = None,
) -> Path:
    """Download ECMWF OpenData 0.1 deg surface fluxes and write `ocean_frc.nc`."""
    c_dt = (
        cycle_dt.astimezone(timezone.utc)
        if isinstance(cycle_dt, datetime) and cycle_dt.tzinfo
        else (
            cycle_dt.replace(tzinfo=timezone.utc)
            if isinstance(cycle_dt, datetime)
            else datetime.strptime(str(cycle_dt)[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        )
    )
    lat_min, lat_max, lon_min, lon_max = [float(x) for x in bbox]
    area = [min(89.9, lat_max + 1.0), lon_min - 1.0, max(-89.9, lat_min - 1.0), lon_max + 1.0]

    steps: list[int] = []
    h = 0
    while h <= int(forecast_hours):
        if h <= 144 or h % 6 == 0:
            steps.append(h)
        h += max(1, int(step_interval_h))
    if steps[-1] != int(forecast_hours) and (int(forecast_hours) <= 144 or int(forecast_hours) % 6 == 0):
        steps.append(int(forecast_hours))

    if cache_dir is None:
        cache_dir = Path(os.environ.get("DATA_DIR", "/scratch/Data")) / "Ocean" / "forcing"
    raw_nc = _fetch_0p1_ocean_raw_steps(c_dt, area, steps, Path(cache_dir), force=force)
    return convert_raw_forcing_to_roms(raw_nc, out_frc_nc, time_ref=time_ref, wrf_overlay_dir=wrf_overlay_dir)


def build_arg_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    if parser is None:
        parser = argparse.ArgumentParser(
            prog="airblender prep-roms-frc",
            description="Fetch ECMWF OpenData 0.1 deg bulk fluxes and write ROMS ocean_frc.nc.",
        )
    parser.add_argument("--date", required=True, help="Cycle date YYYY-MM-DD")
    parser.add_argument("--hours", type=int, default=120)
    parser.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"))
    parser.add_argument("--out", required=True, help="Output ocean_frc.nc path")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    build_roms_frc(
        args.date,
        args.hours,
        args.bbox,
        args.out,
        cache_dir=args.cache_dir,
        force=args.force,
    )
