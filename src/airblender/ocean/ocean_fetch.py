"""Global ocean analysis/forecast downloader with CMEMS -> HYCOM ESPC-D-V02 -> NOAA RTOFS waterfall."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from typing import Sequence
import urllib.error
import urllib.request

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr


DEFAULT_CMEMS_DATASET_ID = "cmems_mod_glo_phy_anfc_0.083deg_PT6H-i"
HYCOM_FMRC_BASE = "https://tds.hycom.org/thredds/dodsC"
HYCOM_FMRC_VARS = {
    "temp": ("t3z", "water_temp"),
    "salt": ("s3z", "salinity"),
    "u": ("u3z", "water_u"),
    "v": ("v3z", "water_v"),
    "zeta": ("ssh", "surf_el"),
}


def has_cmems_credentials(creds_path: str | Path | None = None) -> bool:
    """Return True when Copernicus Marine credentials are configured locally or in env."""
    if os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME") and os.environ.get(
        "COPERNICUSMARINE_SERVICE_PASSWORD"
    ):
        return True
    if creds_path is not None:
        cand = Path(creds_path).expanduser()
        return cand.is_file() and cand.stat().st_size > 0
    for default_p in (
        Path("~/.copernicusmarine/.copernicusmarine-credentials").expanduser(),
        Path("~/.copernicusmarine/.copernicusmarine-credentials.json").expanduser(),
    ):
        if default_p.is_file() and default_p.stat().st_size > 0:
            return True
    return False


def _parse_utc_dt(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    s = str(value).strip().replace("_", " ").rstrip("Z")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d", "%Y%m%d%H", "%Y%m%d"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return pd.to_datetime(s, utc=True).to_pydatetime()


def _write_ocean_daily_nc(
    out_path: Path,
    *,
    times_utc: Sequence[datetime],
    depths: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    zeta: np.ndarray,
    temp: np.ndarray,
    salt: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    source_tag: str,
) -> Path:
    """Write standardized `(time, depth, lat, lon)` daily donor NetCDF."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(f".nc.tmp.{os.getpid()}")
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    t_sec = np.array([(dt - epoch).total_seconds() for dt in times_utc], dtype=np.float64)

    try:
        with netCDF4.Dataset(tmp_path, "w", format="NETCDF4") as nc:
            nc.setncattr("Conventions", "CF-1.8")
            nc.setncattr("source", source_tag)
            nc.createDimension("time", len(times_utc))
            nc.createDimension("depth", len(depths))
            nc.createDimension("lat", len(lats))
            nc.createDimension("lon", len(lons))

            vt = nc.createVariable("time", "f8", ("time",))
            vt.units = "seconds since 1970-01-01 00:00:00"
            vt.calendar = "standard"
            vt.standard_name = "time"
            vt[:] = t_sec

            vd = nc.createVariable("depth", "f8", ("depth",))
            vd.units = "m"
            vd.positive = "down"
            vd.standard_name = "depth"
            vd[:] = np.asarray(depths, dtype=np.float64)

            vlat = nc.createVariable("lat", "f8", ("lat",))
            vlat.units = "degrees_north"
            vlat.standard_name = "latitude"
            vlat[:] = np.asarray(lats, dtype=np.float64)

            vlon = nc.createVariable("lon", "f8", ("lon",))
            vlon.units = "degrees_east"
            vlon.standard_name = "longitude"
            vlon[:] = np.asarray(lons, dtype=np.float64)

            specs = [
                ("zeta", ("time", "lat", "lon"), zeta, "m", "sea_surface_height_above_geoid"),
                ("temp", ("time", "depth", "lat", "lon"), temp, "degC", "sea_water_potential_temperature"),
                ("salt", ("time", "depth", "lat", "lon"), salt, "PSU", "sea_water_practical_salinity"),
                ("u", ("time", "depth", "lat", "lon"), u, "m s-1", "eastward_sea_water_velocity"),
                ("v", ("time", "depth", "lat", "lon"), v, "m s-1", "northward_sea_water_velocity"),
            ]
            for name, dims, arr, units, std in specs:
                var = nc.createVariable(
                    name,
                    "f4",
                    dims,
                    fill_value=np.float32(np.nan),
                    zlib=True,
                    complevel=1,
                )
                var.units = units
                var.standard_name = std
                var[:] = np.asarray(arr, dtype=np.float32)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return out_path


def _is_valid_ocean_daily(path: Path, expected_steps: int) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with netCDF4.Dataset(path, "r") as nc:
            if "time" not in nc.dimensions or len(nc.dimensions["time"]) < max(1, expected_steps):
                return False
            for k in ("zeta", "temp", "salt", "u", "v"):
                if k not in nc.variables:
                    return False
                arr = np.ma.filled(nc.variables[k][0], np.nan)
                if not np.isfinite(arr).any():
                    return False
            return True
    except Exception:
        return False


def _slice_and_write_daily(
    ds: xr.Dataset,
    *,
    out_dir: Path,
    provider_tag: str,
    target_times: Sequence[datetime],
    source_label: str,
    force: bool = False,
) -> list[Path]:
    time_vals = pd.to_datetime(ds["time"].values, utc=True)
    day_map: dict[str, list[tuple[int, datetime]]] = {}
    for dt in target_times:
        diffs = np.abs((time_vals - pd.Timestamp(dt)).total_seconds())
        idx = int(np.argmin(diffs))
        if diffs[idx] > 10800.0:
            raise RuntimeError(
                f"{provider_tag} does not cover {dt.isoformat()} (closest {time_vals[idx].isoformat()})"
            )
        day_map.setdefault(dt.strftime("%Y%m%d"), []).append((idx, dt))

    lats = np.asarray(ds["lat"].values, dtype=np.float64)
    lons = np.asarray(ds["lon"].values, dtype=np.float64)
    depths = np.asarray(ds["depth"].values, dtype=np.float64)

    written: list[Path] = []
    for day_str, items in sorted(day_map.items()):
        out_fp = out_dir / f"OCEAN_{provider_tag}_{day_str}.nc"
        if not force and _is_valid_ocean_daily(out_fp, len(items)):
            print(f"[SKIPPED] {out_fp} already complete ({len(items)} steps).")
            written.append(out_fp)
            continue
        idxs = [it[0] for it in items]
        dts = [it[1] for it in items]
        sub = ds.isel(time=idxs)
        _write_ocean_daily_nc(
            out_fp,
            times_utc=dts,
            depths=depths,
            lats=lats,
            lons=lons,
            zeta=sub["zeta"].values,
            temp=sub["temp"].values,
            salt=sub["salt"].values,
            u=sub["u"].values,
            v=sub["v"].values,
            source_tag=source_label,
        )
        print(f"[SAVED] {out_fp} ({out_fp.stat().st_size / (1024 ** 2):.2f} MB)")
        written.append(out_fp)
    return written


def _fetch_cmems_glo12(
    start_dt: datetime,
    end_dt: datetime,
    bbox: Sequence[float],
    out_dir: Path,
    *,
    interval_hours: int = 6,
    force: bool = False,
) -> list[Path]:
    """Download `1/12 deg` Copernicus Marine GLO12v4 analysis/forecast via `copernicusmarine`."""
    import copernicusmarine

    lat_min, lat_max, lon_min, lon_max = [float(x) for x in bbox]
    pad = 0.5
    target_times = _build_target_times(start_dt, end_dt, interval_hours)

    day_counts: dict[str, int] = {}
    for dt in target_times:
        day_counts[dt.strftime("%Y%m%d")] = day_counts.get(dt.strftime("%Y%m%d"), 0) + 1
    existing = [out_dir / f"OCEAN_cmems_glo12_{d}.nc" for d in sorted(day_counts)]
    if not force and all(_is_valid_ocean_daily(out_dir / f"OCEAN_cmems_glo12_{d}.nc", n) for d, n in day_counts.items()):
        print(f"[SKIPPED] CMEMS GLO12v4 daily files already complete in {out_dir}")
        return existing

    var_datasets = {
        "zos": ("cmems_mod_glo_phy_anfc_0.083deg_PT1H-m", "zos"),
        "thetao": ("cmems_mod_glo_phy-thetao_anfc_0.083deg_PT6H-i", "thetao"),
        "so": ("cmems_mod_glo_phy-so_anfc_0.083deg_PT6H-i", "so"),
        "cur": ("cmems_mod_glo_phy-cur_anfc_0.083deg_PT6H-i", ["uo", "vo"]),
    }

    # Try hourly/6-hourly datasets; fallback to daily mean product if needed
    def _open_sub(ds_id: str, variables: list[str]) -> xr.Dataset:
        return copernicusmarine.open_dataset(
            dataset_id=ds_id,
            variables=variables,
            minimum_longitude=lon_min - pad,
            maximum_longitude=lon_max + pad,
            minimum_latitude=lat_min - pad,
            maximum_latitude=lat_max + pad,
            start_datetime=(start_dt - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%S"),
            end_datetime=(end_dt + timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%S"),
        )

    print(f"[OceanFetch] Opening CMEMS GLO12v4 subset [{lat_min-pad:.2f}..{lat_max+pad:.2f}, {lon_min-pad:.2f}..{lon_max+pad:.2f}]...")
    try:
        ds_th = _open_sub(var_datasets["thetao"][0], ["thetao"])
        ds_so = _open_sub(var_datasets["so"][0], ["so"])
        ds_cur = _open_sub(var_datasets["cur"][0], ["uo", "vo"])
        ds_ssh = _open_sub(var_datasets["zos"][0], ["zos"])
    except Exception:
        ds_all = _open_sub("cmems_mod_glo_phy_anfc_0.083deg_P1D-m", ["zos", "thetao", "so", "uo", "vo"])
        ds_th = ds_all[["thetao"]]
        ds_so = ds_all[["so"]]
        ds_cur = ds_all[["uo", "vo"]]
        ds_ssh = ds_all[["zos"]]

    try:
        ds_th = ds_th.rename({"latitude": "lat", "longitude": "lon"}).load()
        ds_so = ds_so.rename({"latitude": "lat", "longitude": "lon"}).load()
        ds_cur = ds_cur.rename({"latitude": "lat", "longitude": "lon"}).load()
        ds_ssh = ds_ssh.rename({"latitude": "lat", "longitude": "lon"}).load()
    finally:
        for d in (ds_th, ds_so, ds_cur, ds_ssh):
            try:
                d.close()
            except Exception:
                pass

    ssh_interp = ds_ssh["zos"].interp(time=ds_th["time"], method="nearest")
    merged = xr.Dataset(
        {
            "zeta": (("time", "lat", "lon"), np.asarray(ssh_interp.values, dtype=np.float32)),
            "temp": (("time", "depth", "lat", "lon"), np.asarray(ds_th["thetao"].values, dtype=np.float32)),
            "salt": (("time", "depth", "lat", "lon"), np.asarray(ds_so["so"].values, dtype=np.float32)),
            "u": (("time", "depth", "lat", "lon"), np.asarray(ds_cur["uo"].values, dtype=np.float32)),
            "v": (("time", "depth", "lat", "lon"), np.asarray(ds_cur["vo"].values, dtype=np.float32)),
        },
        coords={
            "time": ds_th["time"].values,
            "depth": ds_th["depth"].values,
            "lat": ds_th["lat"].values,
            "lon": ds_th["lon"].values,
        },
    )
    return _slice_and_write_daily(
        merged,
        out_dir=out_dir,
        provider_tag="cmems_glo12",
        target_times=target_times,
        source_label="Copernicus Marine GLO12v4 (0.083 deg)",
        force=force,
    )


def _fetch_hycom_espcd(
    start_dt: datetime,
    end_dt: datetime,
    bbox: Sequence[float],
    out_dir: Path,
    *,
    interval_hours: int = 6,
    force: bool = False,
) -> list[Path]:
    """Download keyless `0.08 deg` HYCOM ESPC-D-V02 FMRC subset over THREDDS OPeNDAP."""
    lat_min, lat_max, lon_min, lon_max = [float(x) for x in bbox]
    pad = 0.5
    target_times = _build_target_times(start_dt, end_dt, interval_hours)

    day_counts: dict[str, int] = {}
    for dt in target_times:
        day_counts[dt.strftime("%Y%m%d")] = day_counts.get(dt.strftime("%Y%m%d"), 0) + 1
    existing = [out_dir / f"OCEAN_hycom_espcd_{d}.nc" for d in sorted(day_counts)]
    if not force and all(_is_valid_ocean_daily(out_dir / f"OCEAN_hycom_espcd_{d}.nc", n) for d, n in day_counts.items()):
        print(f"[SKIPPED] HYCOM ESPC-D-V02 daily files already complete in {out_dir}")
        return existing

    def _url(stream: str) -> str:
        return f"{HYCOM_FMRC_BASE}/FMRC_ESPC-D-V02_{stream}/FMRC_ESPC-D-V02_{stream}_best.ncd"

    print(f"[OceanFetch] Opening HYCOM ESPC-D-V02 THREDDS OPeNDAP [{lat_min-pad:.2f}..{lat_max+pad:.2f}, {lon_min-pad:.2f}..{lon_max+pad:.2f}]...")
    ds_t = xr.open_dataset(_url("t3z"), drop_variables=["tau"])
    ds_s = xr.open_dataset(_url("s3z"), drop_variables=["tau"])
    ds_u = xr.open_dataset(_url("u3z"), drop_variables=["tau"])
    ds_v = xr.open_dataset(_url("v3z"), drop_variables=["tau"])
    ds_h = xr.open_dataset(_url("ssh"), drop_variables=["tau"])

    try:
        lon_arr = np.asarray(ds_t["lon"].values, dtype=np.float64)
        lat_arr = np.asarray(ds_t["lat"].values, dtype=np.float64)
        # HYCOM longitudes span [0..359.92]
        lon_w = (lon_min - pad) % 360.0
        lon_e = (lon_max + pad) % 360.0
        if lon_w <= lon_e:
            lon_idx = np.where((lon_arr >= lon_w) & (lon_arr <= lon_e))[0]
        else:
            lon_idx = np.concatenate([
                np.where(lon_arr >= lon_w)[0],
                np.where(lon_arr <= lon_e)[0],
            ])
        lat_idx = np.where((lat_arr >= lat_min - pad) & (lat_arr <= lat_max + pad))[0]
        if lon_idx.size == 0 or lat_idx.size == 0:
            raise RuntimeError(f"HYCOM domain subset empty for bbox={bbox}")

        t3_vals = pd.to_datetime(ds_t["time"].values, utc=True)
        t3_indices: list[int] = []
        used_dts: list[datetime] = []
        for dt in target_times:
            diffs = np.abs((t3_vals - pd.Timestamp(dt)).total_seconds())
            best = int(np.argmin(diffs))
            if diffs[best] > 10800.0:
                raise RuntimeError(
                    f"HYCOM ESPC-D-V02 time axis ({t3_vals[0]} .. {t3_vals[-1]}) does not cover {dt.isoformat()}"
                )
            t3_indices.append(best)
            used_dts.append(dt)

        th_vals = pd.to_datetime(ds_h["time"].values, utc=True)
        th_indices = [int(np.argmin(np.abs((th_vals - pd.Timestamp(dt)).total_seconds()))) for dt in used_dts]

        t3_u = sorted(set(t3_indices))
        th_u = sorted(set(th_indices))
        t3_map = {orig: i for i, orig in enumerate(t3_u)}
        th_map = {orig: i for i, orig in enumerate(th_u)}

        sub_lons = lon_arr[lon_idx]
        if lon_min < 0.0 and np.any(sub_lons > 180.0):
            sub_lons = ((sub_lons + 180.0) % 360.0) - 180.0
        sub_lats = lat_arr[lat_idx]
        depths = np.asarray(ds_t["depth"].values, dtype=np.float64)

        print(f"[OceanFetch] Fetching {len(t3_u)} HYCOM 3D steps ({len(depths)} levels x {len(sub_lats)}x{len(sub_lons)})...")
        temp_u = np.asarray(ds_t["water_temp"].isel(time=t3_u, lat=lat_idx, lon=lon_idx).values, dtype=np.float32)
        salt_u = np.asarray(ds_s["salinity"].isel(time=t3_u, lat=lat_idx, lon=lon_idx).values, dtype=np.float32)
        u_u = np.asarray(ds_u["water_u"].isel(time=t3_u, lat=lat_idx, lon=lon_idx).values, dtype=np.float32)
        v_u = np.asarray(ds_v["water_v"].isel(time=t3_u, lat=lat_idx, lon=lon_idx).values, dtype=np.float32)
        ssh_u = np.asarray(ds_h["surf_el"].isel(time=th_u, lat=lat_idx, lon=lon_idx).values, dtype=np.float32)

        temp_all = temp_u[[t3_map[k] for k in t3_indices]]
        salt_all = salt_u[[t3_map[k] for k in t3_indices]]
        u_all = u_u[[t3_map[k] for k in t3_indices]]
        v_all = v_u[[t3_map[k] for k in t3_indices]]
        zeta_all = ssh_u[[th_map[k] for k in th_indices]]

        ds_norm = xr.Dataset(
            {
                "zeta": (("time", "lat", "lon"), zeta_all),
                "temp": (("time", "depth", "lat", "lon"), temp_all),
                "salt": (("time", "depth", "lat", "lon"), salt_all),
                "u": (("time", "depth", "lat", "lon"), u_all),
                "v": (("time", "depth", "lat", "lon"), v_all),
            },
            coords={
                "time": pd.to_datetime(used_dts, utc=True),
                "depth": depths,
                "lat": sub_lats,
                "lon": sub_lons,
            },
        )
    finally:
        for d in (ds_t, ds_s, ds_u, ds_v, ds_h):
            try:
                d.close()
            except Exception:
                pass

    return _slice_and_write_daily(
        ds_norm,
        out_dir=out_dir,
        provider_tag="hycom_espcd",
        target_times=used_dts,
        source_label="HYCOM ESPC-D-V02 (GLBy0.08 FMRC)",
        force=force,
    )


def _fetch_noaa_rtofs_s3(
    start_dt: datetime,
    end_dt: datetime,
    bbox: Sequence[float],
    out_dir: Path,
    *,
    interval_hours: int = 6,
    force: bool = False,
) -> list[Path]:
    """Tier-3 keyless NOAA RTOFS S3 availability check and subset fallback."""
    cycle_str = start_dt.strftime("%Y%m%d")
    url = f"https://noaa-nws-rtofs-pds.s3.amazonaws.com/rtofs.{cycle_str}/rtofs_glo_3dz_f000_6hrly_hvr_US_east.nc"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=8) as r:
            status = r.status
    except Exception as exc:
        raise RuntimeError(f"NOAA RTOFS S3 unreachable for {cycle_str}: {exc}") from exc
    raise RuntimeError(
        f"NOAA RTOFS S3 HTTP {status} detected for {cycle_str}; NetCDF4-HTTP subsetting requires local caching."
    )


def _build_target_times(start_dt: datetime, end_dt: datetime, interval_hours: int) -> list[datetime]:
    step = timedelta(hours=max(1, int(interval_hours)))
    times: list[datetime] = []
    cur = start_dt
    while cur <= end_dt + timedelta(seconds=1):
        times.append(cur)
        cur += step
    if not times:
        times.append(start_dt)
    return times


def fetch_global_ocean(
    start_dt: str | datetime,
    end_dt: str | datetime,
    bbox: Sequence[float],
    out_dir: str | Path,
    *,
    provider: str = "auto",
    interval_hours: int = 6,
    force: bool = False,
) -> tuple[str, list[Path]]:
    """
    Fetch global `1/12 deg` ocean analysis/forecast fields into daily NetCDF files.

    `bbox` order is `(lat_min, lat_max, lon_min, lon_max)`.
    Returns `(selected_provider, sorted_daily_paths)`.
    """
    s_dt = _parse_utc_dt(start_dt)
    e_dt = _parse_utc_dt(end_dt)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    prov = str(provider).strip().lower()

    errors: list[str] = []
    if prov in ("auto", "cmems_glo12", "cmems"):
        if has_cmems_credentials():
            try:
                files = _fetch_cmems_glo12(s_dt, e_dt, bbox, out_path, interval_hours=interval_hours, force=force)
                return "cmems_glo12", files
            except Exception as exc:
                errors.append(f"cmems_glo12: {exc}")
                print(f"[OceanFetch] Warning: cmems_glo12 failed ({exc}); falling back...")
                if prov != "auto":
                    raise
        else:
            msg = "no local ~/.copernicusmarine credentials found"
            errors.append(f"cmems_glo12: {msg}")
            print(f"[OceanFetch] Info: {msg}; promoting keyless hycom_espcd Tier 2.")
            if prov in ("cmems_glo12", "cmems"):
                raise RuntimeError(f"CMEMS requested explicitly but {msg}")

    if prov in ("auto", "hycom_espcd", "hycom"):
        try:
            files = _fetch_hycom_espcd(s_dt, e_dt, bbox, out_path, interval_hours=interval_hours, force=force)
            return "hycom_espcd", files
        except Exception as exc:
            errors.append(f"hycom_espcd: {exc}")
            print(f"[OceanFetch] Warning: hycom_espcd failed ({exc}); falling back...")
            if prov != "auto":
                raise

    if prov in ("auto", "noaa_rtofs_s3", "rtofs"):
        files = _fetch_noaa_rtofs_s3(s_dt, e_dt, bbox, out_path, interval_hours=interval_hours, force=force)
        return "noaa_rtofs_s3", files

    raise RuntimeError("All ocean providers failed: " + " | ".join(errors))


def build_arg_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    if parser is None:
        parser = argparse.ArgumentParser(
            prog="airblender fetch-ocean",
            description="Download daily global 1/12 deg ocean analysis/forecast NetCDFs (CMEMS -> HYCOM).",
        )
    parser.add_argument("--start_date", required=True, help="Start UTC datetime")
    parser.add_argument("--end_date", required=True, help="End UTC datetime")
    parser.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"))
    parser.add_argument("--outdir", required=True, help="Output directory for daily OCEAN_*.nc files")
    parser.add_argument("--provider", default="auto", choices=["auto", "cmems_glo12", "hycom_espcd", "noaa_rtofs_s3"])
    parser.add_argument("--interval_hours", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    prov, files = fetch_global_ocean(
        args.start_date,
        args.end_date,
        args.bbox,
        args.outdir,
        provider=args.provider,
        interval_hours=args.interval_hours,
        force=args.force,
    )
    print(f"[OceanFetch] Done ({prov}): {[str(f) for f in files]}")
