"""3D OpenOil / OpenDrift trajectory & NOAA ADIOS weathering coupler for AirBlender."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import netCDF4
import numpy as np
from opendrift.models.openoil import OpenOil
from opendrift.readers import reader_ROMS_native, reader_netCDF_CF_generic
from scipy.spatial import cKDTree

_ROMS_TIME_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


@dataclass
class SpillReleaseSpec:
    """Release & simulation configuration for an OpenOil spill forecast or SAR backtrack."""

    scenario_id: str
    name: str
    lon: float
    lat: float
    radius_m: float = 150.0
    z: float = 0.0
    volume_m3: float = 500.0
    duration_hours: float = 6.0
    oil_type: str = "QATAR MARINE"
    num_elements: int = 5000
    backtrack: bool = False
    geojson_polygon: str | Path | Mapping[str, Any] | None = None


def _to_naive_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt
    return dt.astimezone(timezone.utc).replace(tzinfo=None)


def _decode_roms_time_to_unix_sec(var: Any) -> np.ndarray:
    units = str(getattr(var, "units", "seconds since 2000-01-01 00:00:00"))
    vals = np.asarray(var[:], dtype=np.float64)
    m = re.search(r"(seconds|days)\s+since\s+(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2}:\d{2}))?", units, re.I)
    if m:
        unit_kind = m.group(1).lower()
        date_part = m.group(2)
        time_part = m.group(3) or "00:00:00"
        ref = datetime.strptime(f"{date_part} {time_part}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    else:
        unit_kind = "days" if "day" in units.lower() else "seconds"
        ref = _ROMS_TIME_EPOCH
    scale = 86400.0 if unit_kind.startswith("day") else 1.0
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    return vals * scale + (ref - epoch).total_seconds()


def _parse_wrf_times(ds: netCDF4.Dataset) -> np.ndarray:
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    raw = ds.variables["Times"][:]
    out: list[float] = []
    for row in raw:
        s = b"".join(bytes(c) for c in row).decode("ascii", errors="ignore").strip()
        dt = datetime.strptime(s[:19], "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc)
        out.append((dt - epoch).total_seconds())
    return np.asarray(out, dtype=np.float64)


def _regrid_curvilinear_to_regular(
    lat2d: np.ndarray,
    lon2d: np.ndarray,
    u3d: np.ndarray,
    v3d: np.ndarray,
    dlon_deg: float = 0.02,
    dlat_deg: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lat_min = float(np.nanmin(lat2d))
    lat_max = float(np.nanmax(lat2d))
    lon_min = float(np.nanmin(lon2d))
    lon_max = float(np.nanmax(lon2d))

    n_lat = max(2, min(800, int(round((lat_max - lat_min) / dlat_deg)) + 1))
    n_lon = max(2, min(800, int(round((lon_max - lon_min) / dlon_deg)) + 1))
    lats_1d = np.linspace(lat_min, lat_max, n_lat, dtype=np.float64)
    lons_1d = np.linspace(lon_min, lon_max, n_lon, dtype=np.float64)
    lon_g, lat_g = np.meshgrid(lons_1d, lats_1d)

    tree = cKDTree(np.column_stack([lat2d.ravel(), lon2d.ravel()]))
    _, idx = tree.query(np.column_stack([lat_g.ravel(), lon_g.ravel()]), k=1)
    idx_2d = idx.reshape(n_lat, n_lon)
    nt = u3d.shape[0]
    u_reg = u3d.reshape(nt, -1)[:, idx_2d].astype(np.float32)
    v_reg = v3d.reshape(nt, -1)[:, idx_2d].astype(np.float32)
    return lats_1d, lons_1d, u_reg, v_reg


def build_wind_adapter_nc(
    out_path: str | Path,
    *,
    wrf_dir: str | Path | None = None,
    roms_frc_path: str | Path | None = None,
) -> Path | None:
    """
    Create a lightweight CF-1.6 surface wind NetCDF (`x_wind`, `y_wind`) for OpenDrift.

    Priority:
      1. `wrfout_d02_*` (high-resolution 2 km sea-breeze winds), then `wrfout_d01_*`.
      2. `ocean_frc.nc` (`Uwind`, `Vwind`) from active ROMS workspace.
    """
    out_fp = Path(out_path)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    source_label = ""
    times_sec: np.ndarray | None = None
    lats_1d: np.ndarray | None = None
    lons_1d: np.ndarray | None = None
    u_out: np.ndarray | None = None
    v_out: np.ndarray | None = None

    if wrf_dir is not None and Path(wrf_dir).is_dir():
        wd = Path(wrf_dir)
        for prefix in ("wrfout_d02_", "wrfout_d01_"):
            wrf_files = sorted(f for f in wd.glob(f"{prefix}*") if f.is_file() or f.is_symlink())
            if not wrf_files:
                continue
            t_chunks: list[np.ndarray] = []
            u_chunks: list[np.ndarray] = []
            v_chunks: list[np.ndarray] = []
            lat2d: np.ndarray | None = None
            lon2d: np.ndarray | None = None
            for wf in wrf_files:
                try:
                    with netCDF4.Dataset(wf, "r") as ds:
                        if "U10" not in ds.variables or "V10" not in ds.variables or "Times" not in ds.variables:
                            continue
                        if lat2d is None:
                            lat2d = np.asarray(ds.variables["XLAT"][0], dtype=np.float64)
                            lon2d = np.asarray(ds.variables["XLONG"][0], dtype=np.float64)
                        u10 = np.asarray(ds.variables["U10"][:], dtype=np.float64)
                        v10 = np.asarray(ds.variables["V10"][:], dtype=np.float64)
                        if "COSALPHA" in ds.variables and "SINALPHA" in ds.variables:
                            ca = np.asarray(ds.variables["COSALPHA"][0], dtype=np.float64)[None, :, :]
                            sa = np.asarray(ds.variables["SINALPHA"][0], dtype=np.float64)[None, :, :]
                            u_e = u10 * ca - v10 * sa
                            v_e = v10 * ca + u10 * sa
                        else:
                            u_e, v_e = u10, v10
                        t_chunks.append(_parse_wrf_times(ds))
                        u_chunks.append(u_e)
                        v_chunks.append(v_e)
                except Exception:
                    continue
            if t_chunks and lat2d is not None and lon2d is not None:
                all_t = np.concatenate(t_chunks)
                _, uniq_idx = np.unique(all_t, return_index=True)
                uniq_idx.sort()
                times_sec = all_t[uniq_idx]
                u_all = np.concatenate(u_chunks, axis=0)[uniq_idx]
                v_all = np.concatenate(v_chunks, axis=0)[uniq_idx]
                lats_1d, lons_1d, u_out, v_out = _regrid_curvilinear_to_regular(
                    lat2d, lon2d, u_all, v_all, dlon_deg=0.02 if prefix == "wrfout_d02_" else 0.08,
                    dlat_deg=0.02 if prefix == "wrfout_d02_" else 0.08,
                )
                source_label = f"WRF-Chem ({prefix.rstrip('_')})"
                break

    if u_out is None and roms_frc_path is not None and Path(roms_frc_path).is_file():
        with netCDF4.Dataset(roms_frc_path, "r") as ds:
            if "Uwind" in ds.variables and "Vwind" in ds.variables and "wind_time" in ds.variables:
                times_sec = _decode_roms_time_to_unix_sec(ds.variables["wind_time"])
                lat_raw = np.asarray(ds.variables["lat"][:], dtype=np.float64)
                lon_raw = np.asarray(ds.variables["lon"][:], dtype=np.float64)
                u_raw = np.asarray(ds.variables["Uwind"][:], dtype=np.float32)
                v_raw = np.asarray(ds.variables["Vwind"][:], dtype=np.float32)
                if lat_raw.ndim == 2 and np.allclose(lat_raw, lat_raw[:, [0]]) and np.allclose(lon_raw, lon_raw[[0], :]):
                    lats_1d = lat_raw[:, 0]
                    lons_1d = lon_raw[0, :]
                    if len(lats_1d) > 1 and lats_1d[0] > lats_1d[-1]:
                        lats_1d = lats_1d[::-1]
                        u_raw = u_raw[:, ::-1, :]
                        v_raw = v_raw[:, ::-1, :]
                    if len(lons_1d) > 1 and lons_1d[0] > lons_1d[-1]:
                        lons_1d = lons_1d[::-1]
                        u_raw = u_raw[:, :, ::-1]
                        v_raw = v_raw[:, :, ::-1]
                    u_out = u_raw
                    v_out = v_raw
                elif lat_raw.ndim == 1 and lon_raw.ndim == 1:
                    lats_1d = lat_raw
                    lons_1d = lon_raw
                    u_out = u_raw
                    v_out = v_raw
                else:
                    lats_1d, lons_1d, u_out, v_out = _regrid_curvilinear_to_regular(lat_raw, lon_raw, u_raw, v_raw)
                source_label = f"ROMS ocean_frc ({Path(roms_frc_path).name})"

    if u_out is None or v_out is None or times_sec is None or lats_1d is None or lons_1d is None:
        return None

    tmp_fp = out_fp.with_suffix(f".nc.tmp.{os.getpid()}")
    if tmp_fp.exists():
        tmp_fp.unlink()
    try:
        with netCDF4.Dataset(tmp_fp, "w", format="NETCDF4") as nc:
            nc.Conventions = "CF-1.6"
            nc.source = source_label
            nc.createDimension("time", len(times_sec))
            nc.createDimension("latitude", len(lats_1d))
            nc.createDimension("longitude", len(lons_1d))

            vt = nc.createVariable("time", "f8", ("time",))
            vt.standard_name = "time"
            vt.units = "seconds since 1970-01-01 00:00:00"
            vt.calendar = "proleptic_gregorian"
            vt[:] = times_sec

            vla = nc.createVariable("latitude", "f8", ("latitude",))
            vla.standard_name = "latitude"
            vla.units = "degrees_north"
            vla[:] = lats_1d

            vlo = nc.createVariable("longitude", "f8", ("longitude",))
            vlo.standard_name = "longitude"
            vlo.units = "degrees_east"
            vlo[:] = lons_1d

            vu = nc.createVariable("x_wind", "f4", ("time", "latitude", "longitude"), fill_value=np.float32(np.nan))
            vu.standard_name = "x_wind"
            vu.units = "m s-1"
            vu[:] = u_out

            vv = nc.createVariable("y_wind", "f4", ("time", "latitude", "longitude"), fill_value=np.float32(np.nan))
            vv.standard_name = "y_wind"
            vv.units = "m s-1"
            vv[:] = v_out
        tmp_fp.replace(out_fp)
    finally:
        if tmp_fp.exists():
            tmp_fp.unlink(missing_ok=True)
    return out_fp


def build_openoil_readers(
    *,
    roms_run_dirs: Sequence[str | Path],
    roms_cf_files: Sequence[str | Path] = (),
    wrf_dir: str | Path | None = None,
    wave_file: str | Path | None = None,
    adapter_dir: str | Path | None = None,
) -> tuple[list[Any], Path | None]:
    """
    Construct prioritized OpenDrift reader list:
      1. Native ROMS 3D readers (`qatar_250m` -> `arabian_gulf_1km` -> `arabian_gulf_2km`).
      2. CF surface wind reader (`WRF-Chem d02/d01` -> ROMS `ocean_frc.nc`).
      3. CF wave & Stokes drift reader (`ECMWF-IFS-0p25_wave_*.nc`), if present.
    """
    readers: list[Any] = []
    frc_fallback: Path | None = None

    for rdir_raw in roms_run_dirs:
        rdir = Path(rdir_raw)
        if not rdir.is_dir():
            continue
        his_files = sorted(str(f) for f in rdir.glob("ocean_his_*.nc") if f.is_file() or f.is_symlink())
        if not his_files:
            continue
        grd_file = rdir / "ocean_grd.nc"
        has_embedded_coords = False
        try:
            with netCDF4.Dataset(his_files[0], "r") as ds0:
                has_embedded_coords = "lon_rho" in ds0.variables and "lat_rho" in ds0.variables
        except Exception:
            has_embedded_coords = False

        if has_embedded_coords or not grd_file.exists():
            rdr = reader_ROMS_native.Reader(his_files if len(his_files) > 1 else his_files[0])
        else:
            rdr = reader_ROMS_native.Reader(
                his_files if len(his_files) > 1 else his_files[0],
                gridfile=str(grd_file),
            )
        readers.append(rdr)
        frc_cand = rdir / "ocean_frc.nc"
        if frc_cand.exists():
            frc_fallback = frc_cand

    if not readers and roms_cf_files:
        cf_paths = [str(Path(f)) for f in roms_cf_files if Path(f).exists()]
        if cf_paths:
            readers.append(reader_netCDF_CF_generic.Reader(cf_paths if len(cf_paths) > 1 else cf_paths[0]))

    if not readers:
        raise FileNotFoundError(
            f"No valid ROMS ocean_his_*.nc or CF datasets found in roms_run_dirs={list(roms_run_dirs)}"
        )

    wind_adapter_dir = Path(adapter_dir) if adapter_dir is not None else Path(roms_run_dirs[0])
    wind_nc = build_wind_adapter_nc(
        wind_adapter_dir / "openoil_wind_cf.nc",
        wrf_dir=wrf_dir,
        roms_frc_path=frc_fallback,
    )
    if wind_nc is not None and wind_nc.exists():
        readers.append(reader_netCDF_CF_generic.Reader(str(wind_nc)))

    if wave_file is not None and Path(wave_file).is_file():
        readers.append(reader_netCDF_CF_generic.Reader(str(wave_file)))

    return readers, wind_nc


def _resolve_oil_type(requested_name: str, available: Sequence[str]) -> str:
    if requested_name in available:
        return requested_name
    req_low = requested_name.strip().lower()
    for cand in available:
        if cand.strip().lower() == req_low:
            return cand
    for cand in available:
        if req_low in cand.lower():
            return cand
    raise ValueError(
        f"Requested oil_type {requested_name!r} not found in ADIOS OpenOil library ({len(available)} oils)."
    )


def _seed_spec(
    model: OpenOil,
    spec: SpillReleaseSpec,
    *,
    seed_start: datetime,
    seed_end: datetime,
) -> str:
    oil_name = _resolve_oil_type(spec.oil_type, model.oiltypes)
    seed_time: datetime | list[datetime]
    if spec.duration_hours <= 0.0 or seed_end <= seed_start:
        seed_time = seed_start
        m3_per_hour = float(spec.volume_m3)
    else:
        seed_time = [seed_start, seed_end]
        m3_per_hour = float(spec.volume_m3) / float(spec.duration_hours)

    if spec.geojson_polygon is not None:
        gjson = spec.geojson_polygon
        if isinstance(gjson, (str, Path)):
            p = Path(gjson)
            if p.is_file():
                gjson = json.loads(p.read_text(encoding="utf-8"))
        model.set_config("seed:oil_type", oil_name)
        model.seed_from_geojson(gjson)
        return oil_name

    model.seed_elements(
        lon=float(spec.lon),
        lat=float(spec.lat),
        z=float(spec.z),
        radius=float(spec.radius_m),
        number=int(spec.num_elements),
        time=seed_time,
        oil_type=oil_name,
        m3_per_hour=m3_per_hour,
    )
    return oil_name


def run_openoil_simulation(
    spec: SpillReleaseSpec,
    *,
    roms_run_dirs: Sequence[str | Path],
    out_nc_path: str | Path,
    start_time: datetime,
    end_time: datetime | None = None,
    forecast_hours: float = 120.0,
    time_step_seconds: int = 900,
    output_interval_minutes: int = 60,
    wrf_dir: str | Path | None = None,
    wave_file: str | Path | None = None,
    roms_cf_files: Sequence[str | Path] = (),
    seed_rng: int | None = 42,
    loglevel: int = 30,
) -> dict[str, Any]:
    """
    Execute a 3D forward weathering forecast or backward SAR trajectory run using OpenOil.

    In `backtrack=True` mode, runs backward (`time_step < 0`) with weathering processes disabled
    and rollback coastline action to attribute an observed slick back to potential sources.
    """
    if seed_rng is not None:
        np.random.seed(seed_rng)

    out_path = Path(out_nc_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(f".nc.tmp.{os.getpid()}")
    if tmp_path.exists():
        tmp_path.unlink()

    start_naive = _to_naive_utc(start_time)
    if spec.backtrack:
        if end_time is None:
            end_naive = start_naive - timedelta(hours=abs(float(forecast_hours)))
        else:
            end_naive = _to_naive_utc(end_time)
        seed_start = start_naive
        seed_end = start_naive
    else:
        if end_time is None:
            end_naive = start_naive + timedelta(hours=float(forecast_hours))
        else:
            end_naive = _to_naive_utc(end_time)
        seed_start = start_naive
        seed_end = start_naive + timedelta(hours=max(0.0, float(spec.duration_hours)))

    readers, wind_nc = build_openoil_readers(
        roms_run_dirs=roms_run_dirs,
        roms_cf_files=roms_cf_files,
        wrf_dir=wrf_dir,
        wave_file=wave_file,
        adapter_dir=out_path.parent,
    )

    o = OpenOil(loglevel=loglevel, weathering_model="noaa")
    o.add_reader(readers)

    o.set_config("general:use_auto_landmask", True)
    o.set_config("drift:wind_uncertainty", 0.5)
    o.set_config("drift:current_uncertainty", 0.03)
    o.set_config("drift:advection_scheme", "euler")

    if spec.backtrack:
        o.set_config("general:coastline_action", "previous")
        o.set_config("drift:vertical_mixing", False)
        o.set_config("processes:evaporation", False)
        o.set_config("processes:emulsification", False)
        o.set_config("processes:dispersion", False)
        dt_run = -abs(int(time_step_seconds))
    else:
        o.set_config("general:coastline_action", "stranding")
        o.set_config("drift:vertical_mixing", True)
        o.set_config("processes:evaporation", True)
        o.set_config("processes:emulsification", True)
        o.set_config("processes:dispersion", True)
        dt_run = abs(int(time_step_seconds))

    resolved_oil = _seed_spec(o, spec, seed_start=seed_start, seed_end=seed_end)
    dt_out = max(abs(dt_run), int(output_interval_minutes) * 60)

    o.run(
        end_time=end_naive,
        time_step=dt_run,
        time_step_output=dt_out,
        outfile=str(tmp_path),
    )

    if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
        raise RuntimeError(f"OpenOil failed to produce trajectory file at {tmp_path}")
    tmp_path.replace(out_path)

    return {
        "scenario_id": spec.scenario_id,
        "name": spec.name,
        "oil_type": resolved_oil,
        "backtrack": bool(spec.backtrack),
        "start_time": start_naive.isoformat() + "Z",
        "end_time": end_naive.isoformat() + "Z",
        "trajectory_nc": str(out_path),
        "wind_adapter_nc": str(wind_nc) if wind_nc is not None else None,
        "wave_file": str(wave_file) if wave_file is not None else None,
        "num_elements": int(spec.num_elements),
        "volume_m3": float(spec.volume_m3),
        "duration_hours": float(spec.duration_hours),
        "source_lon": float(spec.lon),
        "source_lat": float(spec.lat),
        "source_z_m": float(spec.z),
    }


@dataclass
class SarSlickSeedSpec:
    """
    Validated Sentinel-1 SAR slick detection specification for multi-spill OpenOil runs.

    Groups share a single set of loaded environmental readers (ROMS + WRF + Wave) and are
    partitioned by verified ADIOS `oil_type` so each heterogeneous slick carries its exact
    hydrocarbon weathering kinetics while keeping `origin_marker` mapped 1:1 to `slick_id`.
    """

    origin_marker: int
    slick_id: str
    slick_timestamp: datetime | str
    lon: float
    lat: float
    volume_m3: float
    oil_type: str = "QATAR MARINE"
    num_elements: int = 120
    polygons: Sequence[Mapping[str, Any]] = ()
    source_category: str = "unattributed"
    attribution_label: str = "Unattributed Dark Slick"
    machine_confidence: float = 1.0
    area_m2: float = 0.0
    s1_scene_id: str = ""
    bonn_code: str = ""
    wind_speed_ms: float | None = None
    slick_url: str = ""


def _haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    import math

    r = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return float(2.0 * r * math.asin(min(1.0, math.sqrt(a))))


def _parse_any_utc_naive(ts: datetime | str) -> datetime:
    if isinstance(ts, str):
        text = ts.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
    elif isinstance(ts, datetime):
        dt = ts
    else:
        raise TypeError(f"Expected datetime or ISO string, got {type(ts)!r}")
    return _to_naive_utc(dt)


def _seed_sar_slick_polygons(
    model: OpenOil,
    slick: SarSlickSeedSpec,
    *,
    resolved_oil: str,
    seed_time: datetime,
) -> int:
    """
    Seed Lagrangian oil elements over each component ring of a GeoJSON MultiPolygon.

    Elements and volume (`m3`) are partitioned linearly by normalized polygon area so surface
    film mass per unit area matches the Bonn Agreement thickness estimate. Falls back to circular
    centroid seeding if a degenerate ring has <3 vertices.
    """
    polys = [p for p in (slick.polygons or ()) if len(p.get("lons") or []) >= 3]
    total_n = max(1, int(slick.num_elements))
    total_vol = max(0.1, float(slick.volume_m3))

    if not polys:
        radius_m = max(150.0, float(np.sqrt(max(1.0, slick.area_m2) / np.pi)) if slick.area_m2 > 0 else 250.0)
        model.seed_elements(
            lon=float(slick.lon),
            lat=float(slick.lat),
            z=0.0,
            radius=min(radius_m, 2500.0),
            number=total_n,
            time=seed_time,
            oil_type=resolved_oil,
            m3_per_hour=total_vol,
            origin_marker=int(slick.origin_marker),
        )
        return total_n

    fracs = np.array([max(1e-6, float(p.get("area_fraction") or 1.0)) for p in polys], dtype=np.float64)
    fracs /= float(fracs.sum())

    # Allocate integer particle counts summing to total_n while guaranteeing >=1 per component
    counts = np.maximum(1, np.floor(fracs * total_n).astype(np.int64))
    while int(counts.sum()) > total_n and np.any(counts > 1):
        idx_max = int(np.argmax(counts))
        counts[idx_max] -= 1
    while int(counts.sum()) < total_n:
        idx_max = int(np.argmax(fracs))
        counts[idx_max] += 1

    seeded = 0
    for poly, n_poly, frac in zip(polys, counts, fracs):
        lons = np.asarray(poly["lons"], dtype=np.float64)
        lats = np.asarray(poly["lats"], dtype=np.float64)
        vol_poly = max(0.05, float(total_vol * frac))
        model.seed_within_polygon(
            lons,
            lats,
            number=int(n_poly),
            time=seed_time,
            oil_type=resolved_oil,
            m3_per_hour=vol_poly,
            origin_marker=int(slick.origin_marker),
        )
        seeded += int(n_poly)
    return seeded


def _merge_group_trajectories(
    group_nc_paths: Sequence[Path],
    out_nc_path: Path,
    *,
    start_naive: datetime,
    end_naive: datetime,
    dt_out_seconds: int,
) -> Path:
    """
    Merge multiple oil-class OpenOil trajectory NetCDFs onto one uniform UTC master timeline.

    Because OpenDrift initializes each file's `time` axis at that group's earliest seed time,
    heterogeneous ADIOS oil groups (e.g. an IFO-180 spill seeded at T+0h and a Qatar Marine slick
    detected at T+14h) are projected onto identical UTC hourly bins so downstream Eulerian grids
    and particle animations remain synchronized across all active slicks.
    """
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    start_sec = start_naive.replace(tzinfo=timezone.utc).timestamp()
    end_sec = end_naive.replace(tzinfo=timezone.utc).timestamp()
    step = float(dt_out_seconds)
    n_master_t = max(2, int(round((end_sec - start_sec) / step)) + 1)
    master_time_sec = start_sec + np.arange(n_master_t, dtype=np.float64) * step

    var_names_2d = [
        "lon",
        "lat",
        "z",
        "status",
        "mass_oil",
        "mass_evaporated",
        "mass_dispersed",
        "mass_biodegraded",
        "viscosity",
        "water_fraction",
        "origin_marker",
        "oil_film_thickness",
    ]

    datasets = [netCDF4.Dataset(str(p), "r") for p in group_nc_paths]
    try:
        traj_counts = [len(ds.dimensions["trajectory"]) for ds in datasets]
        total_traj = int(sum(traj_counts))

        present_vars: list[str] = []
        status_attrs: dict[str, Any] = {}
        var_attrs: dict[str, dict[str, Any]] = {}
        var_dtypes: dict[str, Any] = {}

        for v in var_names_2d:
            if any(v in ds.variables for ds in datasets):
                present_vars.append(v)
                for ds in datasets:
                    if v in ds.variables:
                        src_v = ds.variables[v]
                        var_dtypes[v] = src_v.dtype
                        var_attrs[v] = {
                            k: src_v.getncattr(k)
                            for k in src_v.ncattrs()
                            if k != "_FillValue"
                        }
                        if v == "status":
                            status_attrs = dict(var_attrs[v])
                        break

        tmp_out = out_nc_path.with_suffix(f".nc.tmp.{os.getpid()}")
        if tmp_out.exists():
            tmp_out.unlink()

        with netCDF4.Dataset(str(tmp_out), "w", format="NETCDF4") as out_nc:
            out_nc.Conventions = "CF-1.6"
            out_nc.source = "AirBlender OpenOil Multi-Spill Coupled Simulation"
            out_nc.createDimension("trajectory", total_traj)
            out_nc.createDimension("time", n_master_t)

            v_tr = out_nc.createVariable("trajectory", "i4", ("trajectory",))
            v_tr[:] = np.arange(1, total_traj + 1, dtype=np.int32)

            v_t = out_nc.createVariable("time", "f8", ("time",))
            v_t.standard_name = "time"
            v_t.units = "seconds since 1970-01-01 00:00:00"
            v_t.calendar = "proleptic_gregorian"
            v_t[:] = master_time_sec

            out_arrays: dict[str, np.ma.MaskedArray] = {}
            for v in present_vars:
                dtype = var_dtypes[v]
                if np.issubdtype(dtype, np.integer):
                    fill_v = np.int32(-999999) if v == "origin_marker" else np.int32(-2147483647)
                    arr = np.ma.masked_all((total_traj, n_master_t), dtype=np.int32)
                    arr.set_fill_value(fill_v)
                else:
                    arr = np.ma.masked_all((total_traj, n_master_t), dtype=np.float32)
                    arr.set_fill_value(np.float32(9.96921e36))
                out_arrays[v] = arr

            row_cursor = 0
            for ds, n_tr in zip(datasets, traj_counts):
                if n_tr == 0:
                    continue
                tvar = ds.variables["time"]
                tvals = np.asarray(tvar[:], dtype=np.float64)
                units = getattr(tvar, "units", "seconds since 1970-01-01 00:00:00")
                cal = getattr(tvar, "calendar", "standard")
                dts = netCDF4.num2date(tvals, units=units, calendar=cal)
                g_sec = np.array(
                    [
                        datetime(d.year, d.month, d.day, d.hour, d.minute, d.second, tzinfo=timezone.utc).timestamp()
                        for d in dts
                    ],
                    dtype=np.float64,
                )
                # Map each group timestamp onto nearest master UTC bin within half output interval
                dest_cols: list[int] = []
                src_cols: list[int] = []
                for gi, gs in enumerate(g_sec):
                    mi = int(np.argmin(np.abs(master_time_sec - gs)))
                    if abs(float(master_time_sec[mi]) - gs) <= 0.51 * step:
                        src_cols.append(gi)
                        dest_cols.append(mi)

                if src_cols:
                    s_idx = np.asarray(src_cols, dtype=np.int64)
                    d_idx = np.asarray(dest_cols, dtype=np.int64)
                    for v in present_vars:
                        if v not in ds.variables:
                            continue
                        raw = np.ma.asarray(ds.variables[v][:, s_idx])
                        target = out_arrays[v][row_cursor : row_cursor + n_tr, :]
                        for local_k, dest_k in enumerate(d_idx):
                            target[:, dest_k] = raw[:, local_k]

                row_cursor += n_tr

            for v in present_vars:
                dtype = "i4" if np.issubdtype(var_dtypes[v], np.integer) else "f4"
                fv = -999999 if (dtype == "i4" and v == "origin_marker") else (-2147483647 if dtype == "i4" else np.float32(9.96921e36))
                nv = out_nc.createVariable(v, dtype, ("trajectory", "time"), fill_value=fv)
                for ak, av in (status_attrs if v == "status" else var_attrs.get(v, {})).items():
                    nv.setncattr(ak, av)
                nv[:] = out_arrays[v]

        tmp_out.replace(out_nc_path)
    finally:
        for ds in datasets:
            ds.close()
    return out_nc_path


def run_multispill_openoil_simulation(
    slicks: Sequence[SarSlickSeedSpec | Mapping[str, Any]],
    *,
    roms_run_dirs: Sequence[str | Path],
    out_nc_path: str | Path,
    start_time: datetime,
    end_time: datetime | None = None,
    forecast_hours: float = 120.0,
    time_step_seconds: int = 900,
    output_interval_minutes: int = 60,
    wrf_dir: str | Path | None = None,
    wave_file: str | Path | None = None,
    roms_cf_files: Sequence[str | Path] = (),
    wind_nc_path: str | Path | None = None,
    run_backtracks_near_qatar: bool = True,
    backtrack_hours: float = 24.0,
    backtrack_near_qatar_km: float = 85.0,
    max_backtracks: int = 5,
    seed_rng: int | None = 42,
    loglevel: int = 30,
) -> dict[str, Any]:
    """
    Execute an operational multi-spill 3D OpenOil forecast across K simultaneous SAR slicks.

    Loads ROMS + WRF + ECMWF Wave readers once, groups slicks into up to 3 verified ADIOS
    oil classes, runs vectorized multi-polygon Advection + NOAA weathering simulations preserving
    `origin_marker`, merges all trajectories onto a unified UTC timeline, and optionally computes
    -24h backward source-attribution tracks for unattributed slicks within `backtrack_near_qatar_km`
    of Qatar receptors. Handles zero active slicks cleanly without launching OpenOil.
    """
    if seed_rng is not None:
        np.random.seed(seed_rng)

    out_path = Path(out_nc_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    start_naive = _to_naive_utc(start_time)
    end_naive = _to_naive_utc(end_time) if end_time is not None else (start_naive + timedelta(hours=float(forecast_hours)))

    parsed_slicks: list[SarSlickSeedSpec] = []
    for item in slicks:
        if isinstance(item, SarSlickSeedSpec):
            parsed_slicks.append(item)
        else:
            parsed_slicks.append(
                SarSlickSeedSpec(
                    origin_marker=int(item["origin_marker"]),
                    slick_id=str(item["slick_id"]),
                    slick_timestamp=item["slick_timestamp"],
                    lon=float(item.get("centroid_lon") if "centroid_lon" in item else item["lon"]),
                    lat=float(item.get("centroid_lat") if "centroid_lat" in item else item["lat"]),
                    volume_m3=float(item.get("volume_m3") or 10.0),
                    oil_type=str(item.get("oil_type") or "QATAR MARINE"),
                    num_elements=int(item.get("num_elements") or 120),
                    polygons=item.get("polygons") or (),
                    source_category=str(item.get("source_category") or "unattributed"),
                    attribution_label=str(item.get("attribution_label") or "Unattributed Dark Slick"),
                    machine_confidence=float(item.get("machine_confidence") or 1.0),
                    area_m2=float(item.get("area_m2") or 0.0),
                    s1_scene_id=str(item.get("s1_scene_id") or ""),
                    bonn_code=str(item.get("bonn_code") or ""),
                    wind_speed_ms=item.get("wind_speed_ms"),
                    slick_url=str(item.get("slick_url") or ""),
                )
            )

    if not parsed_slicks:
        return {
            "scenario_id": "gulf_live_sar",
            "mode": "live_sar",
            "start_time": start_naive.isoformat() + "Z",
            "end_time": end_naive.isoformat() + "Z",
            "trajectory_nc": None,
            "wind_adapter_nc": str(wind_nc_path) if wind_nc_path else None,
            "wave_file": str(wave_file) if wave_file else None,
            "total_active_slicks": 0,
            "total_elements": 0,
            "total_volume_m3": 0.0,
            "slick_records": [],
        }

    # Build shared readers once across all oil classes and backtrack traces
    readers, wind_nc = build_openoil_readers(
        roms_run_dirs=roms_run_dirs,
        roms_cf_files=roms_cf_files,
        wrf_dir=wrf_dir,
        wave_file=wave_file,
        adapter_dir=out_path.parent,
    )
    if wind_nc is None and wind_nc_path is not None and Path(wind_nc_path).is_file():
        wind_nc = Path(wind_nc_path)
        readers.append(reader_netCDF_CF_generic.Reader(str(wind_nc)))

    probe_model = OpenOil(loglevel=50, weathering_model="noaa")
    known_oils = list(probe_model.oiltypes)

    grouped: dict[str, list[SarSlickSeedSpec]] = {}
    for sk in parsed_slicks:
        resolved = _resolve_oil_type(sk.oil_type, known_oils)
        grouped.setdefault(resolved, []).append(sk)

    dt_run = abs(int(time_step_seconds))
    dt_out = max(dt_run, int(output_interval_minutes) * 60)
    max_seed_dt = end_naive - timedelta(seconds=dt_run)

    group_nc_paths: list[Path] = []
    total_seeded = 0
    for g_idx, (oil_name, g_slicks) in enumerate(sorted(grouped.items())):
        o = OpenOil(loglevel=loglevel, weathering_model="noaa")
        o.add_reader(readers)
        o.set_config("general:use_auto_landmask", True)
        o.set_config("general:coastline_action", "stranding")
        o.set_config("drift:vertical_mixing", True)
        o.set_config("drift:wind_uncertainty", 0.5)
        o.set_config("drift:current_uncertainty", 0.03)
        o.set_config("drift:advection_scheme", "euler")
        o.set_config("processes:evaporation", True)
        o.set_config("processes:emulsification", True)
        o.set_config("processes:dispersion", True)

        for sk in g_slicks:
            raw_seed_dt = _parse_any_utc_naive(sk.slick_timestamp)
            # Clamp lookback detections before t0 cleanly onto forecast initialization `start_naive`
            # so OpenDrift does not request out-of-range reader velocities prior to cycle start.
            eff_seed_dt = max(start_naive, min(raw_seed_dt, max_seed_dt))
            total_seeded += _seed_sar_slick_polygons(
                o,
                sk,
                resolved_oil=oil_name,
                seed_time=eff_seed_dt,
            )

        group_nc = out_path.with_name(f"{out_path.stem}_group{g_idx}_{os.getpid()}.nc")
        if group_nc.exists():
            group_nc.unlink()
        o.run(
            end_time=end_naive,
            time_step=dt_run,
            time_step_output=dt_out,
            outfile=str(group_nc),
        )
        group_nc_paths.append(group_nc)

    try:
        _merge_group_trajectories(
            group_nc_paths,
            out_path,
            start_naive=start_naive,
            end_naive=end_naive,
            dt_out_seconds=dt_out,
        )
    finally:
        for gp in group_nc_paths:
            gp.unlink(missing_ok=True)

    # Selective -24h backward attribution for unattributed slicks within `backtrack_near_qatar_km`
    qatar_anchors = [
        (51.5310, 25.2854),  # Doha
        (51.5800, 25.9200),  # Ras Laffan
        (52.4100, 25.6700),  # Halul Island
    ]
    reader_start_candidates = [
        _to_naive_utc(r.start_time)
        for r in readers
        if getattr(r, "start_time", None) is not None
    ]
    min_reader_dt = max(reader_start_candidates) if reader_start_candidates else start_naive

    enriched_records: list[dict[str, Any]] = []
    backtrack_count = 0
    for sk in parsed_slicks:
        min_dist_km = min(_haversine_km(sk.lon, sk.lat, ax, ay) for ax, ay in qatar_anchors)
        rec: dict[str, Any] = {
            "origin_marker": int(sk.origin_marker),
            "slick_id": sk.slick_id,
            "slick_timestamp": _parse_any_utc_naive(sk.slick_timestamp).isoformat() + "Z",
            "centroid_lon": float(sk.lon),
            "centroid_lat": float(sk.lat),
            "area_m2": float(sk.area_m2),
            "area_km2": round(float(sk.area_m2) / 1e6, 4),
            "volume_m3": float(sk.volume_m3),
            "oil_type": _resolve_oil_type(sk.oil_type, known_oils),
            "bonn_code": sk.bonn_code,
            "source_category": sk.source_category,
            "attribution_label": sk.attribution_label,
            "machine_confidence": float(sk.machine_confidence),
            "s1_scene_id": sk.s1_scene_id,
            "wind_speed_ms": sk.wind_speed_ms,
            "slick_url": sk.slick_url,
            "distance_to_qatar_km": round(min_dist_km, 1),
            "backtrack_track": None,
        }

        if (
            run_backtracks_near_qatar
            and sk.source_category == "unattributed"
            and min_dist_km <= float(backtrack_near_qatar_km)
            and backtrack_count < int(max_backtracks)
        ):
            bt_start = _parse_any_utc_naive(sk.slick_timestamp)
            if bt_start > min_reader_dt + timedelta(hours=1.0) and bt_start <= end_naive:
                bt_end = max(min_reader_dt, bt_start - timedelta(hours=abs(float(backtrack_hours))))
                bt_nc = out_path.with_name(f"{out_path.stem}_bt_{sk.origin_marker}_{os.getpid()}.nc")
                try:
                    obt = OpenOil(loglevel=loglevel, weathering_model="noaa")
                    obt.add_reader(readers)
                    obt.set_config("general:use_auto_landmask", True)
                    obt.set_config("general:coastline_action", "previous")
                    obt.set_config("drift:vertical_mixing", False)
                    obt.set_config("processes:evaporation", False)
                    obt.set_config("processes:emulsification", False)
                    obt.set_config("processes:dispersion", False)
                    obt.seed_elements(
                        lon=float(sk.lon),
                        lat=float(sk.lat),
                        z=0.0,
                        radius=min(max(150.0, float(np.sqrt(max(1.0, sk.area_m2) / np.pi))), 1500.0),
                        number=min(80, max(20, int(sk.num_elements))),
                        time=bt_start,
                        oil_type=rec["oil_type"],
                        m3_per_hour=float(sk.volume_m3),
                    )
                    obt.run(
                        end_time=bt_end,
                        time_step=-abs(dt_run),
                        time_step_output=dt_out,
                        outfile=str(bt_nc),
                    )
                    with netCDF4.Dataset(str(bt_nc), "r") as bds:
                        blon = np.ma.asarray(bds.variables["lon"][:])
                        blat = np.ma.asarray(bds.variables["lat"][:])
                        btvar = bds.variables["time"]
                        bdts = netCDF4.num2date(
                            btvar[:],
                            units=getattr(btvar, "units", "seconds since 1970-01-01 00:00:00"),
                            calendar=getattr(btvar, "calendar", "standard"),
                        )
                        track_pts: list[dict[str, Any]] = []
                        for ti, bdt in enumerate(bdts):
                            col_lon = blon[:, ti].compressed()
                            col_lat = blat[:, ti].compressed()
                            if col_lon.size == 0 or col_lat.size == 0:
                                continue
                            track_pts.append(
                                {
                                    "time": f"{bdt.year:04d}-{bdt.month:02d}-{bdt.day:02d}T{bdt.hour:02d}:{bdt.minute:02d}:{bdt.second:02d}Z",
                                    "lon": round(float(np.mean(col_lon)), 5),
                                    "lat": round(float(np.mean(col_lat)), 5),
                                }
                            )
                        if len(track_pts) >= 2:
                            rec["backtrack_track"] = track_pts
                            backtrack_count += 1
                except Exception:
                    rec["backtrack_track"] = None
                finally:
                    bt_nc.unlink(missing_ok=True)
        enriched_records.append(rec)

    return {
        "scenario_id": "gulf_live_sar",
        "mode": "live_sar",
        "start_time": start_naive.isoformat() + "Z",
        "end_time": end_naive.isoformat() + "Z",
        "trajectory_nc": str(out_path),
        "wind_adapter_nc": str(wind_nc) if wind_nc is not None else None,
        "wave_file": str(wave_file) if wave_file is not None else None,
        "total_active_slicks": len(parsed_slicks),
        "oil_classes_run": sorted(grouped.keys()),
        "total_elements": int(total_seeded),
        "total_volume_m3": round(sum(float(s.volume_m3) for s in parsed_slicks), 2),
        "backtracks_computed": int(backtrack_count),
        "slick_records": enriched_records,
    }


def build_arg_parser(parser: Any) -> Any:
    """Register CLI flags for `airblender run-openoil`."""
    parser.add_argument("--scenario-id", required=True)
    parser.add_argument("--name", default=None)
    parser.add_argument("--roms-dir", dest="roms_dirs", nargs="+", required=True, help="Ordered ROMS run dirs (child first)")
    parser.add_argument("--out", required=True, help="Output OpenDrift trajectory NetCDF path")
    parser.add_argument("--start", required=True, help="UTC start ISO or YYYY-MM-DD_HH:MM:SS")
    parser.add_argument("--hours", type=float, default=120.0, help="Simulation duration hours (default: 120)")
    parser.add_argument("--lat", type=float, required=True)
    parser.add_argument("--lon", type=float, required=True)
    parser.add_argument("--depth-m", type=float, default=0.0, help="Release depth m (<=0, default 0 surface)")
    parser.add_argument("--radius-m", type=float, default=150.0)
    parser.add_argument("--volume-m3", type=float, default=500.0)
    parser.add_argument("--duration-hours", type=float, default=6.0)
    parser.add_argument("--oil-type", default="QATAR MARINE")
    parser.add_argument("--num-elements", type=int, default=5000)
    parser.add_argument("--output-interval-minutes", type=int, default=60)
    parser.add_argument("--wrf-dir", default=None)
    parser.add_argument("--wave-file", default=None)
    parser.add_argument("--backtrack", action="store_true")
    parser.add_argument("--geojson", default=None, help="Optional GeoJSON polygon path for slick seeding")
    return parser


__all__ = [
    "SarSlickSeedSpec",
    "SpillReleaseSpec",
    "build_arg_parser",
    "build_openoil_readers",
    "build_wind_adapter_nc",
    "run_multispill_openoil_simulation",
    "run_openoil_simulation",
]
