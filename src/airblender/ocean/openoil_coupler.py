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
    "SpillReleaseSpec",
    "build_arg_parser",
    "build_openoil_readers",
    "build_wind_adapter_nc",
    "run_openoil_simulation",
]
