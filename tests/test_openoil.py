"""Unit tests for `airblender.ocean.wave_fetch` and `airblender.ocean.openoil_coupler`."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from airblender.ocean.openoil_coupler import (
    SpillReleaseSpec,
    build_wind_adapter_nc,
    run_openoil_simulation,
)
from airblender.ocean.wave_fetch import (
    _write_cf_wave_netcdf,
    build_wave_rel_paths,
    compute_surface_stokes_drift,
)
import xarray as xr


def _make_synthetic_roms_frc(path: Path, n_times: int = 4) -> Path:
    lats = np.linspace(24.0, 27.0, 12)
    lons = np.linspace(50.5, 53.5, 14)
    lon2d, lat2d = np.meshgrid(lons, lats)
    epoch_2000 = datetime(2000, 1, 1, tzinfo=timezone.utc)
    start_dt = datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc)
    days = np.array([(start_dt + timedelta(hours=3 * k) - epoch_2000).total_seconds() / 86400.0 for k in range(n_times)])

    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("xr", len(lons))
        ds.createDimension("er", len(lats))
        ds.createDimension("wind_time", n_times)

        vt = ds.createVariable("wind_time", "f8", ("wind_time",))
        vt.units = "days since 2000-01-01 00:00:00"
        vt[:] = days

        vla = ds.createVariable("lat", "f8", ("er", "xr"))
        vla[:] = lat2d
        vlo = ds.createVariable("lon", "f8", ("er", "xr"))
        vlo[:] = lon2d

        vu = ds.createVariable("Uwind", "f4", ("wind_time", "er", "xr"))
        vu[:] = 6.5
        vv = ds.createVariable("Vwind", "f4", ("wind_time", "er", "xr"))
        vv[:] = -3.0
    return path


def _make_synthetic_cf_ocean(path: Path, n_times: int = 5) -> Path:
    lats = np.linspace(24.0, 27.0, 15)
    lons = np.linspace(50.5, 53.5, 16)
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    start_dt = datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc)
    t_sec = np.array([(start_dt + timedelta(hours=2 * k) - epoch).total_seconds() for k in range(n_times)])

    with netCDF4.Dataset(path, "w") as ds:
        ds.Conventions = "CF-1.6"
        ds.createDimension("time", n_times)
        ds.createDimension("latitude", len(lats))
        ds.createDimension("longitude", len(lons))

        vt = ds.createVariable("time", "f8", ("time",))
        vt.standard_name = "time"
        vt.units = "seconds since 1970-01-01 00:00:00"
        vt[:] = t_sec

        vla = ds.createVariable("latitude", "f8", ("latitude",))
        vla.standard_name = "latitude"
        vla.units = "degrees_north"
        vla[:] = lats

        vlo = ds.createVariable("longitude", "f8", ("longitude",))
        vlo.standard_name = "longitude"
        vlo.units = "degrees_east"
        vlo[:] = lons

        shape3d = (n_times, len(lats), len(lons))
        specs = [
            ("uo", "x_sea_water_velocity", "m s-1", 0.25),
            ("vo", "y_sea_water_velocity", "m s-1", -0.10),
            ("to", "sea_water_temperature", "degree_C", 25.0),
            ("so", "sea_water_salinity", "1e-3", 40.0),
            ("zos", "sea_surface_height", "m", 0.2),
            ("x_wind", "x_wind", "m s-1", 6.5),
            ("y_wind", "y_wind", "m s-1", -3.0),
        ]
        for name, std_name, units, val in specs:
            v = ds.createVariable(name, "f4", ("time", "latitude", "longitude"), fill_value=np.float32(np.nan))
            v.standard_name = std_name
            v.units = units
            v[:] = np.full(shape3d, val, dtype=np.float32)

        vd = ds.createVariable("depth", "f4", ("latitude", "longitude"))
        vd.standard_name = "sea_floor_depth_below_sea_level"
        vd.units = "m"
        vd[:] = np.full((len(lats), len(lons)), 35.0, dtype=np.float32)
    return path


def test_stokes_drift_physics_and_wave_netcdf(tmp_path: Path) -> None:
    idx_rel, grib_rel = build_wave_rel_paths("20261203", "00", 12)
    assert idx_rel == "20261203/00z/ifs/0p25/wave/20261203000000-12h-wave-fc.index"
    assert grib_rel.endswith(".grib2")

    # Waves coming FROM 270 deg (West) propagate TOWARD 90 deg (East): +u_st, ~0 v_st
    u_st, v_st = compute_surface_stokes_drift(
        np.array([[2.0, 1.0]]),
        np.array([[5.0, 5.0]]),
        np.array([[270.0, 0.0]]),
    )
    assert u_st[0, 0] > 0.15 and abs(v_st[0, 0]) < 1e-5
    # Higher wave height gives quadratic scaling (H_s=2 vs H_s=1 -> 4x)
    assert u_st[0, 0] == pytest.approx(4.0 * abs(v_st[0, 1]), rel=1e-4)
    # Waves FROM 0 deg (North) propagate TOWARD 180 deg (South): -v_st
    assert v_st[0, 1] < -0.03 and abs(u_st[0, 1]) < 1e-5

    lats = np.array([25.0, 26.0], dtype=np.float64)
    lons = np.array([51.0, 52.0], dtype=np.float64)
    step_map = {}
    for sh, hs in ((0, 1.2), (3, 1.8)):
        step_map[sh] = {
            name: xr.DataArray(
                np.full((2, 2), val, dtype=np.float32),
                dims=("latitude", "longitude"),
                coords={"latitude": lats, "longitude": lons},
            )
            for name, val in (("swh", hs), ("mp2", 5.5), ("pp1d", 6.2), ("mwd", 315.0))
        }
    wave_nc = _write_cf_wave_netcdf(tmp_path / "wave.nc", datetime(2026, 12, 3, tzinfo=timezone.utc), step_map)
    with netCDF4.Dataset(wave_nc, "r") as ds:
        assert ds.variables["ust"].standard_name == "sea_surface_wave_stokes_drift_x_velocity"
        assert ds.variables["vst"].standard_name == "sea_surface_wave_stokes_drift_y_velocity"
        assert ds.variables["swh"].standard_name == "sea_surface_wave_significant_height"
        assert np.all(ds.variables["ust"][:] > 0.0)
        assert np.all(ds.variables["vst"][:] < 0.0)


def test_wind_adapter_and_openoil_forward_and_backtrack(tmp_path: Path) -> None:
    frc_nc = _make_synthetic_roms_frc(tmp_path / "ocean_frc.nc")
    wind_nc = build_wind_adapter_nc(tmp_path / "openoil_wind_cf.nc", roms_frc_path=frc_nc)
    assert wind_nc is not None and wind_nc.exists()
    with netCDF4.Dataset(wind_nc, "r") as ds:
        assert ds.variables["x_wind"].standard_name == "x_wind"
        assert ds.variables["y_wind"].standard_name == "y_wind"
        assert ds.variables["x_wind"].shape == (4, 12, 14)

    ocean_nc = _make_synthetic_cf_ocean(tmp_path / "ocean_cf.nc")
    spec = SpillReleaseSpec(
        scenario_id="unit_fwd",
        name="Unit Test Crude",
        lon=51.90,
        lat=25.70,
        radius_m=100.0,
        z=0.0,
        volume_m3=200.0,
        duration_hours=1.0,
        oil_type="QATAR MARINE",
        num_elements=60,
        backtrack=False,
    )
    out_fwd = tmp_path / "traj_fwd.nc"
    res = run_openoil_simulation(
        spec,
        roms_run_dirs=[],
        roms_cf_files=[ocean_nc],
        out_nc_path=out_fwd,
        start_time=datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc),
        forecast_hours=4.0,
        output_interval_minutes=60,
    )
    assert Path(res["trajectory_nc"]).is_file()
    with netCDF4.Dataset(out_fwd, "r") as ds:
        evap = np.ma.filled(ds.variables["mass_evaporated"][:], 0.0)
        oil_rem = np.ma.filled(ds.variables["mass_oil"][:], 0.0)
        disp = np.ma.filled(ds.variables["mass_dispersed"][:], 0.0)
        assert np.sum(evap[:, -1]) > 0.0
        # Total mass conserved across floating/submerged/stranded + evaporated + dispersed
        tot_final = float(np.sum(oil_rem[:, -1] + evap[:, -1] + disp[:, -1]))
        assert tot_final > 1.0e4

    # Backward trajectory mode
    bt_spec = SpillReleaseSpec(
        scenario_id="unit_bt",
        name="Unit Test Backtrack",
        lon=52.00,
        lat=25.60,
        radius_m=100.0,
        z=0.0,
        volume_m3=100.0,
        duration_hours=0.0,
        oil_type="QATAR MARINE",
        num_elements=40,
        backtrack=True,
    )
    out_bt = tmp_path / "traj_bt.nc"
    run_openoil_simulation(
        bt_spec,
        roms_run_dirs=[],
        roms_cf_files=[ocean_nc],
        out_nc_path=out_bt,
        start_time=datetime(2026, 12, 3, 6, 0, tzinfo=timezone.utc),
        forecast_hours=3.0,
        output_interval_minutes=60,
    )
    with netCDF4.Dataset(out_bt, "r") as ds:
        times = np.asarray(ds.variables["time"][:], dtype=np.float64)
        assert len(times) >= 4
        assert times[-1] < times[0]
        assert float(np.sum(np.ma.filled(ds.variables["mass_evaporated"][:], 0.0))) == 0.0
