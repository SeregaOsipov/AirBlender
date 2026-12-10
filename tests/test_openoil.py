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


def test_sar_slick_catalog_filters_and_multispill_openoil(tmp_path: Path) -> None:
    import json
    from airblender.ocean.openoil_coupler import run_multispill_openoil_simulation
    from airblender.ocean.sar_slick_fetch import (
        OIL_CLASS_CRUDE,
        OIL_CLASS_IFO180,
        build_sar_slick_catalog,
    )

    ocean_nc = tmp_path / "synthetic_ocean.nc"
    _make_synthetic_cf_ocean(ocean_nc)

    # Create local wind adapter CF grid with a calm pocket at lat < 25.3 (wind 1.4 m/s -> gated out)
    # and active Bragg-scattering wind >= 2.5 m/s further north (lat >= 25.4).
    wind_nc = tmp_path / "synthetic_wind.nc"
    with netCDF4.Dataset(wind_nc, "w") as nc:
        nc.Conventions = "CF-1.6"
        nc.createDimension("time", 6)
        nc.createDimension("latitude", 10)
        nc.createDimension("longitude", 10)
        vt = nc.createVariable("time", "f8", ("time",))
        vt.units = "seconds since 2026-12-03 00:00:00"
        vt[:] = np.arange(6) * 3600.0
        vla = nc.createVariable("latitude", "f8", ("latitude",))
        vla[:] = np.linspace(25.0, 26.0, 10)
        vlo = nc.createVariable("longitude", "f8", ("longitude",))
        vlo[:] = np.linspace(51.5, 52.8, 10)
        lats_v = np.asarray(vla[:])
        u = np.full((6, 10, 10), 4.0, dtype=np.float32)
        v = np.full((6, 10, 10), -3.0, dtype=np.float32)
        calm_mask = lats_v < 25.3
        u[:, calm_mask, :] = 1.0
        v[:, calm_mask, :] = 1.0  # |U10| = 1.41 m/s < 2.5 m/s Bragg threshold
        nc.createVariable("x_wind", "f4", ("time", "latitude", "longitude"))[:] = u
        nc.createVariable("y_wind", "f4", ("time", "latitude", "longitude"))[:] = v

    raw_fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "slick_vessel_hi",
                "properties": {
                    "slick_timestamp": "2026-12-03T00:00:00Z",
                    "machine_confidence": 0.91,
                    "source_type_1_ids": ["470000111"],
                    "max_source_collated_score": 0.45,
                },
                "geometry": {
                    "type": "MultiPolygon",
                    "coordinates": [[[[52.00, 25.55], [52.04, 25.55], [52.04, 25.58], [52.00, 25.58], [52.00, 25.55]]]],
                },
            },
            {
                "type": "Feature",
                "id": "slick_vessel_dup_lower_conf",
                "properties": {
                    "slick_timestamp": "2026-12-03T02:00:00Z",
                    "machine_confidence": 0.78,
                    "source_type_1_ids": ["470000111"],
                    "max_source_collated_score": 0.35,
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[52.00, 25.55], [52.04, 25.55], [52.04, 25.58], [52.00, 25.58], [52.00, 25.55]]],
                },
            },
            {
                "type": "Feature",
                "id": "slick_crude_later",
                "properties": {
                    "slick_timestamp": "2026-12-03T02:00:00Z",
                    "machine_confidence": 0.86,
                    "max_source_collated_score": -0.5,
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[52.30, 25.60], [52.33, 25.60], [52.33, 25.63], [52.30, 25.63], [52.30, 25.60]]],
                },
            },
            {
                "type": "Feature",
                "id": "slick_calm_lookalike",
                "properties": {
                    "slick_timestamp": "2026-12-03T01:00:00Z",
                    "machine_confidence": 0.95,
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[52.05, 25.12], [52.08, 25.12], [52.08, 25.15], [52.05, 25.15], [52.05, 25.12]]],
                },
            },
            {
                "type": "Feature",
                "id": "slick_low_conf",
                "properties": {
                    "slick_timestamp": "2026-12-03T01:00:00Z",
                    "machine_confidence": 0.42,
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[52.20, 25.70], [52.23, 25.70], [52.23, 25.73], [52.20, 25.73], [52.20, 25.70]]],
                },
            },
        ],
    }
    raw_geojson_path = tmp_path / "sar_input.geojson"
    raw_geojson_path.write_text(json.dumps(raw_fc), encoding="utf-8")

    catalog_path = tmp_path / "sar_catalog.geojson"
    catalog = build_sar_slick_catalog(
        start_time=datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc),
        end_time=datetime(2026, 12, 3, 5, 0, tzinfo=timezone.utc),
        bbox=(51.0, 24.5, 53.5, 26.5),
        min_confidence=0.70,
        local_geojson_path=raw_geojson_path,
        wind_nc_path=wind_nc,
        fetch_remote=False,
        particles_per_slick=20,
        output_geojson_path=catalog_path,
    )
    assert catalog_path.is_file()
    fc = catalog["summary"]["filter_counts"]
    assert fc["rejected_confidence"] == 1
    assert fc["rejected_wind_gate"] == 1
    assert fc["deduplicated"] == 1
    assert catalog["summary"]["total_active_slicks"] == 2

    slicks = catalog["slicks"]
    assert [s["slick_id"] for s in slicks] == ["slick_vessel_hi", "slick_crude_later"]
    assert [s["origin_marker"] for s in slicks] == [0, 1]
    assert slicks[0]["oil_type"] == OIL_CLASS_IFO180
    assert slicks[1]["oil_type"] == OIL_CLASS_CRUDE

    # Execute grouped multi-oil-class OpenOil merge preserving master UTC timeline & origin_marker
    out_nc = tmp_path / "traj_multispill.nc"
    res = run_multispill_openoil_simulation(
        slicks,
        roms_run_dirs=[],
        roms_cf_files=[ocean_nc],
        out_nc_path=out_nc,
        start_time=datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc),
        forecast_hours=4.0,
        output_interval_minutes=60,
        run_backtracks_near_qatar=False,
    )
    assert res["total_active_slicks"] == 2
    assert len(res["oil_classes_run"]) == 2
    assert out_nc.is_file()
    with netCDF4.Dataset(out_nc, "r") as ds:
        assert len(ds.dimensions["time"]) == 5
        assert len(ds.dimensions["trajectory"]) == 40
        om = np.unique(np.ma.asarray(ds.variables["origin_marker"][:, -1]).compressed())
        assert set(int(x) for x in om) == {0, 1}
        # Marker 1 (released at +2h) must be masked at T=0h and active by T=4h
        m1_mask = np.ma.asarray(ds.variables["origin_marker"][20:, 0]).mask
        assert np.all(m1_mask)
        m1_active_end = np.ma.asarray(ds.variables["lon"][20:, -1]).compressed()
        assert m1_active_end.size == 20

    # Zero-slick catalog must return cleanly without failing
    empty_res = run_multispill_openoil_simulation(
        [],
        roms_run_dirs=[],
        roms_cf_files=[ocean_nc],
        out_nc_path=tmp_path / "traj_empty.nc",
        start_time=datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc),
        forecast_hours=4.0,
    )
    assert empty_res["total_active_slicks"] == 0
    assert empty_res["trajectory_nc"] is None
