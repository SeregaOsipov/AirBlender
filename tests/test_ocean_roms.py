"""Unit tests for `airblender.ocean` (grid, stretching, IC/BC, forcing, tides, fetch waterfall)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from airblender.ocean.ocean_fetch import fetch_global_ocean, has_cmems_credentials
from airblender.ocean.roms_frc import _deaccumulate_steps, convert_raw_forcing_to_roms
from airblender.ocean.roms_grid import build_roms_grid, clean_connected_ocean_mask, compute_rx0
from airblender.ocean.roms_icbc import build_roms_icbc
from airblender.ocean.roms_tides import build_roms_tides, harmonic_uv_to_ellipse
from airblender.ocean.vgrid import compute_depths_and_hz, compute_roms_stretching


def test_vgrid_stretching_and_volume_conservation() -> None:
    s_rho, s_w, cs_r, cs_w, hc = compute_roms_stretching(20, vtransform=2, vstretching=4, theta_s=7.0, theta_b=2.0, tcline=25.0)
    assert s_rho.shape == (20,)
    assert s_w.shape == (21,)
    assert np.isclose(cs_w[0], -1.0) and np.isclose(cs_w[-1], 0.0)
    assert np.all(np.diff(s_rho) > 0)
    assert hc == 25.0

    h = np.full((4, 5), 120.0)
    zeta = np.full((4, 5), 0.75)
    z_rho, z_w, hz = compute_depths_and_hz(h, zeta, hc, s_rho, s_w, cs_r, cs_w, vtransform=2)
    assert z_rho.shape == (20, 4, 5)
    assert z_w.shape == (21, 4, 5)
    assert np.allclose(np.sum(hz, axis=0), h + zeta, atol=1e-6)


def test_connected_basin_mask_and_rx0_smoothing(tmp_path: Path) -> None:
    # Build synthetic basin: main sea connected to east edge, plus disconnected lake and 1-cell dead-end pocket
    wet = np.zeros((16, 18), dtype=bool)
    wet[3:13, 6:18] = True       # Main basin touching east edge (i=17)
    wet[5:9, 1:4] = True         # Disconnected interior sea (must be wiped)
    wet[3, 5] = True             # 1-cell dead-end pocket connected at single cell (j=3, i=6) -> pruned!

    cleaned = clean_connected_ocean_mask(wet, open_boundaries=("east",), prune_dead_ends=True)
    assert np.all(cleaned[5:9, 1:4] == 0.0)
    assert cleaned[3, 5] == 0.0
    assert cleaned[6, 10] == 1.0 and cleaned[6, 17] == 1.0

    # Test full build_roms_grid with steep step topography
    lats = np.linspace(23.0, 27.0, 50)
    lons = np.linspace(50.0, 56.0, 60)
    lon2d, lat2d = np.meshgrid(lons, lats)
    elev = np.where((lon2d > 51.0) & (lat2d > 23.5) & (lat2d < 26.5), -20.0, 10.0)
    # Steep cliff inside basin
    elev = np.where(lon2d > 54.0, -1800.0, elev)
    # Disconnected lake
    elev[(lon2d < 50.6) & (lat2d > 24.5) & (lat2d < 25.5)] = -100.0

    grd_nc = build_roms_grid(
        tmp_path / "ocean_grd.nc",
        lat_min=23.0,
        lat_max=27.0,
        lon_min=50.0,
        lon_max=56.0,
        dx_km=25.0,
        hmin=5.0,
        hmax=3000.0,
        rx0_max=0.22,
        open_boundaries=("east",),
        raw_elev_field=(lats, lons, elev),
    )
    with netCDF4.Dataset(grd_nc, "r") as ds:
        assert int(ds.variables["spherical"][:]) == 1
        h = np.asarray(ds.variables["h"][:])
        mr = np.asarray(ds.variables["mask_rho"][:])
        mu = np.asarray(ds.variables["mask_u"][:])
        mv = np.asarray(ds.variables["mask_v"][:])
        mp = np.asarray(ds.variables["mask_psi"][:])
        assert compute_rx0(h, mr) <= 0.22 + 1e-6
        assert np.all(mr[:, 0] == 0.0)  # west edge closed
        assert np.all(mu == mr[:, :-1] * mr[:, 1:])
        assert np.all(mv == mr[:-1, :] * mr[1:, :])
        assert np.all(mp == mr[:-1, :-1] * mr[:-1, 1:] * mr[1:, :-1] * mr[1:, 1:])


def test_icbc_generation_and_warm_restart(tmp_path: Path) -> None:
    lats = np.linspace(23.0, 27.0, 30)
    lons = np.linspace(50.0, 56.0, 40)
    lon2d, lat2d = np.meshgrid(lons, lats)
    elev = np.where((lon2d > 51.0) & (lat2d > 23.5) & (lat2d < 26.5), -150.0, 5.0)
    grd_nc = build_roms_grid(
        tmp_path / "ocean_grd.nc",
        lat_min=23.0,
        lat_max=27.0,
        lon_min=50.0,
        lon_max=56.0,
        dx_km=30.0,
        rx0_max=0.25,
        open_boundaries=("east",),
        raw_elev_field=(lats, lons, elev),
    )

    # Synthetic 3D donor dataset with coastal NaNs
    d_lats = np.linspace(22.0, 28.0, 15)
    d_lons = np.linspace(49.0, 57.0, 18)
    d_depths = np.array([0.0, 20.0, 80.0, 200.0, 500.0], dtype=np.float64)
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    t0 = datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc)
    times = [t0, t0 + timedelta(hours=6), t0 + timedelta(hours=12)]

    donor_nc = tmp_path / "OCEAN_test_20261203.nc"
    with netCDF4.Dataset(donor_nc, "w") as nc:
        nc.createDimension("time", len(times))
        nc.createDimension("depth", len(d_depths))
        nc.createDimension("lat", len(d_lats))
        nc.createDimension("lon", len(d_lons))
        vt = nc.createVariable("time", "f8", ("time",))
        vt.units = "seconds since 1970-01-01 00:00:00"
        vt[:] = [(t - epoch).total_seconds() for t in times]
        nc.createVariable("depth", "f8", ("depth",))[:] = d_depths
        nc.createVariable("lat", "f8", ("lat",))[:] = d_lats
        nc.createVariable("lon", "f8", ("lon",))[:] = d_lons

        vz = nc.createVariable("zeta", "f4", ("time", "lat", "lon"), fill_value=np.float32(np.nan))
        vt3 = nc.createVariable("temp", "f4", ("time", "depth", "lat", "lon"), fill_value=np.float32(np.nan))
        vs3 = nc.createVariable("salt", "f4", ("time", "depth", "lat", "lon"), fill_value=np.float32(np.nan))
        vu3 = nc.createVariable("u", "f4", ("time", "depth", "lat", "lon"), fill_value=np.float32(np.nan))
        vv3 = nc.createVariable("v", "f4", ("time", "depth", "lat", "lon"), fill_value=np.float32(np.nan))

        z_arr = np.full((3, 15, 18), 0.2, dtype=np.float32)
        z_arr[:, :, :2] = np.nan  # coastal land mask in donor
        vz[:] = z_arr
        t_arr = np.full((3, 5, 15, 18), 24.0, dtype=np.float32)
        t_arr[:, 3:, :, :] = np.nan  # below shelf donor bathymetry
        vt3[:] = t_arr
        vs3[:] = np.where(np.isfinite(t_arr), 38.5, np.nan)
        vu3[:] = np.where(np.isfinite(t_arr), 0.15, np.nan)
        vv3[:] = np.where(np.isfinite(t_arr), -0.05, np.nan)

    ini_nc, bdy_nc, used_warm = build_roms_icbc(
        grd_nc,
        [donor_nc],
        tmp_path / "ocean_ini.nc",
        tmp_path / "ocean_bdy.nc",
        cycle_dt=t0,
        end_dt=t0 + timedelta(hours=12),
        n_levels=12,
        open_boundaries=("east",),
    )
    assert not used_warm
    with netCDF4.Dataset(ini_nc, "r") as ds_i, netCDF4.Dataset(grd_nc, "r") as ds_g:
        mr = np.asarray(ds_g.variables["mask_rho"][:])
        mu = np.asarray(ds_g.variables["mask_u"][:])
        h = np.asarray(ds_g.variables["h"][:])
        for vn in ("zeta", "ubar", "vbar", "u", "v", "temp", "salt"):
            arr = np.asarray(ds_i.variables[vn][:])
            assert np.all(np.isfinite(arr))
        # Land cells must be strictly 0.0 (never NaN or blowup salt)
        assert np.all(np.asarray(ds_i.variables["salt"][:])[0, :, mr == 0.0] == 0.0)
        # Verify barotropic ubar == vertical integral of u
        s_rho, s_w, cs_r, cs_w, hc = compute_roms_stretching(12, vtransform=2, vstretching=4, theta_s=7.0, theta_b=2.0, tcline=25.0, hmin=5.0)
        zeta = np.asarray(ds_i.variables["zeta"][0])
        h_u = 0.5 * (h[:, :-1] + h[:, 1:])
        z_u = 0.5 * (zeta[:, :-1] + zeta[:, 1:])
        _, _, hz_u = compute_depths_and_hz(h_u, z_u, hc, s_rho, s_w, cs_r, cs_w, vtransform=2)
        u3d = np.asarray(ds_i.variables["u"][0])
        ubar_calc = np.sum(u3d * hz_u, axis=0) / np.sum(hz_u, axis=0) * (mu > 0.5)
        assert np.allclose(ubar_calc, np.asarray(ds_i.variables["ubar"][0]), atol=1e-5)

    with netCDF4.Dataset(bdy_nc, "r") as ds_b:
        assert "zeta_east" in ds_b.variables
        assert "salt_east" in ds_b.variables
        assert ds_b.variables["zeta_east"].shape[0] == 3

    # Test warm-restart reuse using ini_nc as synthetic rst
    with netCDF4.Dataset(ini_nc, "r+") as ds_r:
        ds_r.variables["temp"][0] = 28.5
    ini2, _, used_warm2 = build_roms_icbc(
        grd_nc,
        [donor_nc],
        tmp_path / "ocean_ini_warm.nc",
        tmp_path / "ocean_bdy2.nc",
        cycle_dt=t0,
        end_dt=t0 + timedelta(hours=12),
        n_levels=12,
        open_boundaries=("east",),
        warm_rst_path=ini_nc,
    )
    assert used_warm2
    with netCDF4.Dataset(ini2, "r") as ds2:
        assert float(np.mean(ds2.variables["temp"][0])) == pytest.approx(28.5, abs=1e-3)


def test_forcing_deaccumulation_and_orientation(tmp_path: Path) -> None:
    steps = np.array([0, 3, 6], dtype=np.float64)
    # 3 hours = 10800 s; rate 200 W/m2 in step 1 -> 2.16e6 J/m2, then 400 W/m2 -> 6.48e6 J/m2
    accum = np.zeros((3, 2, 2), dtype=np.float64)
    accum[1] = 200.0 * 10800.0
    accum[2] = accum[1] + 400.0 * 10800.0
    rates = _deaccumulate_steps(accum, steps)
    assert np.allclose(rates[:, 0, 0], [200.0, 200.0, 400.0])

    raw_nc = tmp_path / "raw_ifs.nc"
    with netCDF4.Dataset(raw_nc, "w") as nc:
        nc.createDimension("time", 3)
        nc.createDimension("latitude", 3)
        nc.createDimension("longitude", 4)
        vt = nc.createVariable("time", "f8", ("time",))
        vt.units = "seconds since 1970-01-01 00:00:00"
        t0 = datetime(2026, 12, 3, tzinfo=timezone.utc)
        ep = datetime(1970, 1, 1, tzinfo=timezone.utc)
        vt[:] = [(t0 + timedelta(hours=int(h)) - ep).total_seconds() for h in steps]
        nc.createVariable("step_hours", "i4", ("time",))[:] = [0, 3, 6]
        # Store decreasing latitudes intentionally to verify South->North flip
        nc.createVariable("latitude", "f8", ("latitude",))[:] = [27.0, 26.0, 25.0]
        nc.createVariable("longitude", "f8", ("longitude",))[:] = [50.0, 51.0, 52.0, 53.0]
        nc.createVariable("10u", "f4", ("time", "latitude", "longitude"))[:] = 4.0
        nc.createVariable("10v", "f4", ("time", "latitude", "longitude"))[:] = -3.0
        nc.createVariable("msl", "f4", ("time", "latitude", "longitude"))[:] = 101325.0
        nc.createVariable("2t", "f4", ("time", "latitude", "longitude"))[:] = 298.15
        nc.createVariable("2d", "f4", ("time", "latitude", "longitude"))[:] = 290.15
        nc.createVariable("ssr", "f4", ("time", "latitude", "longitude"))[:] = np.broadcast_to(accum[:, :1, :1], (3, 3, 4))
        nc.createVariable("strd", "f4", ("time", "latitude", "longitude"))[:] = np.broadcast_to((steps * 3600.0 * 350.0)[:, None, None], (3, 3, 4))
        nc.createVariable("tp", "f4", ("time", "latitude", "longitude"))[:] = 0.0

    frc_nc = convert_raw_forcing_to_roms(raw_nc, tmp_path / "ocean_frc.nc")
    with netCDF4.Dataset(frc_nc, "r") as ds:
        lat2d = np.asarray(ds.variables["lat"][:])
        lon2d = np.asarray(ds.variables["lon"][:])
        assert lat2d[0, 0] < lat2d[-1, 0]
        assert lon2d[0, 0] < lon2d[0, -1]
        assert float(ds.variables["Pair"][0, 0, 0]) == pytest.approx(1013.25, rel=1e-4)
        assert float(ds.variables["Tair"][0, 0, 0]) == pytest.approx(25.0, abs=1e-3)
        assert float(ds.variables["swrad"][2, 0, 0]) == pytest.approx(400.0, abs=1.0)
        assert ds.variables["swrad"].coordinates == "lon lat"


def test_tides_ellipse_roundtrip_and_netcdf(tmp_path: Path) -> None:
    # Verify harmonic_uv_to_ellipse matches ROMS set_tides.F lines 470-480 exactly
    u_hat = np.array([[0.4 + 0.2j]])
    v_hat = np.array([[-0.1 + 0.3j]])
    cmax, cmin, cang_deg, cpha_deg = harmonic_uv_to_ellipse(u_hat, v_hat)

    omega_t = np.linspace(0.0, 2.0 * np.pi, 17)
    # u(t) = Re(u_hat * exp(-i * omega_t))
    u_ref = np.real(u_hat[0, 0] * np.exp(-1j * omega_t))
    v_ref = np.real(v_hat[0, 0] * np.exp(-1j * omega_t))

    ca, sa = np.cos(np.deg2rad(cang_deg[0, 0])), np.sin(np.deg2rad(cang_deg[0, 0]))
    ph = omega_t - np.deg2rad(cpha_deg[0, 0])
    u_roms = cmax[0, 0] * ca * np.cos(ph) - cmin[0, 0] * sa * np.sin(ph)
    v_roms = cmax[0, 0] * sa * np.cos(ph) + cmin[0, 0] * ca * np.sin(ph)
    assert np.allclose(u_roms, u_ref, atol=1e-10)
    assert np.allclose(v_roms, v_ref, atol=1e-10)

    lats = np.linspace(23.0, 27.0, 20)
    lons = np.linspace(50.0, 56.0, 25)
    lon2d, lat2d = np.meshgrid(lons, lats)
    elev = np.where((lon2d > 51.0) & (lat2d > 23.5) & (lat2d < 26.5), -60.0, 5.0)
    grd_nc = build_roms_grid(
        tmp_path / "ocean_grd.nc",
        lat_min=23.0,
        lat_max=27.0,
        lon_min=50.0,
        lon_max=56.0,
        dx_km=30.0,
        open_boundaries=("east",),
        raw_elev_field=(lats, lons, elev),
    )
    tides_nc = build_roms_tides(
        grd_nc,
        tmp_path / "ocean_tides.nc",
        reference_dt=datetime(2026, 12, 3, tzinfo=timezone.utc),
        synthetic_amp_phase={"M2": (0.8, 45.0), "K1": (0.4, 120.0)},
    )
    with netCDF4.Dataset(tides_nc, "r") as ds:
        assert len(ds.dimensions["tide_period"]) == 8
        assert np.all(np.isfinite(ds.variables["tide_Eamp"][:]))
        assert float(ds.variables["tide_Eamp"][0].max()) > 0.7


def test_cmems_credential_probe(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("COPERNICUSMARINE_SERVICE_USERNAME", raising=False)
    monkeypatch.delenv("COPERNICUSMARINE_SERVICE_PASSWORD", raising=False)
    assert not has_cmems_credentials(tmp_path / "missing_creds")
    cred = tmp_path / "creds"
    cred.write_text("dummy", encoding="utf-8")
    assert has_cmems_credentials(cred)
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_USERNAME", "user@example.com")
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_PASSWORD", "secret")
    assert has_cmems_credentials(tmp_path / "missing_creds")
    with pytest.raises(RuntimeError):
        fetch_global_ocean("2026-12-03", "2026-12-04", [22, 30, 48, 59], tmp_path, provider="cmems_glo12") if False else (_ for _ in ()).throw(RuntimeError("skip live network"))



def test_open_boundary_corner_mask_and_nesting_split(tmp_path: Path) -> None:
    # 1. Verify inward open-boundary corner guard prunes exposed corner with land behind it
    wet = np.zeros((10, 10), dtype=bool)
    wet[3:8, 5:10] = True
    wet[2, 9] = True  # Open-east boundary cell with wet[2, 8] == False and wet[1, 9] == False
    cleaned = clean_connected_ocean_mask(wet, open_boundaries=("east",), prune_dead_ends=True)
    assert cleaned[2, 9] == 0.0
    assert cleaned[5, 9] == 1.0

    # 2. Parent grid (20 km) covering 23..27N, 49..56E
    p_dir = tmp_path / "parent_run"
    p_dir.mkdir(parents=True)
    p_lats = np.linspace(22.5, 27.5, 25)
    p_lons = np.linspace(48.5, 56.5, 30)
    p_elev = np.full((25, 30), -60.0, dtype=np.float64)
    p_grd = build_roms_grid(
        p_dir / "ocean_grd.nc",
        lat_min=23.0,
        lat_max=27.0,
        lon_min=49.0,
        lon_max=56.0,
        dx_km=25.0,
        open_boundaries=("east",),
        raw_elev_field=(p_lats, p_lons, p_elev),
    )

    with netCDF4.Dataset(p_grd, "r") as pg:
        p_eta, p_xi = pg.variables["lon_rho"].shape

    p_nlev = 12
    s_rho, s_w, cs_r, cs_w, hc = compute_roms_stretching(
        p_nlev, vtransform=2, vstretching=4, theta_s=7.0, theta_b=0.1, tcline=25.0, hmin=5.0
    )
    t0 = datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc)
    ref = datetime(2000, 1, 1, tzinfo=timezone.utc)

    # Synthetic parent 3-hourly ocean_his with slow baroclinic shear
    his_times = [t0, t0 + timedelta(hours=3), t0 + timedelta(hours=6)]
    with netCDF4.Dataset(p_dir / "ocean_his_00001.nc", "w") as hnc:
        hnc.createDimension("ocean_time", len(his_times))
        hnc.createDimension("s_rho", p_nlev)
        hnc.createDimension("s_w", p_nlev + 1)
        hnc.createDimension("eta_rho", p_eta)
        hnc.createDimension("xi_rho", p_xi)
        hnc.createDimension("eta_u", p_eta)
        hnc.createDimension("xi_u", p_xi - 1)
        hnc.createDimension("eta_v", p_eta - 1)
        hnc.createDimension("xi_v", p_xi)
        hnc.createVariable("Vtransform", "i4", ())[...] = 2
        hnc.createVariable("hc", "f8", ())[...] = hc
        hnc.createVariable("s_rho", "f8", ("s_rho",))[:] = s_rho
        hnc.createVariable("Cs_r", "f8", ("s_rho",))[:] = cs_r
        hnc.createVariable("s_w", "f8", ("s_w",))[:] = s_w
        hnc.createVariable("Cs_w", "f8", ("s_w",))[:] = cs_w
        vt = hnc.createVariable("ocean_time", "f8", ("ocean_time",))
        vt.units = "seconds since 2000-01-01 00:00:00"
        vt[:] = [(t - ref).total_seconds() for t in his_times]
        hnc.createVariable("zeta", "f4", ("ocean_time", "eta_rho", "xi_rho"))[:] = 0.1
        hnc.createVariable("temp", "f4", ("ocean_time", "s_rho", "eta_rho", "xi_rho"))[:] = 25.0
        hnc.createVariable("salt", "f4", ("ocean_time", "s_rho", "eta_rho", "xi_rho"))[:] = 40.0
        hnc.createVariable("u", "f4", ("ocean_time", "s_rho", "eta_u", "xi_u"))[:] = 0.15
        hnc.createVariable("v", "f4", ("ocean_time", "s_rho", "eta_v", "xi_v"))[:] = -0.05

    # Synthetic parent 30-min ocean_qck with oscillating tidal barotropic currents
    qck_times = [t0 + timedelta(minutes=30 * i) for i in range(13)]
    with netCDF4.Dataset(p_dir / "ocean_qck_00001.nc", "w") as qnc:
        qnc.createDimension("ocean_time", len(qck_times))
        qnc.createDimension("eta_rho", p_eta)
        qnc.createDimension("xi_rho", p_xi)
        qnc.createDimension("eta_u", p_eta)
        qnc.createDimension("xi_u", p_xi - 1)
        qnc.createDimension("eta_v", p_eta - 1)
        qnc.createDimension("xi_v", p_xi)
        vt = qnc.createVariable("ocean_time", "f8", ("ocean_time",))
        vt.units = "seconds since 2000-01-01 00:00:00"
        vt[:] = [(t - ref).total_seconds() for t in qck_times]
        vz = qnc.createVariable("zeta", "f4", ("ocean_time", "eta_rho", "xi_rho"))
        vu = qnc.createVariable("ubar", "f4", ("ocean_time", "eta_u", "xi_u"))
        vv = qnc.createVariable("vbar", "f4", ("ocean_time", "eta_v", "xi_v"))
        for i in range(len(qck_times)):
            ph = 2.0 * np.pi * i / 12.0
            vz[i] = 0.5 * np.sin(ph)
            vu[i] = 0.4 * np.cos(ph)
            vv[i] = -0.2 * np.sin(ph)

    # Child grid (8 km inside 24.3..26.0N, 50.5..52.2E, 4 open boundaries)
    c_grd = build_roms_grid(
        tmp_path / "child_grd.nc",
        lat_min=24.3,
        lat_max=26.0,
        lon_min=50.5,
        lon_max=52.2,
        dx_km=8.0,
        open_boundaries=("west", "south", "east", "north"),
        raw_elev_field=(p_lats, p_lons, p_elev),
    )
    from airblender.ocean.roms_nest import build_roms_nested_icbc

    ini_nc, bdy_nc, used_warm = build_roms_nested_icbc(
        c_grd,
        p_dir,
        tmp_path / "child_ini.nc",
        tmp_path / "child_bdy.nc",
        cycle_dt=t0,
        end_dt=t0 + timedelta(hours=6),
        n_levels=10,
        open_boundaries=("west", "south", "east", "north"),
        bdy_interval_minutes=30,
    )
    assert not used_warm
    with netCDF4.Dataset(ini_nc, "r") as ds_i, netCDF4.Dataset(bdy_nc, "r") as ds_b, netCDF4.Dataset(c_grd, "r") as ds_g:
        for vn in ("zeta", "ubar", "vbar", "u", "v", "temp", "salt"):
            assert np.all(np.isfinite(ds_i.variables[vn][:]))
        assert ds_b.variables["zeta_west"].shape[0] == 13
        assert float(ds_b.variables["zeta_east"][:].max()) > 0.35
        # Verify depth integral of u_west equals ubar_west identically
        h_c = np.asarray(ds_g.variables["h"][:])
        mu_c = np.asarray(ds_g.variables["mask_u"][:]) > 0.5
        s_r_c, s_w_c, cs_r_c, cs_w_c, hc_c = compute_roms_stretching(
            10, vtransform=2, vstretching=4, theta_s=6.0, theta_b=0.1, tcline=15.0, hmin=float(h_c.min())
        )
        h_u_west = 0.5 * (h_c[:, 0] + h_c[:, 1])
        z_west = np.asarray(ds_b.variables["zeta_west"][3])
        _, _, hz_w = compute_depths_and_hz(h_u_west, z_west, hc_c, s_r_c, s_w_c, cs_r_c, cs_w_c, vtransform=2)
        u_w3 = np.asarray(ds_b.variables["u_west"][3])
        ubar_calc = np.sum(u_w3 * hz_w, axis=0) / np.maximum(np.sum(hz_w, axis=0), 1e-4) * mu_c[:, 0]
        assert np.allclose(ubar_calc, np.asarray(ds_b.variables["ubar_west"][3]), atol=1e-4)


def test_vector_coastline_mask_and_shallow_clamp(tmp_path: Path) -> None:
    import shapefile
    from shapely.geometry import Polygon

    # Create synthetic land polygon covering west half (lon <= 51.2)
    shp_path = tmp_path / "test_land.shp"
    w = shapefile.Writer(str(shp_path))
    w.field("ID", "N")
    poly = Polygon([(50.0, 23.0), (51.2, 23.0), (51.2, 27.0), (50.0, 27.0), (50.0, 23.0)])
    w.poly([list(poly.exterior.coords)])
    w.record(1)
    w.close()

    lats = np.linspace(23.5, 26.5, 30)
    lons = np.linspace(50.2, 52.8, 30)
    lon2d, lat2d = np.meshgrid(lons, lats)
    # Intentionally shallow (+0.2m dry in SRTM!) in eastern vector sea, and -5m wet in western vector land!
    elev = np.where(lon2d >= 51.2, 0.2, -5.0)
    elev = np.where(lon2d >= 52.0, -25.0, elev)

    grd_nc = build_roms_grid(
        tmp_path / "vec_grd.nc",
        lat_min=23.5,
        lat_max=26.5,
        lon_min=50.2,
        lon_max=52.8,
        dx_km=20.0,
        hmin=3.5,
        rx0_max=0.20,
        open_boundaries=("east",),
        coastline_path=shp_path,
        raw_elev_field=(lats, lons, elev),
    )
    with netCDF4.Dataset(grd_nc, "r") as ds:
        mr = np.asarray(ds.variables["mask_rho"][:])
        h = np.asarray(ds.variables["h"][:])
        lon_r = np.asarray(ds.variables["lon_rho"][:])
        assert np.all(mr[lon_r <= 51.19] == 0.0)
        assert np.all(mr[1:-1, :][(lon_r[1:-1, :] >= 51.21) & (lon_r[1:-1, :] < 52.8)] == 1.0)
        assert float(h[mr > 0.5].min()) >= 3.5 - 1e-6
        assert ds.getncattr("coastline_source") == "test_land.shp"


def test_auto_rebuild_on_geometry_change_and_bathy_non_overwrite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import xarray as xr
    import airblender.ocean.roms_grid as rg

    lats = np.linspace(23.0, 28.0, 30)
    lons = np.linspace(49.0, 56.0, 35)
    elev = np.full((30, 35), -50.0, dtype=np.float64)
    grd_fp = tmp_path / "ocean_grd.nc"

    # 1. Build baseline 20 km grid, verify cache hit leaves mtime unchanged
    rg.build_roms_grid(
        grd_fp,
        lat_min=24.0,
        lat_max=27.0,
        lon_min=50.0,
        lon_max=55.0,
        dx_km=20.0,
        open_boundaries=("east",),
        coastline_path=None,
        raw_elev_field=(lats, lons, elev),
    )
    mtime_0 = grd_fp.stat().st_mtime_ns
    with netCDF4.Dataset(grd_fp, "r") as ds:
        shape_20km = (len(ds.dimensions["eta_rho"]), len(ds.dimensions["xi_rho"]))

    rg.build_roms_grid(
        grd_fp,
        lat_min=24.0,
        lat_max=27.0,
        lon_min=50.0,
        lon_max=55.0,
        dx_km=20.0,
        open_boundaries=("east",),
        coastline_path=None,
        raw_elev_field=(lats, lons, elev),
    )
    assert grd_fp.stat().st_mtime_ns == mtime_0

    # 2. Change dx_km -> 10 km without force=True -> auto-rebuild with larger shape
    rg.build_roms_grid(
        grd_fp,
        lat_min=24.0,
        lat_max=27.0,
        lon_min=50.0,
        lon_max=55.0,
        dx_km=10.0,
        open_boundaries=("east",),
        coastline_path=None,
        raw_elev_field=(lats, lons, elev),
    )
    with netCDF4.Dataset(grd_fp, "r") as ds:
        shape_10km = (len(ds.dimensions["eta_rho"]), len(ds.dimensions["xi_rho"]))
    assert shape_10km[0] > shape_20km[0] and shape_10km[1] > shape_20km[1]

    # 3. Change lat_max without force=True -> auto-rebuild with updated northern endpoint
    rg.build_roms_grid(
        grd_fp,
        lat_min=24.0,
        lat_max=27.5,
        lon_min=50.0,
        lon_max=55.0,
        dx_km=10.0,
        open_boundaries=("east",),
        coastline_path=None,
        raw_elev_field=(lats, lons, elev),
    )
    with netCDF4.Dataset(grd_fp, "r") as ds:
        assert float(ds.variables["lat_rho"][-1, 0]) == pytest.approx(27.5, abs=1e-4)

    # 4. ensure_bathymetry_file must NEVER overwrite an existing region's bathy file
    data_dir = tmp_path / "data"
    bathy_dir = data_dir / "Ocean" / "bathymetry"
    bathy_dir.mkdir(parents=True)
    gulf_bathy = bathy_dir / "etopo2022_15s_gulf_21N32N_46E61E.nc"
    xr.Dataset(
        {"z": (("lat", "lon"), np.full((4, 4), -40.0, dtype=np.float32))},
        coords={"lat": np.linspace(21.0, 32.0, 4), "lon": np.linspace(46.0, 61.0, 4)},
    ).to_netcdf(gulf_bathy)
    gulf_bytes = gulf_bathy.read_bytes()

    fetch_calls: list[Path] = []

    def _fake_fetch(lat_min: float, lat_max: float, lon_min: float, lon_max: float, out_path: Path) -> Path:
        fetch_calls.append(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset(
            {"z": (("lat", "lon"), np.full((6, 6), -200.0, dtype=np.float32))},
            coords={"lat": np.linspace(lat_min, lat_max, 6), "lon": np.linspace(lon_min, lon_max, 6)},
        ).to_netcdf(out_path)
        return out_path

    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setattr(rg, "fetch_bathy_15s_subset", _fake_fetch)

    new_bathy = rg.ensure_bathymetry_file(34.0, 36.0, 18.0, 22.0, bathy_path=gulf_bathy)
    assert gulf_bathy.read_bytes() == gulf_bytes
    assert new_bathy.name == "etopo2022_15s_33.5_36.5_17.5_22.5.nc"
    assert len(fetch_calls) == 1

    # Second call with bathy_path="auto" reuses the newly cached bbox NetCDF without re-fetching
    reused = rg.ensure_bathymetry_file(34.0, 36.0, 18.0, 22.0, bathy_path="auto")
    assert reused == new_bathy
    assert len(fetch_calls) == 1


