"""ROMS tidal harmonic forcing (`ocean_tides.nc`) from EOT20 / TPXO NetCDF atlases."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Sequence

import netCDF4
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
import xarray as xr

DEFAULT_EOT20_DIR = Path("/scratch/Data/Ocean/tides/eot20")
R_EARTH_M = 6371008.8
G_GRAV = 9.80665
OMEGA_EARTH = 7.292115e-5

# 8 primary diurnal & semidiurnal constituents matching OTPS / EOT20
TIDAL_CONSTITUENTS: tuple[tuple[str, float], ...] = (
    ("M2", 12.420601202672014),
    ("S2", 12.000000000000000),
    ("N2", 12.658348214571882),
    ("K2", 11.967234788255548),
    ("K1", 23.934469655266863),
    ("O1", 25.819341664385094),
    ("P1", 24.065890161070368),
    ("Q1", 26.868356672318796),
)


def compute_astronomical_nodal(
    constituent: str,
    ref_dt: datetime,
) -> tuple[float, float, float]:
    """
    Compute equilibrium Greenwich argument `V0`, nodal amplitude factor `f`, and
    nodal phase correction `u` (degrees) at `ref_dt` (Schureman 1958 / Foreman 1977).
    """
    if ref_dt.tzinfo is None:
        dt = ref_dt.replace(tzinfo=timezone.utc)
    else:
        dt = ref_dt.astimezone(timezone.utc)

    # Days since J2000.0 (2000-01-01 12:00:00 UTC)
    j2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    d = (dt - j2000).total_seconds() / 86400.0

    # Fundamental astronomical longitudes (degrees)
    s = (218.3164477 + 13.17639648 * d) % 360.0
    h = (280.4664600 + 0.98564736 * d) % 360.0
    p = (83.3532465 + 0.11140352 * d) % 360.0
    n_node = (125.0445222 - 0.05295377 * d) % 360.0

    ut_hours = dt.hour + dt.minute / 60.0 + (dt.second + dt.microsecond * 1e-6) / 3600.0
    tau_sun = (ut_hours * 15.0 + 180.0) % 360.0
    tau = (tau_sun + h - s) % 360.0

    nr = np.deg2rad(n_node)
    sin_n, cos_n, sin_2n, cos_2n = np.sin(nr), np.cos(nr), np.sin(2.0 * nr), np.cos(2.0 * nr)

    name = constituent.upper()
    if name == "M2":
        v0 = 2.0 * tau
        f = 1.0004 - 0.0373 * cos_n + 0.0002 * cos_2n
        u = -2.14 * sin_n
    elif name == "S2":
        v0 = 2.0 * tau_sun
        f = 1.0
        u = 0.0
    elif name == "N2":
        v0 = 2.0 * tau - s + p
        f = 1.0004 - 0.0373 * cos_n + 0.0002 * cos_2n
        u = -2.14 * sin_n
    elif name == "K2":
        v0 = 2.0 * (tau + s)
        f = 1.0241 + 0.2863 * cos_n + 0.0083 * cos_2n - 0.0015 * np.cos(3.0 * nr)
        u = -17.74 * sin_n + 0.68 * sin_2n - 0.04 * np.sin(3.0 * nr)
    elif name == "K1":
        v0 = tau + s - 90.0
        f = 1.0060 + 0.1150 * cos_n - 0.0088 * cos_2n + 0.0006 * np.cos(3.0 * nr)
        u = -8.86 * sin_n + 0.68 * sin_2n - 0.07 * np.sin(3.0 * nr)
    elif name == "O1":
        v0 = tau - s + 90.0
        f = 1.0089 + 0.1871 * cos_n - 0.0147 * cos_2n + 0.0014 * np.cos(3.0 * nr)
        u = 10.80 * sin_n - 1.34 * sin_2n + 0.19 * np.sin(3.0 * nr)
    elif name == "P1":
        v0 = tau_sun - h + 90.0
        f = 1.0
        u = 0.0
    elif name == "Q1":
        v0 = tau - 2.0 * s + p + 90.0
        f = 1.0089 + 0.1871 * cos_n - 0.0147 * cos_2n + 0.0014 * np.cos(3.0 * nr)
        u = 10.80 * sin_n - 1.34 * sin_2n + 0.19 * np.sin(3.0 * nr)
    else:
        raise ValueError(f"Unsupported tidal constituent: {constituent}")

    return float(v0 % 360.0), float(f), float(u)


def harmonic_uv_to_ellipse(
    u_complex: np.ndarray,
    v_complex: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert complex harmonic velocity phasors `(u_hat, v_hat)` where
    `u(t) = Re(u_hat * exp(-i * omega * t)) = |u_hat| * cos(omega * t - phi_u)`
    into ROMS `set_tides.F` tidal ellipse parameters `(Cmax, Cmin, Cangle_deg, Cphase_deg)`.
    """
    # Positive/negative rotary components w_pos, w_neg:
    # w(t) = u + i*v = wp * exp(-i*(omega*t - g)) ... using Foreman rotary decomposition:
    u_r, u_i = np.real(u_complex), np.imag(u_complex)
    v_r, v_i = np.real(v_complex), np.imag(v_complex)

    wp = 0.5 * ((u_r + v_i) + 1j * (u_i - v_r))
    wm = 0.5 * ((u_r - v_i) + 1j * (u_i + v_r))

    # Standard complex amplitudes: u(t) = Re(U_c * exp(-i*wt)) -> u_c = |u|*exp(i*phi)
    # Rotary check at t=0: wp + wm = u_r + i*u_i? Wait:
    # If wp = 0.5*((u_r - v_i) + i*(v_r + u_i)) -> test Re(wp*e^{-iwt} + conj(wm)*e^{iwt})!
    # Wait: let U = u_r + i*u_i so u(t) = u_r*cos(wt) + u_i*sin(wt) = Re(U*e^{-iwt})!
    # And V = v_r + i*v_i so v(t) = v_r*cos(wt) + v_i*sin(wt) = Re(V*e^{-iwt})!
    # In Foreman (1978), U_pos = 0.5 * [(u_r - v_i) + i*(v_r + u_i)]? Let's write in Xu (2002) notation:
    # u = Re(U*e^{-iwt}) -> let Ap = 0.5*((u_r + v_i) + i*(v_r - u_i))?
    # Let's check directly with the two scalar sinusoids:
    # Let ep = atan2(v_r - u_i, u_r + v_i) ... wait, let's check analytically:
    # Double-angle identity for (u_r cos wt + u_i sin wt)^2 + (v_r cos wt + v_i sin wt)^2:
    c1 = 0.5 * (u_r**2 + u_i**2 + v_r**2 + v_i**2)
    a2 = u_r**2 - u_i**2 + v_r**2 - v_i**2
    b2 = 2.0 * (u_r * u_i + v_r * v_i)
    r2 = np.hypot(a2, b2)

    # Time of maximum current: 2*phase_max = atan2(b2, a2)
    phase_rad = 0.5 * np.arctan2(b2, a2)
    cp, sp = np.cos(phase_rad), np.sin(phase_rad)

    # Velocity vector at omega*t = phase_rad:
    um = u_r * cp + u_i * sp
    vm = v_r * cp + v_i * sp
    angle_rad = np.arctan2(vm, um)

    # Canonical inclination in [0, pi)
    flip = angle_rad < 0.0
    angle_rad = np.where(flip, angle_rad + np.pi, angle_rad)
    phase_rad = np.where(flip, phase_rad + np.pi, phase_rad)
    wrap_pi = angle_rad >= np.pi
    angle_rad = np.where(wrap_pi, angle_rad - np.pi, angle_rad)
    phase_rad = np.where(wrap_pi, phase_rad - np.pi, phase_rad)

    # Major axis amplitude sqrt(c1 + 0.5*r2), minor signed by curl (u_r*v_i - u_i*v_r)?
    # Check rotation sense: cross(w(0), dw/dt(0)) = u_r * v_i - u_i * v_r (+CCW -> +Cmin in set_tides.F!)
    cmax = np.sqrt(np.maximum(c1 + 0.5 * r2, 0.0))
    cmin_mag = np.sqrt(np.maximum(c1 - 0.5 * r2, 0.0))
    # Determinant of velocity matrix [u_r, u_i; v_r, v_i]: d = u_r*v_i - u_i*v_r
    # Compare with set_tides.F lines 476-479 at phase=0 and phase=pi/2:
    # at phase=0: U = Cmax*(Cang, Sang); at phase=pi/2: U = Cmin*(-Sang, Cang) -> U x dU/dt = +Cmax*Cmin!
    ccw_det = u_r * v_i - u_i * v_r
    cmin = np.where(ccw_det >= 0.0, cmin_mag, -cmin_mag)

    cangle_deg = np.rad2deg(angle_rad) % 180.0
    cphase_deg = np.rad2deg(phase_rad) % 360.0
    return cmax, cmin, cangle_deg, cphase_deg


def _find_eot20_file(tides_dir: Path, constituent: str) -> Path:
    c_up = constituent.upper()
    c_lo = constituent.lower()
    patterns = (
        f"{c_up}_ocean_eot20.nc",
        f"{c_lo}_ocean_eot20.nc",
        f"{c_up}_EOT20.nc",
        f"{c_lo}_EOT20.nc",
        f"*{c_up}*.nc",
        f"*{c_lo}*.nc",
    )
    for pat in patterns:
        matches = sorted(tides_dir.glob(pat))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not find tidal constituent {constituent} NetCDF in {tides_dir}")


def _load_constituent_complex_eta(
    nc_path: Path,
    lon_rho: np.ndarray,
    lat_rho: np.ndarray,
) -> np.ndarray:
    """Read `(amp, phase)` from an EOT20/TPXO NetCDF and interpolate complex `Z` onto `(lon_rho, lat_rho)`."""
    with xr.open_dataset(nc_path) as ds:
        lat_c = next(k for k in ("lat", "latitude", "ny") if k in ds.coords or k in ds.variables)
        lon_c = next(k for k in ("lon", "longitude", "nx") if k in ds.coords or k in ds.variables)
        amp_v = next(k for k in ("amplitude", "amp", "tide_Eamp", "Ha", "h_a") if k in ds.data_vars)
        pha_v = next(k for k in ("phase", "pha", "tide_Ephase", "Hg", "h_g") if k in ds.data_vars)

        lats = np.asarray(ds[lat_c].values, dtype=np.float64)
        lons = np.asarray(ds[lon_c].values, dtype=np.float64)
        amp_da = ds[amp_v]
        amp_units = str(amp_da.attrs.get("units", "")).strip().lower()
        amp = np.asarray(amp_da.values, dtype=np.float64)
        pha_da = ds[pha_v]
        pha_units = str(pha_da.attrs.get("units", "")).strip().lower()
        pha = np.asarray(pha_da.values, dtype=np.float64)

    # Convert amplitude cm -> m when stored in centimeters (e.g. EOT20)
    if amp_units in ("cm", "centimeter", "centimeters"):
        amp = amp * 0.01
    if "rad" in pha_units:
        pha = np.rad2deg(pha)

    # Crop global EOT20 before flood-fill for speed
    lon_min_t, lon_max_t = float(lon_rho.min()) - 2.0, float(lon_rho.max()) + 2.0
    lat_min_t, lat_max_t = float(lat_rho.min()) - 2.0, float(lat_rho.max()) + 2.0
    if lons.max() > 180.0 and lon_min_t < 0.0:
        tgt_lon = lon_rho % 360.0
        lon_min_t, lon_max_t = float(tgt_lon.min()) - 2.0, float(tgt_lon.max()) + 2.0
    elif lons.min() < 0.0 and float(lon_rho.max()) > 180.0:
        tgt_lon = ((lon_rho + 180.0) % 360.0) - 180.0
        lon_min_t, lon_max_t = float(tgt_lon.min()) - 2.0, float(tgt_lon.max()) + 2.0
    else:
        tgt_lon = lon_rho

    if lats[0] > lats[-1]:
        lats = lats[::-1]
        amp = amp[::-1, :]
        pha = pha[::-1, :]
    if lons[0] > lons[-1]:
        lons = lons[::-1]
        amp = amp[:, ::-1]
        pha = pha[:, ::-1]

    lat_idx = np.where((lats >= lat_min_t) & (lats <= lat_max_t))[0]
    lon_idx = np.where((lons >= lon_min_t) & (lons <= lon_max_t))[0]
    lats_sub = lats[lat_idx]
    lons_sub = lons[lon_idx]
    amp_sub = amp[np.ix_(lat_idx, lon_idx)]
    pha_sub = pha[np.ix_(lat_idx, lon_idx)]

    valid = np.isfinite(amp_sub) & np.isfinite(pha_sub) & (amp_sub >= 0.0) & (amp_sub < 50.0)
    z_re = np.where(valid, amp_sub * np.cos(np.deg2rad(pha_sub)), np.nan)
    z_im = np.where(valid, amp_sub * np.sin(np.deg2rad(pha_sub)), np.nan)

    if not np.all(valid) and np.any(valid):
        _, idx = distance_transform_edt(~valid, return_indices=True)
        z_re = z_re[idx[0], idx[1]]
        z_im = z_im[idx[0], idx[1]]
    elif not np.any(valid):
        z_re = np.zeros_like(amp_sub)
        z_im = np.zeros_like(amp_sub)

    pts = np.column_stack(
        [
            np.clip(lat_rho, lats_sub[0], lats_sub[-1]).ravel(),
            np.clip(tgt_lon, lons_sub[0], lons_sub[-1]).ravel(),
        ]
    )
    re_i = RegularGridInterpolator((lats_sub, lons_sub), z_re, method="linear")(pts).reshape(lat_rho.shape)
    im_i = RegularGridInterpolator((lats_sub, lons_sub), z_im, method="linear")(pts).reshape(lat_rho.shape)
    return re_i + 1j * im_i


def _estimate_barotropic_tidal_currents(
    z_greenwich: np.ndarray,
    period_hours: float,
    pm: np.ndarray,
    pn: np.ndarray,
    f_cor: np.ndarray,
    h: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate linear damped barotropic harmonic currents `(u_east, v_north)` from
    surface elevation harmonic `Z(x, y)`:
      (-i*omega + r) * u - f * v = -g * dZ/dx
      f * u + (-i*omega + r) * v = -g * dZ/dy
    where `r ~ r0 / max(h, 25 m)` bounds shallow coastal inversions cleanly.
    """
    omega = 2.0 * np.pi / (float(period_hours) * 3600.0)
    dx = 1.0 / np.maximum(pm, 1e-6)
    dy = 1.0 / np.maximum(pn, 1e-6)

    dz_dx = np.empty_like(z_greenwich, dtype=np.complex128)
    dz_dy = np.empty_like(z_greenwich, dtype=np.complex128)
    dz_dx[:, 1:-1] = (z_greenwich[:, 2:] - z_greenwich[:, :-2]) / (2.0 * dx[:, 1:-1])
    dz_dx[:, 0] = (z_greenwich[:, 1] - z_greenwich[:, 0]) / dx[:, 0]
    dz_dx[:, -1] = (z_greenwich[:, -1] - z_greenwich[:, -2]) / dx[:, -1]

    dz_dy[1:-1, :] = (z_greenwich[2:, :] - z_greenwich[:-2, :]) / (2.0 * dy[1:-1, :])
    dz_dy[0, :] = (z_greenwich[1, :] - z_greenwich[0, :]) / dy[0, :]
    dz_dy[-1, :] = (z_greenwich[-1, :] - z_greenwich[-2, :]) / dy[-1, :]

    r_damp = np.maximum(1.2e-4, 2.5e-3 / np.maximum(h, 15.0))
    # Using z(t) = Re(Z * exp(-i*w*t)): d/dt -> -i*w
    a = -1j * omega + r_damp
    det = a * a + f_cor * f_cor
    rhs_u = -G_GRAV * dz_dx
    rhs_v = -G_GRAV * dz_dy

    u_hat = (a * rhs_u + f_cor * rhs_v) / det
    v_hat = (-f_cor * rhs_u + a * rhs_v) / det

    # Guard physical upper bound for barotropic constituent ellipse (~1.2 m/s)
    speed = np.hypot(np.abs(u_hat), np.abs(v_hat))
    cap = np.where(speed > 1.2, 1.2 / np.maximum(speed, 1e-8), 1.0)
    return u_hat * cap, v_hat * cap


def build_roms_tides(
    grid_nc: str | Path,
    out_tides_nc: str | Path,
    *,
    reference_dt: str | datetime,
    tides_dir: str | Path | None = None,
    constituents: Sequence[tuple[str, float]] = TIDAL_CONSTITUENTS,
    synthetic_amp_phase: dict[str, tuple[float, float]] | None = None,
) -> Path:
    """
    Generate ROMS `ocean_tides.nc` anchored to `reference_dt` (matching `TIDE_START = DSTART`).

    If `synthetic_amp_phase` is passed (for unit tests), skips external atlas files.
    """
    if isinstance(reference_dt, datetime):
        ref_dt = reference_dt if reference_dt.tzinfo else reference_dt.replace(tzinfo=timezone.utc)
    else:
        ref_dt = datetime.strptime(str(reference_dt)[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)

    with netCDF4.Dataset(grid_nc, "r") as gnc:
        lon_rho = np.asarray(gnc.variables["lon_rho"][:], dtype=np.float64)
        lat_rho = np.asarray(gnc.variables["lat_rho"][:], dtype=np.float64)
        pm = np.asarray(gnc.variables["pm"][:], dtype=np.float64)
        pn = np.asarray(gnc.variables["pn"][:], dtype=np.float64)
        f_cor = np.asarray(gnc.variables["f"][:], dtype=np.float64)
        h = np.asarray(gnc.variables["h"][:], dtype=np.float64)
        mask_rho = np.asarray(gnc.variables["mask_rho"][:], dtype=np.float64)

    atlas_dir = Path(tides_dir) if tides_dir else DEFAULT_EOT20_DIR
    ntc = len(constituents)
    n_eta, n_xi = lon_rho.shape

    periods_h = np.zeros(ntc, dtype=np.float64)
    eamp = np.zeros((ntc, n_eta, n_xi), dtype=np.float64)
    ephase = np.zeros((ntc, n_eta, n_xi), dtype=np.float64)
    cmax = np.zeros((ntc, n_eta, n_xi), dtype=np.float64)
    cmin = np.zeros((ntc, n_eta, n_xi), dtype=np.float64)
    cangle = np.zeros((ntc, n_eta, n_xi), dtype=np.float64)
    cphase = np.zeros((ntc, n_eta, n_xi), dtype=np.float64)

    wet = mask_rho > 0.5
    for idx, (cname, per_h) in enumerate(constituents):
        periods_h[idx] = per_h
        v0, f_nodal, u_nodal = compute_astronomical_nodal(cname, ref_dt)

        if synthetic_amp_phase is not None:
            amp_val, pha_val = synthetic_amp_phase.get(cname, (0.0, 0.0))
            z_g = np.full((n_eta, n_xi), amp_val * np.exp(1j * np.deg2rad(pha_val)), dtype=np.complex128)
        else:
            src_fp = _find_eot20_file(atlas_dir, cname)
            z_g = _load_constituent_complex_eta(src_fp, lon_rho, lat_rho)

        amp_k = np.abs(z_g) * f_nodal
        pha_g_deg = np.rad2deg(np.angle(z_g))
        # ROMS evaluates cos(omega*t - SSH_Tphase) -> SSH_Tphase = (G - (V0 + u)) % 360
        pha_k = (pha_g_deg - (v0 + u_nodal)) % 360.0

        u_hat, v_hat = _estimate_barotropic_tidal_currents(z_g * f_nodal, per_h, pm, pn, f_cor, h)
        cm_k, cn_k, ca_k, cp_g_k = harmonic_uv_to_ellipse(u_hat, v_hat)
        cp_k = (cp_g_k - (v0 + u_nodal)) % 360.0

        eamp[idx] = np.where(wet, np.nan_to_num(amp_k, nan=0.0), 0.0)
        ephase[idx] = np.where(wet, np.nan_to_num(pha_k, nan=0.0), 0.0)
        cmax[idx] = np.where(wet, np.nan_to_num(cm_k, nan=0.0), 0.0)
        cmin[idx] = np.where(wet, np.nan_to_num(cn_k, nan=0.0), 0.0)
        cangle[idx] = np.where(wet, np.nan_to_num(ca_k, nan=0.0), 0.0)
        cphase[idx] = np.where(wet, np.nan_to_num(cp_k, nan=0.0), 0.0)

    out_fp = Path(out_tides_nc)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    tmp_fp = out_fp.with_suffix(f".nc.tmp.{os.getpid()}")

    try:
        with netCDF4.Dataset(tmp_fp, "w", format="NETCDF4") as nc:
            nc.setncattr("type", "ROMS tidal harmonics file (airblender.ocean.roms_tides)")
            nc.setncattr("base_date", ref_dt.strftime("%Y-%m-%d %H:%M:%S UTC"))
            nc.setncattr("components", " ".join(c[0] for c in constituents))
            nc.createDimension("xi_rho", n_xi)
            nc.createDimension("eta_rho", n_eta)
            nc.createDimension("tide_period", ntc)

            vp = nc.createVariable("tide_period", "f8", ("tide_period",))
            vp.units = "hours"
            vp.long_name = "tide angular period"
            vp[:] = periods_h

            specs = [
                ("tide_Eamp", eamp, "meter", "tidal elevation amplitude"),
                ("tide_Ephase", ephase, "degrees", "tidal elevation phase angle"),
                ("tide_Cphase", cphase, "degrees", "tidal current phase angle"),
                ("tide_Cangle", cangle, "degrees", "tidal current inclination angle"),
                ("tide_Cmax", cmax, "meter second-1", "maximum tidal current, ellipse major axis"),
                ("tide_Cmin", cmin, "meter second-1", "minimum tidal current, ellipse minor axis"),
            ]
            for vname, arr, units, lname in specs:
                v = nc.createVariable(vname, "f8", ("tide_period", "eta_rho", "xi_rho"), zlib=True, complevel=1)
                v.units = units
                v.long_name = lname
                v.coordinates = "lon_rho lat_rho"
                v[:] = np.nan_to_num(arr, nan=0.0)
        os.replace(tmp_fp, out_fp)
    finally:
        if tmp_fp.exists():
            try:
                tmp_fp.unlink()
            except OSError:
                pass

    print(f"[OceanTides] Wrote {out_fp} ({ntc} constituents, max Eamp={eamp.max():.2f} m, Cmax={cmax.max():.2f} m/s)")
    return out_fp


def build_arg_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    if parser is None:
        parser = argparse.ArgumentParser(
            prog="airblender prep-roms-tides",
            description="Generate ROMS ocean_tides.nc from EOT20 harmonics.",
        )
    parser.add_argument("--grid", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ref-date", required=True, help="TIDE_START date YYYY-MM-DD")
    parser.add_argument("--tides-dir", default=str(DEFAULT_EOT20_DIR))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    build_roms_tides(
        args.grid,
        args.out,
        reference_dt=args.ref_date,
        tides_dir=args.tides_dir,
    )
