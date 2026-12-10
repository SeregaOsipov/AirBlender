"""Region-agnostic regional ocean modeling helpers for ROMS 4.3 / COAWST v3.9."""
from __future__ import annotations

from airblender.ocean.ocean_fetch import fetch_global_ocean
from airblender.ocean.openoil_coupler import (
    SarSlickSeedSpec,
    SpillReleaseSpec,
    build_openoil_readers,
    run_multispill_openoil_simulation,
    run_openoil_simulation,
)
from airblender.ocean.roms_frc import build_roms_frc
from airblender.ocean.roms_grid import build_roms_grid, compute_rx0
from airblender.ocean.roms_icbc import build_roms_icbc
from airblender.ocean.roms_nest import build_roms_nested_icbc
from airblender.ocean.roms_tides import build_roms_tides
from airblender.ocean.sar_slick_fetch import build_sar_slick_catalog, fetch_cerulean_sar_slicks
from airblender.ocean.vgrid import compute_depths_and_hz, compute_roms_stretching
from airblender.ocean.wave_fetch import compute_surface_stokes_drift, fetch_opendata_wave, probe_opendata_wave

__all__ = [
    "SarSlickSeedSpec",
    "SpillReleaseSpec",
    "build_openoil_readers",
    "build_roms_frc",
    "build_roms_grid",
    "build_roms_icbc",
    "build_roms_nested_icbc",
    "build_roms_tides",
    "build_sar_slick_catalog",
    "compute_depths_and_hz",
    "compute_roms_stretching",
    "compute_rx0",
    "compute_surface_stokes_drift",
    "fetch_cerulean_sar_slicks",
    "fetch_global_ocean",
    "fetch_opendata_wave",
    "probe_opendata_wave",
    "run_multispill_openoil_simulation",
    "run_openoil_simulation",
]
