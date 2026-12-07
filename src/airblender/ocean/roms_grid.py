"""Region-agnostic ROMS curvilinear/Mercator grid & connected-basin bathymetry builder."""
from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import shutil
from typing import Sequence
import urllib.request
import zipfile

import netCDF4
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import xarray as xr

R_EARTH_M = 6371008.8
OMEGA_EARTH = 7.292115e-5
DEFAULT_PACIOOS_SRTM30_URL = (
    "https://pae-paha.pacioos.hawaii.edu/erddap/griddap/srtm30plus_v11_bathy.nc"
)
DEFAULT_ETOPO2022_15S_OPENDAP_TPL = (
    "https://www.ngdc.noaa.gov/thredds/dodsC/global/ETOPO2022/15s/15s_surface_elev_netcdf/"
    "ETOPO_2022_v1_15s_{ns}{lat_top:02d}{ew}{lon_left:03d}_surface.nc"
)
DEFAULT_IFREMER_GEBCO15S_URL = "https://erddap.ifremer.fr/erddap/griddap/gebco2021.nc"
DEFAULT_ME_BATHY_PATH = Path("/scratch/Data/Ocean/bathymetry/srtm30plus_me_10N35N_31E65E.nc")
DEFAULT_GULF_15S_BATHY_PATH = Path("/scratch/Data/Ocean/bathymetry/etopo2022_15s_gulf_21N32N_46E61E.nc")
DEFAULT_GSHHG_ZIP_URL = "http://www.soest.hawaii.edu/pwessel/gshhg/gshhg-shp-2.3.7.zip"
DEFAULT_GSHHS_F_SHP = Path("/scratch/Data/Ocean/coastlines/gshhg/GSHHS_shp/f/GSHHS_f_L1.shp")


def compute_rx0(h: np.ndarray, mask_rho: np.ndarray) -> float:
    """Compute Beckmann & Haidvogel (1993) bathymetry slope parameter `rx0` over wet faces."""
    h_arr = np.asarray(h, dtype=np.float64)
    mask = np.asarray(mask_rho, dtype=np.float64) > 0.5
    max_r = 0.0

    wet_u = mask[:, :-1] & mask[:, 1:]
    if np.any(wet_u):
        h1, h2 = h_arr[:, :-1][wet_u], h_arr[:, 1:][wet_u]
        ru = np.max(np.abs(h2 - h1) / np.maximum(h1 + h2, 1e-6))
        max_r = max(max_r, float(ru))

    wet_v = mask[:-1, :] & mask[1:, :]
    if np.any(wet_v):
        h1, h2 = h_arr[:-1, :][wet_v], h_arr[1:, :][wet_v]
        rv = np.max(np.abs(h2 - h1) / np.maximum(h1 + h2, 1e-6))
        max_r = max(max_r, float(rv))

    return max_r


def smooth_bathymetry_rx0(
    h: np.ndarray,
    mask_rho: np.ndarray,
    *,
    rx0_max: float = 0.22,
    hmin: float = 5.0,
    hmax: float = 5000.0,
    max_iters: int = 400,
) -> np.ndarray:
    """Iteratively smooth wet-cell bathymetry `h` until `compute_rx0(h, mask_rho) <= rx0_max`."""
    out = np.clip(np.asarray(h, dtype=np.float64).copy(), hmin, hmax)
    mask = np.asarray(mask_rho, dtype=np.float64) > 0.5
    if not np.any(mask):
        return out

    wet_u = mask[:, :-1] & mask[:, 1:]
    wet_v = mask[:-1, :] & mask[1:, :]
    r_target = max(0.02, float(rx0_max) * 0.96)
    alpha = (1.0 + r_target) / (1.0 - r_target)

    for _ in range(max_iters):
        cur_rx0 = compute_rx0(out, mask)
        if cur_rx0 <= rx0_max:
            break

        # Jacobi-style symmetric log-space / multiplicative clamping on xi & eta wet faces
        accum = np.zeros_like(out)
        counts = np.zeros_like(out)

        if np.any(wet_u):
            h_l = out[:, :-1]
            h_r = out[:, 1:]
            bad_lr = wet_u & (h_l > alpha * h_r)
            bad_rl = wet_u & (h_r > alpha * h_l)
            # Symmetric adjustment toward allowed slope ratio
            if np.any(bad_lr):
                target_l = np.maximum(hmin, 0.5 * (h_l + alpha * h_r))
                target_r = np.maximum(hmin, target_l / alpha)
                accum[:, :-1] += np.where(bad_lr, target_l, 0.0)
                accum[:, 1:] += np.where(bad_lr, target_r, 0.0)
                counts[:, :-1] += np.where(bad_lr, 1.0, 0.0)
                counts[:, 1:] += np.where(bad_lr, 1.0, 0.0)
            if np.any(bad_rl):
                target_r = np.maximum(hmin, 0.5 * (h_r + alpha * h_l))
                target_l = np.maximum(hmin, target_r / alpha)
                accum[:, :-1] += np.where(bad_rl, target_l, 0.0)
                accum[:, 1:] += np.where(bad_rl, target_r, 0.0)
                counts[:, :-1] += np.where(bad_rl, 1.0, 0.0)
                counts[:, 1:] += np.where(bad_rl, 1.0, 0.0)

        if np.any(wet_v):
            h_b = out[:-1, :]
            h_t = out[1:, :]
            bad_bt = wet_v & (h_b > alpha * h_t)
            bad_tb = wet_v & (h_t > alpha * h_b)
            if np.any(bad_bt):
                target_b = np.maximum(hmin, 0.5 * (h_b + alpha * h_t))
                target_t = np.maximum(hmin, target_b / alpha)
                accum[:-1, :] += np.where(bad_bt, target_b, 0.0)
                accum[1:, :] += np.where(bad_bt, target_t, 0.0)
                counts[:-1, :] += np.where(bad_bt, 1.0, 0.0)
                counts[1:, :] += np.where(bad_bt, 1.0, 0.0)
            if np.any(bad_tb):
                target_t = np.maximum(hmin, 0.5 * (h_t + alpha * h_b))
                target_b = np.maximum(hmin, target_t / alpha)
                accum[:-1, :] += np.where(bad_tb, target_b, 0.0)
                accum[1:, :] += np.where(bad_tb, target_t, 0.0)
                counts[:-1, :] += np.where(bad_tb, 1.0, 0.0)
                counts[1:, :] += np.where(bad_tb, 1.0, 0.0)

        upd = counts > 0
        if not np.any(upd):
            break
        out[upd] = np.clip(accum[upd] / counts[upd], hmin, hmax)

    out[~mask] = hmin
    return out


def clean_connected_ocean_mask(
    wet_mask: np.ndarray,
    open_boundaries: Sequence[str] = ("east",),
    *,
    prune_dead_ends: bool = True,
) -> np.ndarray:
    """
    Keep only 4-connected ocean cells reachable from `open_boundaries` and
    optionally prune 1-cell coastal dead-end pockets that cause EMINUSP salinity blowups.
    """
    wet = np.asarray(wet_mask, dtype=bool).copy()
    ny, nx = wet.shape
    sides = {str(s).strip().lower() for s in open_boundaries}
    if not sides:
        raise ValueError("open_boundaries must contain at least one of west/east/south/north")

    # Enforce closed wall mask perimeter on closed domain edges
    if "west" not in sides:
        wet[:, 0] = False
    if "east" not in sides:
        wet[:, -1] = False
    if "south" not in sides:
        wet[0, :] = False
    if "north" not in sides:
        wet[-1, :] = False

    def _bfs_from_open(mask_in: np.ndarray) -> np.ndarray:
        reached = np.zeros_like(mask_in, dtype=bool)
        q: deque[tuple[int, int]] = deque()
        if "west" in sides:
            for j in np.where(mask_in[:, 0])[0]:
                reached[j, 0] = True
                q.append((int(j), 0))
        if "east" in sides:
            for j in np.where(mask_in[:, nx - 1])[0]:
                if not reached[j, nx - 1]:
                    reached[j, nx - 1] = True
                    q.append((int(j), nx - 1))
        if "south" in sides:
            for i in np.where(mask_in[0, :])[0]:
                if not reached[0, i]:
                    reached[0, i] = True
                    q.append((0, int(i)))
        if "north" in sides:
            for i in np.where(mask_in[ny - 1, :])[0]:
                if not reached[ny - 1, i]:
                    reached[ny - 1, i] = True
                    q.append((ny - 1, int(i)))

        while q:
            j, i = q.popleft()
            if j > 0 and mask_in[j - 1, i] and not reached[j - 1, i]:
                reached[j - 1, i] = True
                q.append((j - 1, i))
            if j + 1 < ny and mask_in[j + 1, i] and not reached[j + 1, i]:
                reached[j + 1, i] = True
                q.append((j + 1, i))
            if i > 0 and mask_in[j, i - 1] and not reached[j, i - 1]:
                reached[j, i - 1] = True
                q.append((j, i - 1))
            if i + 1 < nx and mask_in[j, i + 1] and not reached[j, i + 1]:
                reached[j, i + 1] = True
                q.append((j, i + 1))
        return reached

    wet = _bfs_from_open(wet)
    if prune_dead_ends and np.any(wet):
        # Iteratively fill interior 1-cell narrow pockets (only 1 wet neighbor)
        open_edge = np.zeros_like(wet, dtype=bool)
        if "west" in sides:
            open_edge[:, 0] = True
        if "east" in sides:
            open_edge[:, -1] = True
        if "south" in sides:
            open_edge[0, :] = True
        if "north" in sides:
            open_edge[-1, :] = True

        for _ in range(10):
            # Prune open-boundary edge cells whose inward normal neighbor is land
            if "west" in sides and nx > 1:
                wet[:, 0] &= wet[:, 1]
            if "east" in sides and nx > 1:
                wet[:, -1] &= wet[:, -2]
            if "south" in sides and ny > 1:
                wet[0, :] &= wet[1, :]
            if "north" in sides and ny > 1:
                wet[-1, :] &= wet[-2, :]

            n_nbr = np.zeros(wet.shape, dtype=np.int32)
            n_nbr[1:, :] += wet[:-1, :]
            n_nbr[:-1, :] += wet[1:, :]
            n_nbr[:, 1:] += wet[:, :-1]
            n_nbr[:, :-1] += wet[:, 1:]
            dead = wet & (n_nbr <= 1) & (~open_edge)
            if not np.any(dead):
                break
            wet[dead] = False
        wet = _bfs_from_open(wet)

    return wet.astype(np.float64)


def _etopo2022_15s_tile_urls(lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> list[str]:
    """Return overlapping 15x15 deg NOAA ETOPO 2022 15-arcsec OPeNDAP tile URLs for bbox."""
    import math

    # Each tile spans [lat_top - 15, lat_top] x [lon_left, lon_left + 15]
    t0 = int(math.ceil((float(lat_min) + 1e-6) / 15.0)) * 15
    t1 = int(math.ceil((float(lat_max) - 1e-6) / 15.0)) * 15
    l0 = int(math.floor(float(lon_min) / 15.0)) * 15
    l1 = int(math.floor((float(lon_max) - 1e-6) / 15.0)) * 15
    urls: list[str] = []
    for lat_top in range(max(-75, t0), min(90, t1) + 1, 15):
        ns = "N" if lat_top >= 0 else "S"
        for lon_left in range(max(-180, l0), min(165, l1) + 1, 15):
            ew = "E" if lon_left >= 0 else "W"
            urls.append(
                DEFAULT_ETOPO2022_15S_OPENDAP_TPL.format(
                    ns=ns,
                    lat_top=abs(lat_top),
                    ew=ew,
                    lon_left=abs(lon_left),
                )
            )
    return urls


def fetch_bathy_15s_subset(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    out_path: Path,
) -> Path:
    """Fetch 15-arcsecond (`~450 m`) bathymetry subset (NOAA NCEI ETOPO 2022 OPeNDAP -> Ifremer GEBCO ERDDAP)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fp = out_path.with_suffix(f".nc.tmp.{os.getpid()}")

    try:
        urls = _etopo2022_15s_tile_urls(lat_min, lat_max, lon_min, lon_max)
        print(f"[OceanGrid] Fetching NOAA ETOPO 2022 15\" OPeNDAP ({len(urls)} tile(s)) -> {out_path.name}")
        slices = []
        for u in urls:
            with xr.open_dataset(u) as ds:
                sub = ds["z"].sel(lat=slice(float(lat_min), float(lat_max)), lon=slice(float(lon_min), float(lon_max))).load()
                if sub.size > 0:
                    slices.append(sub)
        if not slices:
            raise RuntimeError("Empty ETOPO 2022 OPeNDAP tile selection")
        merged = slices[0] if len(slices) == 1 else xr.combine_by_coords(slices, combine_attrs="drop")["z"]
        sub_lats = np.asarray(merged["lat"].values, dtype=np.float64)
        sub_lons = np.asarray(merged["lon"].values, dtype=np.float64)
        sub_elev = np.asarray(merged.values, dtype=np.float32)

        with netCDF4.Dataset(tmp_fp, "w", format="NETCDF4") as nc:
            nc.setncattr("title", "NOAA ETOPO 2022 v1 15-arcsecond elevation subset")
            nc.setncattr("source", "https://www.ngdc.noaa.gov/thredds/catalog/global/ETOPO2022/15s/")
            nc.createDimension("latitude", len(sub_lats))
            nc.createDimension("longitude", len(sub_lons))
            vlat = nc.createVariable("latitude", "f8", ("latitude",))
            vlat.units = "degrees_north"
            vlat[:] = sub_lats
            vlon = nc.createVariable("longitude", "f8", ("longitude",))
            vlon.units = "degrees_east"
            vlon[:] = sub_lons
            ve = nc.createVariable("elev", "f4", ("latitude", "longitude"), fill_value=np.float32(np.nan), zlib=True, complevel=1)
            ve.units = "meters"
            ve.positive = "up"
            ve[:] = sub_elev
        os.replace(tmp_fp, out_path)
        return out_path
    except Exception as exc:
        if tmp_fp.exists():
            tmp_fp.unlink()
        print(f"[OceanGrid] ETOPO 2022 OPeNDAP failed ({exc}); trying Ifremer GEBCO 15\" ERDDAP...")

    url = (
        f"{DEFAULT_IFREMER_GEBCO15S_URL}"
        f"?elevation[({float(lat_min):.4f}):({float(lat_max):.4f})][({float(lon_min):.4f}):({float(lon_max):.4f})]"
    )
    print(f"[OceanGrid] Fetching GEBCO 15\" ERDDAP -> {out_path.name}")
    req = urllib.request.Request(url, headers={"User-Agent": "airblender-ocean/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_fp, "wb") as fout:
            shutil.copyfileobj(resp, fout, length=1024 * 1024)
        os.replace(tmp_fp, out_path)
    finally:
        if tmp_fp.exists():
            try:
                tmp_fp.unlink()
            except OSError:
                pass
    return out_path


def _bathy_covers_bbox(cand: Path, lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> bool:
    if not (cand.is_file() and cand.stat().st_size > 0):
        return False
    try:
        with xr.open_dataset(cand) as ds:
            lat_c = "latitude" if "latitude" in ds.coords else "lat"
            lon_c = "longitude" if "longitude" in ds.coords else "lon"
            lats = np.asarray(ds[lat_c].values, dtype=np.float64)
            lons = np.asarray(ds[lon_c].values, dtype=np.float64)
            return bool(
                lats.min() <= lat_min + 0.05
                and lats.max() >= lat_max - 0.05
                and lons.min() <= lon_min + 0.05
                and lons.max() >= lon_max - 0.05
            )
    except Exception:
        return False


def ensure_bathymetry_file(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    bathy_path: str | Path | None = None,
) -> Path:
    """Return local bathymetry NetCDF covering `[lat_min..lat_max, lon_min..lon_max]` (preferring 15\" ETOPO2022/GEBCO)."""
    data_dir = Path(os.environ.get("DATA_DIR", "/scratch/Data"))
    bathy_dir = data_dir / "Ocean" / "bathymetry"

    if bathy_path is not None and str(bathy_path).strip().lower() in ("", "auto", "none", "false"):
        bathy_path = None

    explicit_new_target: Path | None = None
    if bathy_path is not None:
        bp = Path(bathy_path)
        if _bathy_covers_bbox(bp, lat_min, lat_max, lon_min, lon_max):
            return bp
        if bp.is_file():
            # Protect an existing bathymetry archive for another region (e.g. copied YAML template)
            print(f"[OceanGrid] Note: {bp} exists for a different bbox; using regional bbox-keyed cache instead.")
        else:
            explicit_new_target = bp

    cached_15s: list[Path] = []
    if bathy_dir.is_dir():
        cached_15s.extend(sorted(bathy_dir.glob("etopo2022_15s_*.nc")))
    cached_15s.append(DEFAULT_GULF_15S_BATHY_PATH)
    for cand in cached_15s:
        if _bathy_covers_bbox(cand, lat_min, lat_max, lon_min, lon_max):
            return cand

    pad = 0.5
    la0 = max(-89.9, float(lat_min) - pad)
    la1 = min(89.9, float(lat_max) + pad)
    lo0 = float(lon_min) - pad
    lo1 = float(lon_max) + pad

    bname = str(explicit_new_target).lower() if explicit_new_target is not None else ""
    prefer_15s = (explicit_new_target is None) or any(k in bname for k in ("15s", "etopo", "gebco", "srtm15"))
    target_15 = (
        explicit_new_target
        if (explicit_new_target is not None and any(k in bname for k in ("15s", "etopo", "gebco", "srtm15")))
        else bathy_dir / f"etopo2022_15s_{la0:.1f}_{la1:.1f}_{lo0:.1f}_{lo1:.1f}.nc"
    )
    if prefer_15s:
        try:
            return fetch_bathy_15s_subset(la0, la1, lo0, lo1, target_15)
        except Exception as exc:
            print(f"[OceanGrid] Warning: 15\" bathymetry fetch failed ({exc}); falling back to SRTM30+.")

    cached_30s: list[Path] = []
    if bathy_dir.is_dir():
        cached_30s.extend(sorted(bathy_dir.glob("srtm30plus_*.nc")))
    cached_30s.append(DEFAULT_ME_BATHY_PATH)
    for cand in cached_30s:
        if _bathy_covers_bbox(cand, lat_min, lat_max, lon_min, lon_max):
            return cand

    bathy_dir.mkdir(parents=True, exist_ok=True)
    target = (
        explicit_new_target
        if explicit_new_target is not None
        else bathy_dir / f"srtm30plus_{la0:.1f}_{la1:.1f}_{lo0:.1f}_{lo1:.1f}.nc"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"{DEFAULT_PACIOOS_SRTM30_URL}?elev[({la0:.3f}):({la1:.3f})][({lo0:.3f}):({lo1:.3f})]"
    print(f"[OceanGrid] Downloading regional bathymetry from PacIOOS ERDDAP -> {target}")
    tmp_fp = target.with_suffix(f".nc.tmp.{os.getpid()}")
    with urllib.request.urlopen(url, timeout=180) as resp, open(tmp_fp, "wb") as fout:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fout.write(chunk)
    os.replace(tmp_fp, target)
    return target


def ensure_coastline_shapefile(coastline_path: str | Path | None = "auto") -> Path | None:
    """Resolve full-resolution vector land shapefile (`GSHHS_f_L1.shp`), downloading once if missing."""
    if coastline_path is None or str(coastline_path).strip().lower() in ("none", "false", "off", "0"):
        return None
    data_dir = Path(os.environ.get("DATA_DIR", "/scratch/Data"))
    candidates: list[Path] = []
    if str(coastline_path).strip().lower() != "auto":
        candidates.append(Path(coastline_path))
    candidates.extend([
        data_dir / "Ocean" / "coastlines" / "gshhg" / "GSHHS_shp" / "f" / "GSHHS_f_L1.shp",
        DEFAULT_GSHHS_F_SHP,
    ])
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            return cand

    # Attempt one-time download & extraction of GSHHS full+high land polygons
    gshhg_dir = data_dir / "Ocean" / "coastlines" / "gshhg"
    gshhg_dir.mkdir(parents=True, exist_ok=True)
    zip_fp = gshhg_dir / f"gshhg-shp-2.3.7.zip.tmp.{os.getpid()}"
    try:
        print(f"[OceanGrid] Downloading GSHHG full-resolution coastline -> {gshhg_dir}")
        req = urllib.request.Request(DEFAULT_GSHHG_ZIP_URL, headers={"User-Agent": "airblender-ocean/1.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(zip_fp, "wb") as fout:
            shutil.copyfileobj(resp, fout, length=1024 * 1024)
        with zipfile.ZipFile(zip_fp, "r") as zf:
            members = [m for m in zf.namelist() if m.startswith(("GSHHS_shp/f/GSHHS_f_L1.", "GSHHS_shp/h/GSHHS_h_L1."))]
            for m in members:
                zf.extract(m, path=gshhg_dir)
    except Exception as exc:
        print(f"[OceanGrid] Warning: GSHHG download failed ({exc}); falling back if Natural Earth exists.")
    finally:
        if zip_fp.exists():
            zip_fp.unlink()

    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            return cand

    ne_fallback = Path.home() / ".local" / "share" / "cartopy" / "shapefiles" / "natural_earth" / "physical" / "ne_50m_land.shp"
    return ne_fallback if ne_fallback.is_file() else None


def compute_vector_ocean_mask(
    lon_rho: np.ndarray,
    lat_rho: np.ndarray,
    coastline_shp: str | Path,
) -> np.ndarray:
    """Compute boolean ocean mask (`True` = sea) using vector land polygons overlapping the grid bbox."""
    import cartopy.io.shapereader as shpreader
    import shapely
    from shapely.geometry import box
    from shapely.ops import unary_union

    bbox_geom = box(
        float(np.min(lon_rho)) - 0.1,
        float(np.min(lat_rho)) - 0.1,
        float(np.max(lon_rho)) + 0.1,
        float(np.max(lat_rho)) + 0.1,
    )
    land_parts = []
    for geom in shpreader.Reader(str(coastline_shp)).geometries():
        if geom.is_empty:
            continue
        if geom.intersects(bbox_geom):
            clipped = geom.intersection(bbox_geom)
            if not clipped.is_empty:
                land_parts.append(clipped)

    if not land_parts:
        return np.ones(lon_rho.shape, dtype=bool)

    land_union = unary_union(land_parts)
    shapely.prepare(land_union)
    is_land = shapely.contains_xy(land_union, lon_rho, lat_rho)
    return ~np.asarray(is_land, dtype=bool)


def _interp_bathymetry(
    bathy_path: Path,
    lon_rho: np.ndarray,
    lat_rho: np.ndarray,
    *,
    land_elev_threshold: float = -1.0,
) -> tuple[np.ndarray, np.ndarray]:
    with xr.open_dataset(bathy_path) as ds:
        lat_c = "latitude" if "latitude" in ds.coords else "lat"
        lon_c = "longitude" if "longitude" in ds.coords else "lon"
        var_name = next(
            v for v in ("elev", "elevation", "z", "bathymetry", "topo") if v in ds.data_vars
        )
        sub = ds[var_name].sel(
            {
                lat_c: slice(float(lat_rho.min()) - 0.2, float(lat_rho.max()) + 0.2),
                lon_c: slice(float(lon_rho.min()) - 0.2, float(lon_rho.max()) + 0.2),
            }
        )
        lats = np.asarray(sub[lat_c].values, dtype=np.float64)
        lons = np.asarray(sub[lon_c].values, dtype=np.float64)
        elev = np.asarray(sub.values, dtype=np.float64)

    if lats[0] > lats[-1]:
        lats = lats[::-1]
        elev = elev[::-1, :]
    if lons[0] > lons[-1]:
        lons = lons[::-1]
        elev = elev[:, ::-1]

    # Note: SRTM30+ bathymetry datasets encode land as NaN; land DEMs use elev >= 0
    raw_wet = np.where(np.isfinite(elev) & (elev < land_elev_threshold), 1.0, 0.0)
    raw_depth = np.where(np.isfinite(elev) & (elev < 0.0), -elev, 0.0)

    pts = np.column_stack(
        [
            np.clip(lat_rho, lats[0], lats[-1]).ravel(),
            np.clip(lon_rho, lons[0], lons[-1]).ravel(),
        ]
    )
    wet_interp = RegularGridInterpolator(
        (lats, lons), raw_wet, method="linear", bounds_error=False, fill_value=0.0
    )(pts).reshape(lat_rho.shape)
    depth_interp = RegularGridInterpolator(
        (lats, lons), raw_depth, method="linear", bounds_error=False, fill_value=0.0
    )(pts).reshape(lat_rho.shape)
    return wet_interp >= 0.5, depth_interp


def _cached_grid_matches(
    grid_fp: Path,
    *,
    n_eta_rho: int,
    n_xi_rho: int,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    tol_deg: float = 5e-3,
) -> bool:
    """Return True if an existing `ocean_grd.nc` matches the requested shape and bounds."""
    if not (grid_fp.is_file() and grid_fp.stat().st_size > 0):
        return False
    try:
        with netCDF4.Dataset(grid_fp, "r") as ds:
            if len(ds.dimensions["eta_rho"]) != n_eta_rho or len(ds.dimensions["xi_rho"]) != n_xi_rho:
                return False
            lat_r = ds.variables["lat_rho"]
            lon_r = ds.variables["lon_rho"]
            return (
                abs(float(lat_r[0, 0]) - float(lat_min)) <= tol_deg
                and abs(float(lat_r[-1, 0]) - float(lat_max)) <= tol_deg
                and abs(float(lon_r[0, 0]) - float(lon_min)) <= tol_deg
                and abs(float(lon_r[0, -1]) - float(lon_max)) <= tol_deg
            )
    except Exception:
        return False


def build_roms_grid(
    out_path: str | Path,
    *,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    dx_km: float = 2.0,
    hmin: float = 5.0,
    hmax: float = 3400.0,
    rx0_max: float = 0.22,
    open_boundaries: Sequence[str] = ("east",),
    bathy_path: str | Path | None = None,
    coastline_path: str | Path | None = "auto",
    raw_elev_field: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    land_elev_threshold: float = -1.0,
    force: bool = False,
) -> Path:
    """
    Generate an isotropic spherical Mercator `ocean_grd.nc` for any bounding box on Earth.

    `raw_elev_field`, if passed `(lats_1d, lons_1d, elev_2d)`, bypasses file lookup (for tests).
    """
    out_fp = Path(out_path)
    lat_mid = 0.5 * (float(lat_min) + float(lat_max))
    dx_m = float(dx_km) * 1000.0
    dlon_rad = dx_m / (R_EARTH_M * np.cos(np.deg2rad(lat_mid)))
    dlon_deg = float(np.rad2deg(dlon_rad))

    # Mercator coordinate y_merc = ln(tan(pi/4 + phi/2)) -> exact endpoints within [lon_min..lon_max, lat_min..lat_max]
    y0 = np.log(np.tan(np.pi / 4.0 + np.deg2rad(lat_min) / 2.0))
    y1 = np.log(np.tan(np.pi / 4.0 + np.deg2rad(lat_max) / 2.0))
    n_xi_rho = max(int(round((float(lon_max) - float(lon_min)) / dlon_deg)) + 1, 12)
    n_eta_rho = max(int(round((y1 - y0) / dlon_rad)) + 1, 12)

    if not force:
        if _cached_grid_matches(
            out_fp,
            n_eta_rho=n_eta_rho,
            n_xi_rho=n_xi_rho,
            lat_min=float(lat_min),
            lat_max=float(lat_max),
            lon_min=float(lon_min),
            lon_max=float(lon_max),
        ):
            return out_fp
        if out_fp.is_file() and out_fp.stat().st_size > 0:
            print(
                f"[OceanGrid] Cached grid {out_fp} geometry differs from requested spec "
                f"({n_eta_rho}x{n_xi_rho}, [{lat_min}..{lat_max}, {lon_min}..{lon_max}]); rebuilding..."
            )

    lon_1d_rho = np.linspace(float(lon_min), float(lon_max), n_xi_rho, dtype=np.float64)
    dlon_deg = float(lon_1d_rho[1] - lon_1d_rho[0])
    dlon_rad = float(np.deg2rad(dlon_deg))
    lon_1d_psi = 0.5 * (lon_1d_rho[:-1] + lon_1d_rho[1:])

    y_1d_rho = np.linspace(y0, y1, n_eta_rho, dtype=np.float64)
    dy_merc = float(y_1d_rho[1] - y_1d_rho[0])
    y_1d_psi = 0.5 * (y_1d_rho[:-1] + y_1d_rho[1:])
    lat_1d_rho = np.rad2deg(2.0 * np.arctan(np.exp(y_1d_rho)) - np.pi / 2.0)
    lat_1d_psi = np.rad2deg(2.0 * np.arctan(np.exp(y_1d_psi)) - np.pi / 2.0)

    lon_rho, lat_rho = np.meshgrid(lon_1d_rho, lat_1d_rho)
    lon_u, lat_u = np.meshgrid(lon_1d_psi, lat_1d_rho)
    lon_v, lat_v = np.meshgrid(lon_1d_rho, lat_1d_psi)
    lon_psi, lat_psi = np.meshgrid(lon_1d_psi, lat_1d_psi)

    # Spherical Mercator grid metrics
    cos_lat_rho = np.cos(np.deg2rad(lat_rho))
    dx_rho = R_EARTH_M * cos_lat_rho * dlon_rad
    dy_rho = R_EARTH_M * cos_lat_rho * dy_merc
    pm = 1.0 / dx_rho
    pn = 1.0 / dy_rho

    dndx = np.zeros_like(pm)
    dmde = np.zeros_like(pn)
    inv_pn = 1.0 / pn
    inv_pm = 1.0 / pm
    dndx[:, 1:-1] = 0.5 * (inv_pn[:, 2:] - inv_pn[:, :-2])
    dmde[1:-1, :] = 0.5 * (inv_pm[2:, :] - inv_pm[:-2, :])

    f_cor = 2.0 * OMEGA_EARTH * np.sin(np.deg2rad(lat_rho))
    angle = np.zeros_like(lat_rho)

    x_rho = R_EARTH_M * np.cos(np.deg2rad(lat_mid)) * np.deg2rad(lon_rho - float(lon_min))
    y_rho_m = R_EARTH_M * np.cos(np.deg2rad(lat_mid)) * (np.log(np.tan(np.pi / 4.0 + np.deg2rad(lat_rho) / 2.0)) - y0)
    x_u = 0.5 * (x_rho[:, :-1] + x_rho[:, 1:])
    y_u = 0.5 * (y_rho_m[:, :-1] + y_rho_m[:, 1:])
    x_v = 0.5 * (x_rho[:-1, :] + x_rho[1:, :])
    y_v = 0.5 * (y_rho_m[:-1, :] + y_rho_m[1:, :])
    x_psi = 0.25 * (x_rho[:-1, :-1] + x_rho[:-1, 1:] + x_rho[1:, :-1] + x_rho[1:, 1:])
    y_psi = 0.25 * (y_rho_m[:-1, :-1] + y_rho_m[:-1, 1:] + y_rho_m[1:, :-1] + y_rho_m[1:, 1:])
    xl = float(x_rho[:, -1].mean() - x_rho[:, 0].mean())
    el = float(y_rho_m[-1, :].mean() - y_rho_m[0, :].mean())

    bathy_src_label = "raw_elev_field"
    coast_src_label = "bathymetry_threshold"
    if raw_elev_field is not None:
        lats_src, lons_src, elev_src = [np.asarray(a, dtype=np.float64) for a in raw_elev_field]
        if lats_src[0] > lats_src[-1]:
            lats_src = lats_src[::-1]
            elev_src = elev_src[::-1, :]
        if lons_src[0] > lons_src[-1]:
            lons_src = lons_src[::-1]
            elev_src = elev_src[:, ::-1]
        raw_wet = np.where(np.isfinite(elev_src) & (elev_src < land_elev_threshold), 1.0, 0.0)
        raw_depth = np.where(np.isfinite(elev_src) & (elev_src < 0.0), -elev_src, 0.0)
        pts = np.column_stack(
            [
                np.clip(lat_rho, lats_src[0], lats_src[-1]).ravel(),
                np.clip(lon_rho, lons_src[0], lons_src[-1]).ravel(),
            ]
        )
        wet0 = (
            RegularGridInterpolator((lats_src, lons_src), raw_wet, bounds_error=False, fill_value=0.0)(pts).reshape(
                lat_rho.shape
            )
            >= 0.5
        )
        depth_raw = RegularGridInterpolator(
            (lats_src, lons_src), raw_depth, bounds_error=False, fill_value=0.0
        )(pts).reshape(lat_rho.shape)
        if coastline_path is not None and str(coastline_path).strip().lower() not in ("auto", "none", "false", "off", "0"):
            shp = ensure_coastline_shapefile(coastline_path)
            if shp is not None:
                wet0 = compute_vector_ocean_mask(lon_rho, lat_rho, shp)
                coast_src_label = shp.name
    else:
        bf = ensure_bathymetry_file(lat_min, lat_max, lon_min, lon_max, bathy_path=bathy_path)
        bathy_src_label = bf.name
        wet0, depth_raw = _interp_bathymetry(bf, lon_rho, lat_rho, land_elev_threshold=land_elev_threshold)
        shp = ensure_coastline_shapefile(coastline_path)
        if shp is not None:
            wet0 = compute_vector_ocean_mask(lon_rho, lat_rho, shp)
            coast_src_label = shp.name

    mask_rho = clean_connected_ocean_mask(wet0, open_boundaries=open_boundaries, prune_dead_ends=True)
    if not np.any(mask_rho > 0.5):
        raise RuntimeError(f"Generated ocean grid has 0 wet cells for bbox=({lat_min}, {lat_max}, {lon_min}, {lon_max})!")

    mask_u = mask_rho[:, :-1] * mask_rho[:, 1:]
    mask_v = mask_rho[:-1, :] * mask_rho[1:, :]
    mask_psi = mask_rho[:-1, :-1] * mask_rho[:-1, 1:] * mask_rho[1:, :-1] * mask_rho[1:, 1:]

    h = smooth_bathymetry_rx0(depth_raw, mask_rho, rx0_max=rx0_max, hmin=hmin, hmax=hmax)
    actual_rx0 = compute_rx0(h, mask_rho)
    wet_pct = 100.0 * float(np.sum(mask_rho > 0.5)) / float(mask_rho.size)
    print(
        f"[OceanGrid] Built {out_fp.name}: Lm={n_xi_rho - 2}, Mm={n_eta_rho - 2}, "
        f"dx={1.0/np.mean(pm)/1000:.2f} km, wet={wet_pct:.1f}%, "
        f"h=[{h[mask_rho > 0.5].min():.1f}, {h[mask_rho > 0.5].max():.1f}] m, rx0={actual_rx0:.3f}"
    )

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    tmp_fp = out_fp.with_suffix(f".nc.tmp.{os.getpid()}")
    try:
        with netCDF4.Dataset(tmp_fp, "w", format="NETCDF4") as nc:
            nc.setncattr("type", "ROMS grid file (airblender.ocean.roms_grid)")
            nc.setncattr("Conventions", "CF-1.6")
            nc.setncattr("rx0", float(actual_rx0))
            nc.setncattr("bathymetry_source", bathy_src_label)
            nc.setncattr("coastline_source", coast_src_label)
            nc.createDimension("xi_rho", n_xi_rho)
            nc.createDimension("xi_u", n_xi_rho - 1)
            nc.createDimension("xi_v", n_xi_rho)
            nc.createDimension("xi_psi", n_xi_rho - 1)
            nc.createDimension("eta_rho", n_eta_rho)
            nc.createDimension("eta_u", n_eta_rho)
            nc.createDimension("eta_v", n_eta_rho - 1)
            nc.createDimension("eta_psi", n_eta_rho - 1)
            nc.createDimension("bath", 1)

            vs = nc.createVariable("spherical", "i4", ())
            vs.long_name = "grid type logical switch"
            vs.option_T = "spherical"
            vs.option_F = "Cartesian"
            vs[...] = 1

            for sname, sval in (("xl", xl), ("el", el)):
                v = nc.createVariable(sname, "f8", ())
                v.units = "meter"
                v[...] = sval

            arrays = [
                ("angle", ("eta_rho", "xi_rho"), angle, "radians"),
                ("pm", ("eta_rho", "xi_rho"), pm, "meter-1"),
                ("pn", ("eta_rho", "xi_rho"), pn, "meter-1"),
                ("dndx", ("eta_rho", "xi_rho"), dndx, "meter"),
                ("dmde", ("eta_rho", "xi_rho"), dmde, "meter"),
                ("f", ("eta_rho", "xi_rho"), f_cor, "second-1"),
                ("h", ("eta_rho", "xi_rho"), h, "meter"),
                ("x_rho", ("eta_rho", "xi_rho"), x_rho, "meter"),
                ("y_rho", ("eta_rho", "xi_rho"), y_rho_m, "meter"),
                ("x_psi", ("eta_psi", "xi_psi"), x_psi, "meter"),
                ("y_psi", ("eta_psi", "xi_psi"), y_psi, "meter"),
                ("x_u", ("eta_u", "xi_u"), x_u, "meter"),
                ("y_u", ("eta_u", "xi_u"), y_u, "meter"),
                ("x_v", ("eta_v", "xi_v"), x_v, "meter"),
                ("y_v", ("eta_v", "xi_v"), y_v, "meter"),
                ("lon_rho", ("eta_rho", "xi_rho"), lon_rho, "degree_east"),
                ("lat_rho", ("eta_rho", "xi_rho"), lat_rho, "degree_north"),
                ("lon_psi", ("eta_psi", "xi_psi"), lon_psi, "degree_east"),
                ("lat_psi", ("eta_psi", "xi_psi"), lat_psi, "degree_north"),
                ("lon_u", ("eta_u", "xi_u"), lon_u, "degree_east"),
                ("lat_u", ("eta_u", "xi_u"), lat_u, "degree_north"),
                ("lon_v", ("eta_v", "xi_v"), lon_v, "degree_east"),
                ("lat_v", ("eta_v", "xi_v"), lat_v, "degree_north"),
                ("mask_rho", ("eta_rho", "xi_rho"), mask_rho, ""),
                ("mask_psi", ("eta_psi", "xi_psi"), mask_psi, ""),
                ("mask_u", ("eta_u", "xi_u"), mask_u, ""),
                ("mask_v", ("eta_v", "xi_v"), mask_v, ""),
            ]
            for vname, dims, data, units in arrays:
                var = nc.createVariable(vname, "f8", dims, zlib=True, complevel=1)
                if units:
                    var.units = units
                var[:] = data
        os.replace(tmp_fp, out_fp)
    finally:
        if tmp_fp.exists():
            try:
                tmp_fp.unlink()
            except OSError:
                pass
    return out_fp


def build_arg_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    if parser is None:
        parser = argparse.ArgumentParser(
            prog="airblender build-roms-grid",
            description="Generate an isotropic spherical Mercator ROMS ocean_grd.nc with connected-basin bathymetry.",
        )
    parser.add_argument("--out", required=True, help="Output ocean_grd.nc path")
    parser.add_argument("--lat-min", type=float, required=True)
    parser.add_argument("--lat-max", type=float, required=True)
    parser.add_argument("--lon-min", type=float, required=True)
    parser.add_argument("--lon-max", type=float, required=True)
    parser.add_argument("--dx-km", type=float, default=2.0)
    parser.add_argument("--hmin", type=float, default=5.0)
    parser.add_argument("--hmax", type=float, default=3400.0)
    parser.add_argument("--rx0-max", type=float, default=0.22)
    parser.add_argument("--open-boundaries", nargs="+", default=["east"])
    parser.add_argument("--bathy", default=None, help="Optional cached bathymetry NetCDF (SRTM15+/SRTM30+)")
    parser.add_argument("--coastline", default="auto", help="Vector land shapefile (GSHHS_f_L1.shp), 'auto', or 'none'")
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    build_roms_grid(
        args.out,
        lat_min=args.lat_min,
        lat_max=args.lat_max,
        lon_min=args.lon_min,
        lon_max=args.lon_max,
        dx_km=args.dx_km,
        hmin=args.hmin,
        hmax=args.hmax,
        rx0_max=args.rx0_max,
        open_boundaries=args.open_boundaries,
        bathy_path=args.bathy,
        coastline_path=args.coastline,
        force=args.force,
    )
