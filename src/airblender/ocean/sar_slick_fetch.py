"""
Sentinel-1 Synthetic Aperture Radar (SAR) oil slick fetcher and catalog builder.

Fetches near-real-time oil slick polygons from the SkyTruth Cerulean OGC API
(`https://api.cerulean.skytruth.org/collections/public.slick_plus/items`) and/or
local GeoJSON overrides, applies physically grounded quality control (C-band Bragg
wind-speed gating and swath-overlap deduplication), and maps each validated slick
to a verified NOAA ADIOS oil class and Bonn Agreement Oil Appearance Code (OAC)
nominal volume for multi-spill Lagrangian modeling in OpenOil.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import netCDF4
import numpy as np
import requests
from shapely.geometry import MultiPolygon, Polygon, box, shape
from shapely.geometry.base import BaseGeometry

CERULEAN_API_ITEMS_URL = "https://api.cerulean.skytruth.org/collections/public.slick_plus/items"

# Arabian Gulf + Strait of Hormuz operational monitoring domain (lon_min, lat_min, lon_max, lat_max)
DEFAULT_GULF_BBOX: tuple[float, float, float, float] = (47.5, 23.0, 57.0, 30.5)

# C-band (~5.4 GHz) SAR capillary-wave Bragg scattering envelope (Alpers & Espedal 2004;
# Brekke & Solberg 2005, Remote Sens. Environ. 95, 1-13):
# - Below ~2.5 m s-1, clean water lacks sufficient Bragg wave roughness, creating false-positive
#   low-wind lookalikes.
# - Above ~12.0 m s-1, breaking waves and Langmuir entrainment disrupt coherent surface films.
DEFAULT_WIND_MIN_MS = 2.5
DEFAULT_WIND_MAX_MS = 12.0

# Verified ADIOS database oil identifiers present in OpenDrift / OpenOil NOAA library
OIL_CLASS_IFO180 = "GENERIC INTERMEDIATE FUEL OIL 180"
OIL_CLASS_CRUDE = "QATAR MARINE"
OIL_CLASS_CONDENSATE = "QATAR NORTH FIELD CONDENSATE (NFR-1), MOBIL"

_EARTH_RADIUS_M = 6371000.0


def _to_utc_aware(dt: datetime | str) -> datetime:
    """Parse an ISO timestamp string or datetime into timezone-aware UTC."""
    if isinstance(dt, str):
        text = dt.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
    elif isinstance(dt, datetime):
        parsed = dt
    else:
        raise TypeError(f"Expected datetime or ISO str, got {type(dt)!r}")

    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _format_utc_z(dt: datetime) -> str:
    return _to_utc_aware(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compute_geodesic_area_m2(geom: BaseGeometry) -> float:
    """
    Compute approximate surface area in m2 using a local equirectangular tangent-plane
    projection around the geometry centroid (accurate to <0.5% for Gulf slicks <50 km).
    """
    if geom.is_empty:
        return 0.0
    c = geom.centroid
    lat_rad = math.radians(float(c.y))
    m_per_deg_lat = _EARTH_RADIUS_M * math.pi / 180.0
    m_per_deg_lon = m_per_deg_lat * max(0.05, math.cos(lat_rad))

    import shapely

    proj_geom = shapely.transform(
        geom,
        lambda coords: np.column_stack([coords[:, 0] * m_per_deg_lon, coords[:, 1] * m_per_deg_lat]),
    )
    return float(abs(proj_geom.area))


def _coerce_multipolygon(raw_geom: Mapping[str, Any]) -> MultiPolygon | None:
    """Validate and normalize GeoJSON Polygon or MultiPolygon into a valid MultiPolygon."""
    if not raw_geom:
        return None
    geom = shape(raw_geom)
    if geom.is_empty:
        return None
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return MultiPolygon([geom])
    if isinstance(geom, MultiPolygon):
        polys = [g for g in geom.geoms if not g.is_empty and g.area > 0]
        return MultiPolygon(polys) if polys else None
    polys = [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon) and not g.is_empty and g.area > 0]
    return MultiPolygon(polys) if polys else None


def fetch_cerulean_sar_slicks(
    start_time: datetime | str,
    end_time: datetime | str,
    *,
    bbox: tuple[float, float, float, float] = DEFAULT_GULF_BBOX,
    min_confidence: float | None = None,
    limit: int = 200,
    max_pages: int = 10,
    timeout_seconds: float = 30.0,
    api_url: str = CERULEAN_API_ITEMS_URL,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """
    Query the SkyTruth Cerulean OGC API (`public.slick_plus/items`) for Sentinel-1 SAR slicks.

    Returns a GeoJSON `FeatureCollection` dictionary. When `allow_missing=True`, network or
    HTTP errors log a structured note in `meta.error` and return an empty collection instead of
    aborting the operational forecast cycle.
    """
    start_z = _format_utc_z(start_time)
    end_z = _format_utc_z(end_time)
    bbox_str = f"{float(bbox[0]):.4f},{float(bbox[1]):.4f},{float(bbox[2]):.4f},{float(bbox[3]):.4f}"

    params: dict[str, Any] = {
        "bbox": bbox_str,
        "datetime": f"{start_z}/{end_z}",
        "limit": int(limit),
    }

    features: list[dict[str, Any]] = []
    next_url: str | None = api_url
    next_params: dict[str, Any] | None = params
    pages = 0
    error_msg: str | None = None

    while next_url and pages < max_pages:
        pages += 1
        try:
            resp = requests.get(next_url, params=next_params, timeout=float(timeout_seconds))
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            error_msg = f"Cerulean API request failed on page {pages}: {exc}"
            if not allow_missing:
                raise RuntimeError(error_msg) from exc
            break

        page_feats = payload.get("features") or []
        for feat in page_feats:
            if min_confidence is not None:
                props = feat.get("properties") or {}
                conf = float(props.get("machine_confidence") or props.get("slick_confidence") or 0.0)
                if conf < float(min_confidence):
                    continue
            features.append(feat)

        following = None
        for link in payload.get("links") or []:
            if isinstance(link, Mapping) and link.get("rel") == "next" and link.get("href"):
                following = str(link["href"])
                break
        if following and len(page_feats) >= int(limit):
            next_url = following
            next_params = None
        else:
            next_url = None

    return {
        "type": "FeatureCollection",
        "features": features,
        "meta": {
            "source": "SkyTruth Cerulean public.slick_plus",
            "api_url": api_url,
            "bbox": list(bbox),
            "datetime": f"{start_z}/{end_z}",
            "pages_fetched": pages,
            "error": error_msg,
        },
    }


def load_local_sar_geojson(geojson_path: str | Path) -> dict[str, Any]:
    """Load local SAR slick polygons from a GeoJSON file and normalize to FeatureCollection."""
    fp = Path(geojson_path)
    if not fp.is_file():
        raise FileNotFoundError(f"Local SAR GeoJSON not found: {fp}")
    raw = json.loads(fp.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        feats = [f for f in raw if isinstance(f, dict)]
    elif isinstance(raw, dict):
        rtype = raw.get("type")
        if rtype == "FeatureCollection":
            feats = [f for f in (raw.get("features") or []) if isinstance(f, dict)]
        elif rtype == "Feature":
            feats = [raw]
        else:
            feats = []
    else:
        feats = []
    return {
        "type": "FeatureCollection",
        "features": feats,
        "meta": {"source": f"local:{fp}"},
    }


def sample_wind_speed_from_cf_nc(
    wind_nc_path: str | Path,
    lon: float,
    lat: float,
    timestamp_utc: datetime | str,
) -> float | None:
    """
    Sample 10 m wind speed |U10| (m s-1) at `(lon, lat, timestamp_utc)` from a CF wind NetCDF
    such as `openoil_wind_cf.nc` (`x_wind`, `y_wind` over `time`, `latitude`, `longitude`).

    Returns `None` if coordinates lie outside domain bounds (>0.5 deg) or values are masked/NaN.
    """
    fp = Path(wind_nc_path)
    if not fp.is_file():
        return None
    ts_utc = _to_utc_aware(timestamp_utc)
    ts_naive = ts_utc.replace(tzinfo=None)

    with netCDF4.Dataset(fp, "r") as ds:
        lat_name = next((n for n in ("latitude", "lat") if n in ds.variables), None)
        lon_name = next((n for n in ("longitude", "lon") if n in ds.variables), None)
        u_name = next((n for n in ("x_wind", "u10", "U10") if n in ds.variables), None)
        v_name = next((n for n in ("y_wind", "v10", "V10") if n in ds.variables), None)
        t_name = "time" if "time" in ds.variables else None
        if not (lat_name and lon_name and u_name and v_name and t_name):
            return None

        lats = np.asarray(ds.variables[lat_name][:], dtype=np.float64)
        lons = np.asarray(ds.variables[lon_name][:], dtype=np.float64)
        if lats.ndim != 1 or lons.ndim != 1 or lats.size == 0 or lons.size == 0:
            return None
        if lat < float(lats.min()) - 0.5 or lat > float(lats.max()) + 0.5:
            return None
        if lon < float(lons.min()) - 0.5 or lon > float(lons.max()) + 0.5:
            return None

        tvar = ds.variables[t_name]
        tvals = np.asarray(tvar[:], dtype=np.float64)
        units = getattr(tvar, "units", "seconds since 1970-01-01 00:00:00")
        cal = getattr(tvar, "calendar", "standard")
        dt_list = netCDF4.num2date(tvals, units=units, calendar=cal)
        t_sec = np.array(
            [
                datetime(d.year, d.month, d.day, d.hour, d.minute, d.second, tzinfo=timezone.utc).timestamp()
                for d in dt_list
            ],
            dtype=np.float64,
        )
        if t_sec.size == 0:
            return None

        ti = int(np.argmin(np.abs(t_sec - ts_utc.timestamp())))
        yi = int(np.argmin(np.abs(lats - float(lat))))
        xi = int(np.argmin(np.abs(lons - float(lon))))

        # Nearest neighbor only valid if simulation window actually covers detection within 12 h
        if abs(float(t_sec[ti]) - ts_naive.replace(tzinfo=timezone.utc).timestamp()) > 12.0 * 3600.0:
            return None

        u_raw = ds.variables[u_name][ti, yi, xi]
        v_raw = ds.variables[v_name][ti, yi, xi]
        if np.ma.is_masked(u_raw) or np.ma.is_masked(v_raw):
            return None
        u = float(u_raw)
        v = float(v_raw)
        if not (math.isfinite(u) and math.isfinite(v)):
            return None
        return float(math.hypot(u, v))


def classify_slick_oil_and_volume(
    props: Mapping[str, Any],
    area_m2: float,
    *,
    centroid_lon: float | None = None,
    centroid_lat: float | None = None,
) -> dict[str, Any]:
    """
    Map Cerulean/local SAR metadata + polygon area (m2) to an ADIOS oil class and
    Bonn Agreement Oil Appearance Code (OAC) nominal volume (m3).

    Conservatively assigns OAC lower-bound thicknesses for C-band SAR damping bands:
      - Light gas-condensate sheen (Bonn Code 2/3): 10.0 um -> `QATAR NORTH FIELD CONDENSATE`
      - Medium crude slick (Bonn Code 3/4): 25.0 um -> `QATAR MARINE`
      - Heavy vessel fuel/bilge discharge (Bonn Code 4/5): 50.0 um -> `GENERIC INTERMEDIATE FUEL OIL 180`
    """
    src_vessel = props.get("source_type_1_ids") or []
    src_infra = props.get("source_type_2_ids") or []
    src_score = props.get("max_source_collated_score")
    score_val = float(src_score) if src_score is not None else -1.0
    hitl_name = str(props.get("hitl_cls_name") or "").strip().lower()
    explicit_oil = str(props.get("oil_type") or "").strip()

    # Check if linear morphology + Hormuz shipping corridor suggests vessel wake discharge.
    polsby = props.get("polsby_popper")
    aspect_f = props.get("aspect_ratio_factor")
    is_linear_wake = (polsby is not None and float(polsby) < 0.08) or (
        aspect_f is not None and float(aspect_f) > 0.70
    )
    in_hormuz_corridor = centroid_lon is not None and float(centroid_lon) >= 55.2
    in_north_field = (
        centroid_lon is not None
        and centroid_lat is not None
        and 51.3 <= float(centroid_lon) <= 52.8
        and float(centroid_lat) >= 25.7
    )

    if explicit_oil:
        oil_type = explicit_oil
        source_category = str(props.get("source_category") or "custom")
        attribution_label = str(props.get("attribution_label") or f"Explicit ({explicit_oil})")
        thickness_um = float(props.get("nominal_thickness_um") or 25.0)
        bonn_code = f"Explicit ({thickness_um:.0f} um)"
    elif "vessel" in hitl_name or "ship" in hitl_name or (src_vessel and score_val >= 0.0) or (in_hormuz_corridor and is_linear_wake):
        source_category = "vessel"
        if src_vessel:
            attribution_label = f"AIS MMSI {','.join(str(x) for x in src_vessel[:2])}"
        else:
            attribution_label = "Shipping Corridor Linear Wake"
        oil_type = OIL_CLASS_IFO180
        thickness_um = 50.0
        bonn_code = "Bonn Code 4/5 (50 um IFO-180)"
    elif "infra" in hitl_name or "platform" in hitl_name or "rig" in hitl_name or (src_infra and score_val >= -0.35):
        source_category = "infrastructure"
        attribution_label = (
            f"Offshore Infra {','.join(str(x) for x in src_infra[:2])}"
            if src_infra
            else "Offshore Platform/Pipeline"
        )
        if in_north_field:
            oil_type = OIL_CLASS_CONDENSATE
            thickness_um = 10.0
            bonn_code = "Bonn Code 2/3 (10 um Condensate)"
        else:
            oil_type = OIL_CLASS_CRUDE
            thickness_um = 25.0
            bonn_code = "Bonn Code 3/4 (25 um Crude)"
    elif in_north_field and is_linear_wake:
        source_category = "infrastructure"
        attribution_label = "North Field Sector Sheen"
        oil_type = OIL_CLASS_CONDENSATE
        thickness_um = 10.0
        bonn_code = "Bonn Code 2/3 (10 um Condensate)"
    else:
        source_category = "unattributed"
        attribution_label = "Unattributed Dark Slick"
        oil_type = OIL_CLASS_CRUDE
        thickness_um = 25.0
        bonn_code = "Bonn Code 3/4 (25 um Crude)"

    explicit_vol = props.get("volume_m3")
    if explicit_vol is not None and float(explicit_vol) > 0.0:
        vol_m3 = float(explicit_vol)
    else:
        # 1 m3 = 1e6 cm3; area (m2) * thickness (um) * 1e-6 (m / um) = volume (m3)
        raw_vol_m3 = max(0.0, float(area_m2)) * thickness_um * 1e-6
        vol_m3 = min(max(0.5, raw_vol_m3), 5000.0)

    return {
        "source_category": source_category,
        "attribution_label": attribution_label,
        "oil_type": oil_type,
        "bonn_code": bonn_code,
        "nominal_thickness_um": float(thickness_um),
        "volume_m3": round(float(vol_m3), 2),
    }


def build_sar_slick_catalog(
    *,
    start_time: datetime | str,
    end_time: datetime | str,
    bbox: tuple[float, float, float, float] = DEFAULT_GULF_BBOX,
    min_confidence: float = 0.70,
    local_geojson_path: str | Path | None = None,
    wind_nc_path: str | Path | None = None,
    wind_min_ms: float = DEFAULT_WIND_MIN_MS,
    wind_max_ms: float = DEFAULT_WIND_MAX_MS,
    dedup_hours: float = 12.0,
    dedup_iou_threshold: float = 0.25,
    max_slicks: int = 40,
    particles_per_slick: int = 120,
    fetch_remote: bool = True,
    allow_remote_failure: bool = True,
    timeout_seconds: float = 30.0,
    api_url: str = CERULEAN_API_ITEMS_URL,
    output_geojson_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Build a validated, deduplicated, wind-gated Sentinel-1 SAR oil slick catalog.

    Each surviving slick receives a deterministic `origin_marker` (0 .. K-1), resolved ADIOS
    oil class, nominal Bonn OAC volume (m3), and GeoJSON MultiPolygon feature for OpenOil
    multi-spill Lagrangian advection and Dusty Earth provenance visualization.
    """
    start_utc = _to_utc_aware(start_time)
    end_utc = _to_utc_aware(end_time)
    bbox_poly = box(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))

    raw_features: list[tuple[str, dict[str, Any]]] = []
    remote_meta: dict[str, Any] = {}
    if fetch_remote:
        remote_fc = fetch_cerulean_sar_slicks(
            start_utc,
            end_utc,
            bbox=bbox,
            min_confidence=None,
            timeout_seconds=timeout_seconds,
            api_url=api_url,
            allow_missing=allow_remote_failure,
        )
        remote_meta = dict(remote_fc.get("meta") or {})
        for feat in remote_fc.get("features") or []:
            raw_features.append(("cerulean", feat))

    if local_geojson_path is not None:
        local_fc = load_local_sar_geojson(local_geojson_path)
        for feat in local_fc.get("features") or []:
            raw_features.append(("local", feat))

    candidates: list[dict[str, Any]] = []
    counts = {
        "raw_total": len(raw_features),
        "rejected_geometry_or_bbox": 0,
        "rejected_time_window": 0,
        "rejected_confidence": 0,
        "rejected_wind_gate": 0,
        "deduplicated": 0,
        "truncated_max_slicks": 0,
    }

    for origin_src, feat in raw_features:
        props = dict(feat.get("properties") or {})
        geom = _coerce_multipolygon(feat.get("geometry") or {})
        if geom is None or not geom.intersects(bbox_poly):
            counts["rejected_geometry_or_bbox"] += 1
            continue

        ts_raw = props.get("slick_timestamp") or props.get("timestamp") or props.get("datetime")
        if not ts_raw:
            counts["rejected_time_window"] += 1
            continue
        ts_utc = _to_utc_aware(str(ts_raw))
        if ts_utc < start_utc or ts_utc > end_utc:
            counts["rejected_time_window"] += 1
            continue

        conf_raw = props.get("machine_confidence")
        if conf_raw is None:
            conf_raw = props.get("slick_confidence")
        conf = float(conf_raw) if conf_raw is not None else 1.0
        if conf < float(min_confidence):
            counts["rejected_confidence"] += 1
            continue

        centroid = geom.centroid
        clon, clat = float(centroid.x), float(centroid.y)

        # C-band Bragg wind gate: reject only when CF wind field covers the point AND
        # lies outside [wind_min_ms, wind_max_ms] so coastal mask edges are not falsely dropped.
        wind_ms: float | None = None
        if wind_nc_path is not None:
            wind_ms = sample_wind_speed_from_cf_nc(wind_nc_path, clon, clat, ts_utc)
            if wind_ms is not None and (wind_ms < float(wind_min_ms) or wind_ms > float(wind_max_ms)):
                counts["rejected_wind_gate"] += 1
                continue

        area_raw = props.get("area")
        area_m2 = float(area_raw) if (area_raw is not None and float(area_raw) > 0.0) else _compute_geodesic_area_m2(geom)

        oil_info = classify_slick_oil_and_volume(
            props,
            area_m2,
            centroid_lon=clon,
            centroid_lat=clat,
        )

        slick_id = str(feat.get("id") or props.get("id") or f"sar_{len(candidates) + 1}")
        candidates.append(
            {
                "slick_id": slick_id,
                "source_feed": origin_src,
                "s1_scene_id": str(props.get("s1_scene_id") or ""),
                "slick_timestamp": ts_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "timestamp_dt": ts_utc,
                "machine_confidence": round(conf, 4),
                "area_m2": round(area_m2, 1),
                "area_km2": round(area_m2 / 1e6, 4),
                "centroid_lon": round(clon, 5),
                "centroid_lat": round(clat, 5),
                "wind_speed_ms": round(wind_ms, 2) if wind_ms is not None else None,
                "slick_url": str(props.get("slick_url") or ""),
                "geom": geom,
                **oil_info,
            }
        )

    # Deduplicate overlapping detections from adjacent Sentinel-1 frames within `dedup_hours`
    # Keep the highest confidence (tie-breaker: larger area, newer timestamp)
    candidates.sort(key=lambda s: (-s["machine_confidence"], -s["area_m2"], -s["timestamp_dt"].timestamp()))
    kept: list[dict[str, Any]] = []
    dedup_sec = max(0.0, float(dedup_hours)) * 3600.0
    for cand in candidates:
        is_dup = False
        for existing in kept:
            if abs((cand["timestamp_dt"] - existing["timestamp_dt"]).total_seconds()) > dedup_sec:
                continue
            inter = cand["geom"].intersection(existing["geom"])
            if inter.is_empty:
                continue
            inter_area = float(inter.area)
            union_area = float(cand["geom"].union(existing["geom"]).area)
            min_poly_area = min(float(cand["geom"].area), float(existing["geom"].area))
            iou = inter_area / union_area if union_area > 0 else 0.0
            overlap_frac = inter_area / min_poly_area if min_poly_area > 0 else 0.0
            if iou >= float(dedup_iou_threshold) or overlap_frac >= 0.50:
                is_dup = True
                break
        if is_dup:
            counts["deduplicated"] += 1
        else:
            kept.append(cand)

    # Chronological master order for deterministic origin_marker indexing 0 .. K-1
    kept.sort(key=lambda s: (s["timestamp_dt"].timestamp(), -s["machine_confidence"], s["slick_id"]))
    if max_slicks > 0 and len(kept) > int(max_slicks):
        # Retain highest-confidence detections up to max_slicks, then re-sort chronologically
        kept_sorted_conf = sorted(kept, key=lambda s: (-s["machine_confidence"], -s["area_m2"]))
        counts["truncated_max_slicks"] = len(kept_sorted_conf) - int(max_slicks)
        kept = sorted(
            kept_sorted_conf[: int(max_slicks)],
            key=lambda s: (s["timestamp_dt"].timestamp(), s["slick_id"]),
        )

    geojson_features: list[dict[str, Any]] = []
    slick_records: list[dict[str, Any]] = []
    for idx, item in enumerate(kept):
        geom_obj: MultiPolygon = item["geom"]
        rec = {
            "origin_marker": int(idx),
            "slick_id": item["slick_id"],
            "source_feed": item["source_feed"],
            "s1_scene_id": item["s1_scene_id"],
            "slick_timestamp": item["slick_timestamp"],
            "machine_confidence": item["machine_confidence"],
            "area_m2": item["area_m2"],
            "area_km2": item["area_km2"],
            "centroid_lon": item["centroid_lon"],
            "centroid_lat": item["centroid_lat"],
            "wind_speed_ms": item["wind_speed_ms"],
            "source_category": item["source_category"],
            "attribution_label": item["attribution_label"],
            "oil_type": item["oil_type"],
            "bonn_code": item["bonn_code"],
            "nominal_thickness_um": item["nominal_thickness_um"],
            "volume_m3": item["volume_m3"],
            "num_elements": int(particles_per_slick),
            "slick_url": item["slick_url"],
            "polygons": [
                {
                    "lons": [float(c[0]) for c in poly.exterior.coords],
                    "lats": [float(c[1]) for c in poly.exterior.coords],
                    "area_fraction": float(poly.area / geom_obj.area) if geom_obj.area > 0 else 1.0,
                }
                for poly in geom_obj.geoms
            ],
        }
        slick_records.append(rec)

        from shapely.geometry import mapping

        geojson_features.append(
            {
                "type": "Feature",
                "id": item["slick_id"],
                "properties": {
                    k: v
                    for k, v in rec.items()
                    if k != "polygons"
                },
                "geometry": mapping(geom_obj),
            }
        )

    catalog_geojson = {
        "type": "FeatureCollection",
        "features": geojson_features,
    }

    if output_geojson_path is not None:
        out_fp = Path(output_geojson_path)
        out_fp.parent.mkdir(parents=True, exist_ok=True)
        tmp_fp = out_fp.with_suffix(f".geojson.tmp.{os.getpid()}")
        tmp_fp.write_text(json.dumps(catalog_geojson, indent=2), encoding="utf-8")
        tmp_fp.replace(out_fp)

    by_oil_class: dict[str, int] = {}
    for s in slick_records:
        by_oil_class[s["oil_type"]] = by_oil_class.get(s["oil_type"], 0) + 1

    return {
        "slicks": slick_records,
        "geojson": catalog_geojson,
        "summary": {
            "start_time": _format_utc_z(start_utc),
            "end_time": _format_utc_z(end_utc),
            "bbox": list(bbox),
            "min_confidence": float(min_confidence),
            "wind_gate_ms": [float(wind_min_ms), float(wind_max_ms)] if wind_nc_path is not None else None,
            "total_active_slicks": len(slick_records),
            "total_volume_m3": round(sum(s["volume_m3"] for s in slick_records), 2),
            "total_area_km2": round(sum(s["area_km2"] for s in slick_records), 3),
            "by_oil_class": by_oil_class,
            "filter_counts": counts,
            "remote_meta": remote_meta,
        },
    }


def build_arg_parser(parser: Any) -> Any:
    """Register CLI flags for `airblender fetch-sar-slicks`."""
    parser.add_argument("--start", required=True, help="UTC start ISO timestamp (e.g. 2026-12-03T00:00:00Z)")
    parser.add_argument("--end", required=True, help="UTC end ISO timestamp (e.g. 2026-12-09T00:00:00Z)")
    parser.add_argument("--out", required=True, help="Output catalog GeoJSON path")
    parser.add_argument("--bbox", nargs=4, type=float, default=list(DEFAULT_GULF_BBOX), metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    parser.add_argument("--min-confidence", type=float, default=0.70)
    parser.add_argument("--wind-nc", default=None, help="Optional CF wind NetCDF for Bragg 2.5-12 m/s gating")
    parser.add_argument("--local-geojson", default=None, help="Optional local SAR GeoJSON override/supplement")
    parser.add_argument("--max-slicks", type=int, default=40)
    parser.add_argument("--no-remote", action="store_true", help="Skip Cerulean API query and read local GeoJSON only")
    return parser


__all__ = [
    "CERULEAN_API_ITEMS_URL",
    "DEFAULT_GULF_BBOX",
    "DEFAULT_WIND_MAX_MS",
    "DEFAULT_WIND_MIN_MS",
    "OIL_CLASS_CONDENSATE",
    "OIL_CLASS_CRUDE",
    "OIL_CLASS_IFO180",
    "build_arg_parser",
    "build_sar_slick_catalog",
    "classify_slick_oil_and_volume",
    "fetch_cerulean_sar_slicks",
    "load_local_sar_geojson",
    "sample_wind_speed_from_cf_nc",
]
