"""
Kenya Soil DSS - core soil logic (no agent framework).

Reads the outputs of steps 3 and 4 and answers soil questions as plain Python
dicts. Both the smolagents tools (agent/soil_tools.py) and the MCP server
(mcp_server/server.py) are thin wrappers around these functions:

  geocode(name)                    place name -> coordinates (OpenStreetMap)
  point_query(lat, lon)            values, classes, confidence, AOA and advice
  area_summary(lat, lon, radius)   class distribution around a point
  class_table(property, class)     threshold table for a property
  coverage()                       which properties and area are mapped

Inputs (paths relative to the repo root, or set SOIL_DSS_ROOT):
  outputs/maps/<prop>_0_30cm.tif            q05, q25, q50, q75, q95, pi90_width, di, aoa
  outputs/indicators/<prop>_classes.tif     class_q50, class_q25, class_q75, confidence, aoa
  config/indicator_thresholds.csv
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rasterio.warp
import requests
from pyproj import Transformer
from rasterio.windows import Window

# Repo root by default (this file lives in <root>/soil_dss/), or set SOIL_DSS_ROOT
ROOT = Path(os.environ.get("SOIL_DSS_ROOT", Path(__file__).resolve().parent.parent))
MAPS = ROOT / "outputs" / "maps"
IND = ROOT / "outputs" / "indicators"
THRESHOLDS = ROOT / "config" / "indicator_thresholds.csv"
DEPTH = "0_30cm"
NODATA = -9999

# Display settings per property. Add a line here when a new property is mapped.
PROPERTIES = {
    "ph": {"label": "Soil pH (water)", "method": "H2O", "decimals": 1},
    "soc_gkg": {"label": "Soil organic carbon", "method": "any", "decimals": 1},
}
ALIASES = {
    "ph": "ph", "soil ph": "ph", "acidity": "ph", "ph_h2o": "ph",
    "soc": "soc_gkg", "soc_gkg": "soc_gkg", "organic carbon": "soc_gkg",
    "soil organic carbon": "soc_gkg", "carbon": "soc_gkg", "organic matter": "soc_gkg",
}
CONFIDENCE = {1: "high", 2: "medium", 3: "low"}
INTERPRETATION_SOURCE = "project indicator table (config/indicator_thresholds.csv)"
SIGNIFICANT_PCT = 25   # other classes covering at least this % of an area are reported


# ------------------------------------------------------------------ helpers
def _thresholds(prop):
    t = pd.read_csv(THRESHOLDS)
    t = t[(t.property == prop) & (t.method == PROPERTIES[prop]["method"])].copy()
    # Text the agent inserts never ends with a full stop: the agent always adds it
    for col in ("interpretation", "explanation"):
        t[col] = t[col].astype(str).str.strip().str.rstrip(".").str.strip()
    return t.sort_values("class_id").set_index("class_id")


def _range_text(row):
    if pd.isna(row["min"]):
        return f"< {row['max']:g} {row.unit}"
    if pd.isna(row["max"]):
        return f">= {row['min']:g} {row.unit}"
    return f"{row['min']:g} to <{row['max']:g} {row.unit}"


def _available():
    return [p for p in PROPERTIES
            if (MAPS / f"{p}_{DEPTH}.tif").exists() and (IND / f"{p}_classes.tif").exists()]


def _bands(ds):
    return {name: i + 1 for i, name in enumerate(ds.descriptions)}


def _to_rowcol(ds, lat, lon):
    x, y = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True).transform(lon, lat)
    row, col = ds.index(x, y)
    inside = 0 <= row < ds.height and 0 <= col < ds.width
    return row, col, x, y, inside


def _clean(obj):
    """Convert numpy scalars/arrays inside nested dicts/lists to plain Python types."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _advice_text(items):
    """Join advice items into one paragraph. Like every inserted text field, it
    has no final full stop: the agent adds it after inserting the text."""
    return ". ".join(it.strip().rstrip(".") for it in items if it.strip())


def _resolve(name):
    key = str(name).strip().lower()
    return ALIASES.get(key, key if key in PROPERTIES else None)


# ------------------------------------------------------------------ core logic
def _point_query(lat, lon):
    result = {"location": {"lat": round(lat, 5), "lon": round(lon, 5)},
              "depth": "0-30 cm", "properties": {}}
    for prop in _available():
        cfg, thr = PROPERTIES[prop], _thresholds(prop)
        with rasterio.open(MAPS / f"{prop}_{DEPTH}.tif") as m, \
             rasterio.open(IND / f"{prop}_classes.tif") as c:
            row, col, _, _, inside = _to_rowcol(m, lat, lon)
            if not inside:
                result["properties"][prop] = {"label": cfg["label"],
                                              "status": "outside the mapped area"}
                continue
            win = Window(col, row, 1, 1)
            mv = {n: float(m.read(b, window=win)[0, 0]) for n, b in _bands(m).items()}
            cv = {n: int(c.read(b, window=win)[0, 0]) for n, b in _bands(c).items()}
        if mv["q50"] == NODATA or cv["class_q50"] == 0:
            result["properties"][prop] = {"label": cfg["label"],
                                          "status": "no data at this location"}
            continue

        d = cfg["decimals"]
        cls = thr.loc[cv["class_q50"]]
        lo_id, hi_id = sorted((cv["class_q25"], cv["class_q75"]))
        possible = [thr.loc[i, "class"] for i in range(lo_id, hi_id + 1) if i in thr.index]
        conf = CONFIDENCE.get(cv["confidence"], "unknown")
        in_aoa = bool(mv["aoa"] == 1)
        others = [c for c in possible if c != cls["class"]]
        if conf == "high" or not others:
            cls_text = f"{cls['class'].lower()} (high confidence)"
        elif conf == "medium":
            cls_text = (f"{cls['class'].lower()}, possibly {others[0].lower()} "
                        f"(medium confidence)")
        else:
            cls_text = (f"{cls['class'].lower()}, but it could be anywhere between "
                        f"{possible[0].lower()} and {possible[-1].lower()} (low confidence)")
        aoa_text = ("the location is well represented by the sampled sites" if in_aoa else
                    "the location is NOT well represented by the sampled sites, "
                    "so this estimate is less reliable")
        # No label and no final full stop, so it reads well inside any sentence
        summary = (f"{mv['q50']:.{d}f} {cls.unit}, {cls_text}, likely between "
                   f"{mv['q25']:.{d}f} and {mv['q75']:.{d}f} {cls.unit}; {aoa_text}")
        advice = [f"{cls['class']}: {cls.interpretation}"]
        for oc in others:
            orow = thr[thr["class"] == oc].iloc[0]
            if orow.interpretation != cls.interpretation:
                advice.append(f"If it is {oc.lower()} instead: {orow.interpretation}")
        result["properties"][prop] = {
            "summary": summary,
            "advice": advice,
            "advice_text": _advice_text(advice),
            "label": cfg["label"],
            "unit": cls.unit,
            "predicted_value": round(mv["q50"], d),
            "likely_range_50pct": [round(mv["q25"], d), round(mv["q75"], d)],
            "range_90pct": [round(mv["q05"], d), round(mv["q95"], d)],
            "class": cls["class"],
            "class_range": _range_text(cls),
            "possible_classes": possible,
            "confidence": conf,
            "inside_area_of_applicability": in_aoa,
            "interpretation": cls.interpretation,
            "explanation": cls.explanation,
            "class_ranges_source": cls.source,
            "interpretation_source": INTERPRETATION_SOURCE,
        }
    if not result["properties"]:
        result["error"] = "No soil maps found. Run steps 3 and 4 first."
    return result


def _area_summary(lat, lon, radius_km):
    radius_km = float(min(max(radius_km, 0.5), 50))
    result = {"center": {"lat": round(lat, 5), "lon": round(lon, 5)},
              "radius_km": radius_km, "depth": "0-30 cm", "properties": {}}
    for prop in _available():
        cfg, thr = PROPERTIES[prop], _thresholds(prop)
        with rasterio.open(MAPS / f"{prop}_{DEPTH}.tif") as m, \
             rasterio.open(IND / f"{prop}_classes.tif") as c:
            row, col, x, y, _ = _to_rowcol(m, lat, lon)
            px = abs(m.transform.a)
            r = int(np.ceil(radius_km * 1000 / px))
            r0, c0 = max(row - r, 0), max(col - r, 0)
            r1, c1 = min(row + r + 1, m.height), min(col + r + 1, m.width)
            if r0 >= r1 or c0 >= c1:
                result["properties"][prop] = {"label": cfg["label"],
                                              "status": "outside the mapped area"}
                continue
            win = Window(c0, r0, c1 - c0, r1 - r0)
            mb, cb = _bands(m), _bands(c)
            q50 = m.read(mb["q50"], window=win)
            cls = c.read(cb["class_q50"], window=win)
            conf = c.read(cb["confidence"], window=win)
            aoa = c.read(cb["aoa"], window=win)
            rows, cols = np.mgrid[r0:r1, c0:c1]
            xs, ys = rasterio.transform.xy(m.transform, rows.ravel(), cols.ravel())
            dist = np.hypot(np.array(xs) - x, np.array(ys) - y).reshape(rows.shape)
        valid = (dist <= radius_km * 1000) & (cls > 0) & (q50 != NODATA)
        n = int(valid.sum())
        if n == 0:
            result["properties"][prop] = {"label": cfg["label"],
                                          "status": "no mapped data in this area"}
            continue
        d = cfg["decimals"]
        dist_cls = []
        for cid, cnt in zip(*np.unique(cls[valid], return_counts=True)):
            dist_cls.append({"class": thr.loc[cid, "class"],
                             "class_range": _range_text(thr.loc[cid]),
                             "percent_of_area": round(100 * float(cnt) / n, 1)})
        dist_cls.sort(key=lambda k: -k["percent_of_area"])
        conf_pct = {v: round(100 * float((conf[valid] == k).mean()), 1)
                    for k, v in CONFIDENCE.items()}
        aoa_pct = round(100 * float((aoa[valid] == 1).mean()), 1)
        dom = thr[thr["class"] == dist_cls[0]["class"]].iloc[0]
        dist_text = " and ".join(f"{c['class'].lower()} on {c['percent_of_area']:.0f}%"
                                 for c in dist_cls)
        conf_text = ", ".join(f"{k} on {v:.0f}%" for k, v in conf_pct.items() if v >= 0.5)
        # No label and no final full stop, so it reads well inside any sentence
        summary = (f"a mean of {float(q50[valid].mean()):.{d}f} {thr.unit.iloc[0]} "
                   f"within {radius_km:g} km, {dist_text} of the area; confidence is "
                   f"{conf_text} of the area, and {aoa_pct:.0f}% of the area is well "
                   f"represented by the sampled sites")
        # Other classes covering a significant share of the area get their own advice
        others = []
        for c in dist_cls[1:]:
            if c["percent_of_area"] >= SIGNIFICANT_PCT:
                row = thr[thr["class"] == c["class"]].iloc[0]
                others.append({"class": c["class"],
                               "percent_of_area": c["percent_of_area"],
                               "interpretation": row.interpretation,
                               "explanation": row.explanation})
        # One advice sentence per significant class, with its share of the area
        advice = [f"On {dist_cls[0]['percent_of_area']:.0f}% of the area "
                  f"({dist_cls[0]['class'].lower()}): {dom.interpretation}"]
        advice += [f"On {o['percent_of_area']:.0f}% of the area ({o['class'].lower()}): "
                   f"{o['interpretation']}" for o in others]
        result["properties"][prop] = {
            "summary": summary,
            "advice": advice,
            "advice_text": _advice_text(advice),
            "label": cfg["label"],
            "unit": thr.unit.iloc[0],
            "mapped_area_km2": round(n * px * px / 1e6, 1),
            "mean_value": round(float(q50[valid].mean()), d),
            "min_max_value": [round(float(q50[valid].min()), d),
                              round(float(q50[valid].max()), d)],
            "dominant_class": dist_cls[0]["class"],
            "dominant_class_interpretation": dom.interpretation,
            "dominant_class_explanation": dom.explanation,
            "other_significant_classes": others,
            "class_distribution": dist_cls,
            "confidence_percent": conf_pct,
            "percent_inside_area_of_applicability": aoa_pct,
            "class_ranges_source": dom.source,
            "interpretation_source": INTERPRETATION_SOURCE,
        }
    if not result["properties"]:
        result["error"] = "No soil maps found. Run steps 3 and 4 first."
    return result


def _class_table(property_name, class_name=None):
    props = _available() if str(property_name).lower() == "all" else [_resolve(property_name)]
    if props == [None]:
        return {"error": f"Unknown property '{property_name}'. "
                         f"Available: {', '.join(PROPERTIES)} or 'all'."}
    out = {}
    for p in props:
        thr = _thresholds(p)
        rows = thr
        if class_name:
            key = str(class_name).strip().lower()
            rows = thr[thr["class"].str.lower() == key]
            if rows.empty:
                rows = thr[thr["class"].str.lower().str.contains(key, regex=False)]
            if rows.empty:
                out[p] = {"error": f"No class '{class_name}' for {p}. Classes: "
                                   f"{', '.join(thr['class'])}"}
                continue
        out[p] = {"label": PROPERTIES[p]["label"],
                  "class_ranges_source": thr.source.iloc[0],
                  "interpretation_source": INTERPRETATION_SOURCE,
                  "classes": [{"class": r["class"], "range": _range_text(r),
                               "summary": (f"{PROPERTIES[p]['label']} values of "
                                           f"{_range_text(r)} count as "
                                           f"{r['class'].lower()}"),
                               "advice_text": r.interpretation,
                               "interpretation": r.interpretation,
                               "explanation": r.explanation}
                              for _, r in rows.iterrows()]}
    return out


def _geocode(name):
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": name, "countrycodes": "ke", "format": "json", "limit": 3},
            headers={"User-Agent": "kenya-soil-dss-prototype"}, timeout=15)
        resp.raise_for_status()
        hits = resp.json()
    except Exception as e:
        return {"error": f"Geocoding failed: {e}"}
    if not hits:
        return {"error": f"No place called '{name}' found in Kenya."}
    return {"query": name,
            "matches": [{"name": h["display_name"], "lat": round(float(h["lat"]), 5),
                         "lon": round(float(h["lon"]), 5), "type": h.get("type")}
                        for h in hits]}


# ------------------------------------------------------------------ coverage
# Counties covered by the current maps. Update when new counties are mapped.
COUNTIES = ["Kakamega", "Trans Nzoia"]


def coverage():
    """Which properties are mapped, at what depth, and over which area."""
    props = _available()
    if not props:
        return {"error": "No soil maps found. Run steps 3 and 4 first."}
    with rasterio.open(MAPS / f"{props[0]}_{DEPTH}.tif") as m:
        b = rasterio.warp.transform_bounds(m.crs, "EPSG:4326", *m.bounds)
        res = abs(m.transform.a)
    return {
        "counties": COUNTIES,
        "depth": "0-30 cm",
        "resolution_m": res,
        "bounding_box": {"west": round(b[0], 4), "south": round(b[1], 4),
                         "east": round(b[2], 4), "north": round(b[3], 4)},
        "properties": [{"name": p, "label": PROPERTIES[p]["label"]} for p in props],
        "note": ("Prototype modelled from legacy soil data. Locations outside these "
                 "counties return no data. Not a substitute for a soil test or local "
                 "extension advice; no lime or fertilizer rates are given."),
    }


# Public names (the underscore versions stay for backward compatibility)
point_query = _point_query
area_summary = _area_summary
class_table = _class_table
geocode = _geocode
clean = _clean
available = _available
