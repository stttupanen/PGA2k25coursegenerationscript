#!/usr/bin/env python3
"""
osm2tgc.py - headless OSM + LiDAR -> PGA TOUR 2K25 (.course) generator.

A command-line re-implementation of the TGC-Designer-Tools workflow (2K25 fork), so a course can be
generated from a script instead of the GUI:

  1. load a flat, empty template course (e.g. Boreal.course, or a template of another theme)
  2. turn LiDAR ground points into terrain height stamps (optional)
  3. import holes and golf features from an OpenStreetMap .osm file
  4. detect trees from LiDAR vegetation points (optional) or from OSM
  5. write the .course file, then open it in the in-game editor
  6. optionally export a 3D model (GLB) and a browser viewer of the result  (--export-3d)

Feature mapping, spline construction, terrain brushes and the template constants follow
TGC-Designer-Tools by Chad Rockey and contributors and its 2K25 fork by Steve Hibbert
(Apache License 2.0). This file is a separate implementation that reuses their conventions;
it is not affiliated with HB Studios or 2K.
Contains information from OpenStreetMap (ODbL). Check the licence of your LiDAR data.

Definitions:  --definitions tgc_definitions.py supplies the tree assets per theme (normal_trees_2k / skinny_trees_2k /
trees_2k), the surface ids, brush names, theme names, the tree height-to-scale factor and the file keys
(version_tags). Use --theme to switch theme, --list-trees to see which trees will be placed.

Install:  pip install numpy scipy shapely pyproj laspy lazrs
          optional: matplotlib (--preview)

Example:
  python osm2tgc.py --osm map.osm --lidar L4132F4.laz --template Boreal.course \\
                    --definitions tgc_definitions.py --name "Vihti Golf" --out VihtiGolf.course \\
                    --preview preview.png --export-3d VihtiGolf_3D

Course coordinates: x = east, z = north, origin in the middle of the course (as in TGC-Designer-Tools).
The game's maximum course size is 2000 m x 2000 m; a warning is printed if the data is larger.

Using it anywhere in the world
  * OSM: export an area around the course (openstreetmap.org Export, JOSM, Overpass). The holes need golf=hole ways
    with ref (hole number) and ideally par, drawn from tee to green; tees, greens, fairways, bunkers, water are optional.
    Large extracts and neighbouring courses are fine: features further than --feature-radius (400 m) from the holes are
    ignored, and --hole-name-filter picks one course when several are mapped.
  * Coordinates: the course is built in the LiDAR coordinate system if that is metric (national grids, UTM); for LiDAR in
    feet or degrees, or when there is no LiDAR, it uses the UTM zone of the OSM area. Override with --epsg. If the LiDAR
    has no coordinate system you are asked for the EPSG code (or pass --lidar-epsg). Feet are converted to metres.
  * LiDAR: ground = class 2 and trees = classes 4,5 by default (--ground-class, --veg-classes). Unclassified data is
    handled by using the lowest point per 2 m cell as ground, with trees then taken from OSM. Several tiles: merge them
    with merge_laz.py or repeat --lidar.
  * Trees and look come from the template's theme and your tgc_definitions.py. Pick another theme with --theme
    (for example desert, tropical, countryside, temperate); the mix of tree types follows the theme's lists.
  * Sun: inclination from the latitude, orientation flipped in the southern hemisphere (--sun-orientation to override).
"""
import argparse, base64, copy, gzip, json, math, os, random, string, sys, time
import xml.etree.ElementTree as ET

import numpy as np
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter
from shapely import contains_xy
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

# --------------------------------------------------------------------------- constants
# 2K25 surface ids (tgc_definitions.surfaces)
S_BUNKER, S_GREEN, S_FAIRWAY, S_ROUGH, S_HEAVYROUGH, S_SURFACE1, S_SURFACE3 = 0, 1, 2, 3, 4, 7, 10
S_NONE = 11   # "no secondary surface"

TREE_ROOT = "Assets/Foliage/SpeedTree/Trees/"
CONIFERS = ([TREE_ROOT + "Scots_Pine/Prefabs/ScotsPine_Desktop0%d" % i for i in range(1, 6)] * 3 +
            [TREE_ROOT + "Generic_Conifer/Prefabs/Generic_Conifer_Desktop0%d" % i for i in range(1, 4)] * 2 +
            [TREE_ROOT + "Eastern_White_Pine/Prefabs/Eastern_White_Pine_Desktop0%d" % i for i in range(1, 4)] +
            [TREE_ROOT + "Douglas_Fir/Prefabs/DouglasFir_Desktop0%d" % i for i in range(1, 3)])
BROADLEAF = [TREE_ROOT + "European_White_Birch/Prefabs/European_White_Birch_Desktop0%d" % i for i in range(1, 4)]

HOLE_DEFAULTS = {
    "greenRadius": 0.0, "teeRadius": 0.0, "fairwayRadius": 0.0, "fairwayStart": 0.0, "fairwayEnd": 0.0,
    "fairwayNoiseScale": -1.0, "roughRadius": 0.0, "heavyRoughRadius": 0.0, "hazardGreenCount": 0.0,
    "hazardFairwayCount": 0.0, "hazardFairwayPeriod": -1.0, "teeHeight": -1.0, "teeTexture": -1,
    "name": "", "flagOffset": {"x": 0.0, "y": 0.0},
}


# --------------------------------------------------------------------------- tgc_definitions.py
FALLBACK_TAGS = {'tees': 'tees', 'pins': 'pins', 'holes': 'holes3', 'splines': 'surfaceSplines2',
                 'objects': 'placedObjects4', 'file_encoding': 'utf-16-le'}
DEF = {"module": None, "tags": dict(FALLBACK_TAGS), "scale_factor": 0.04, "brushes": {}, "themes": {}}


def load_definitions(path, course_version):
    """Load tgc_definitions.py (same file TGC-Designer-Tools uses) and apply it to this script's constants."""
    import importlib.util
    if not path:
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tgc_definitions.py")
        path = here if os.path.exists(here) else None
    if not path:
        print("No tgc_definitions.py given - using built-in defaults (pass --definitions to control trees, surfaces, themes)")
        return
    spec = importlib.util.spec_from_file_location("tgc_definitions_user", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    DEF["module"] = m
    f2s = getattr(m, "featuresToSurfaces", {})
    g = globals()
    for var, name in (("S_BUNKER", "bunker"), ("S_GREEN", "green"), ("S_FAIRWAY", "fairway"), ("S_ROUGH", "rough"),
                      ("S_HEAVYROUGH", "heavyrough"), ("S_SURFACE1", "surface1"), ("S_SURFACE3", "surface3")):
        if name in f2s:
            g[var] = f2s[name]
    tags = getattr(m, "version_tags", {}).get(course_version)
    if tags:
        DEF["tags"] = {**FALLBACK_TAGS, **tags}
    DEF["scale_factor"] = getattr(m, "DEFAULT_TREE_METERS_TO_TGC", 0.04)
    DEF["brushes"] = getattr(m, "brushes", {})
    DEF["themes"] = getattr(m, "themes", {})
    print(f"Definitions: {path}  (course version {course_version}, {len(getattr(m, 'trees_2k', []))} tree assets)")


def tree_sets(theme):
    """(normal, skinny) prefab paths for a theme id, from normal_trees_2k / skinny_trees_2k / trees_2k."""
    m = DEF["module"]
    if m is None or not hasattr(m, "trees_2k"):
        return list(BROADLEAF), list(CONIFERS)
    pick = lambda table: [m.trees_2k[i] for i in getattr(m, table, {}).get(theme, []) if 0 <= i < len(m.trees_2k)]
    return pick("normal_trees_2k"), pick("skinny_trees_2k")


# --------------------------------------------------------------------------- file format
def _dec(v): return json.loads(gzip.decompress(base64.b64decode(v)).decode("utf-16"))
def _enc(o): return gzip.compress(("\ufeff" + json.dumps(o, separators=(",", ":"))).encode(DEF["tags"]["file_encoding"]))
def unpack(path): return json.loads(gzip.decompress(open(path, "rb").read()).decode("utf-16"))
def blob_enc(o): return base64.b64encode(_enc(o)).decode()
def pack(o, path): open(path, "wb").write(_enc(o))


# --------------------------------------------------------------------------- splines
def d(a, b): return math.hypot(a[0] - b[0], a[1] - b[1])
def centroid(p): return (sum(a[0] for a in p) / len(p), sum(a[1] for a in p) / len(p))


def is_clockwise(pts):
    s = 0.0
    for i in range(len(pts)):
        s += (pts[i][0] - pts[i - 1][0]) * (pts[i][1] + pts[i - 1][1])
    return s >= 0.0


def new_spline(points, surface, path_width, handle, tight, sec=S_NONE, sec_width=0.0, closed=True, shrink=None):
    """Same construction as TGC-Designer-Tools newSpline: shrink by half the path width, then set bezier handles."""
    pts = [tuple(p) for p in points]
    if closed and len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    n = len(pts)
    cw = is_clockwise(pts) if closed else True
    if shrink is None:
        shrink = path_width / 2.0
    if closed and shrink:
        moved = []
        for i in range(n):
            p, t, nx = pts[i - 1], pts[i], pts[(i + 1) % n]
            ang = math.atan2(nx[1] - p[1], nx[0] - p[0]) - math.pi / 2.0
            if not cw:
                ang += math.pi
            moved.append((t[0] + math.cos(ang) * shrink, t[1] + math.sin(ang) * shrink))
        pts = moved
    wps = []
    r = lambda x, z: {"x": round(x, 3), "z": round(z, 3)}
    for i in range(n):
        if closed:
            p, nx = pts[i - 1], pts[(i + 1) % n]
        else:                                   # open lines: don't wrap around the ends
            p, nx = pts[max(i - 1, 0)], pts[min(i + 1, n - 1)]
        t = pts[i]
        ang = math.atan2(nx[1] - p[1], nx[0] - p[0])
        if tight:
            a1, a2 = ang - 1.1 * math.pi / 2.0, ang - 0.9 * math.pi / 2.0
            if not cw:
                a1, a2 = a2 + math.pi, a1 + math.pi
        else:
            a1, a2 = ang + math.pi, ang
        wps.append({"pointOne": r(t[0] + handle * math.cos(a1), t[1] + handle * math.sin(a1)),
                    "pointTwo": r(t[0] + handle * math.cos(a2), t[1] + handle * math.sin(a2)),
                    "waypoint": r(*t)})
    return {"surface": surface, "secondarySurface": sec, "secondaryWidth": sec_width, "waypoints": wps,
            "width": path_width, "state": 3 if closed else 0, "ClosedPath": False,
            "isClosed": closed, "isFilled": closed}


def green(p):    return new_spline(p, S_GREEN, 1.7, 0.2, True, S_HEAVYROUGH, 2.5)
def bunker(p):   return new_spline(p, S_BUNKER, 0.01, 1.0, True, S_HEAVYROUGH, 2.5)
def fairway(p):  return new_spline(p, S_FAIRWAY, 3.0, 3.0, False, S_ROUGH, 5.0)
def rough(p):    return new_spline(p, S_ROUGH, 1.7, 3.0, False)
def cartpath(p, area): return new_spline(p, S_SURFACE1, 2.0, 4.0, False, closed=area, shrink=None if area else 0.0)
def walkpath(p, area): return new_spline(p, S_SURFACE1, 1.7, 2.0, False, S_ROUGH, 0.0, closed=area, shrink=None if area else 0.0)
def water(p, area):
    if area:
        return new_spline(p, S_SURFACE3, 0.01, 0.2, True)
    return new_spline(p, S_SURFACE3, 2.0, 2.0, False, closed=False, shrink=0.0)
def placeholder(p): return new_spline(p, S_SURFACE1, 0.01, 0.2, True)     # buildings, woods


# --------------------------------------------------------------------------- LiDAR
def ask_epsg(header, osm_path):
    """Ask the user for the EPSG code of LiDAR data that has none in its header. Checks the answer."""
    from pyproj import CRS
    lon0, lat0, lon1, lat1 = None, None, None, None
    try:
        b = ET.parse(osm_path).getroot().find("bounds")
        if b is not None:
            lon0, lat0, lon1, lat1 = (float(b.get(k)) for k in ("minlon", "minlat", "maxlon", "maxlat"))
    except Exception:
        pass
    print("\nThe LiDAR file has no coordinate system (EPSG code) in its header.")
    print(f"  Its coordinates run x {header.mins[0]:.0f}..{header.maxs[0]:.0f}, y {header.mins[1]:.0f}..{header.maxs[1]:.0f}")
    print("  Examples: 3067 = ETRS-TM35FIN (Finland), 25832/25833 = ETRS89 UTM 32N/33N, 32632 = WGS 84 UTM 32N,")
    print("            27700 = British National Grid, 2056 = Swiss LV95, 6350 = NAD83 CONUS Albers")
    for attempt in range(3):
        try:
            ans = input("Enter the EPSG code of the LiDAR data (for example 3067): ").strip()
        except EOFError:
            sys.exit("No EPSG code available and no one to ask - pass it with --lidar-epsg CODE")
        ans = ans.lower().replace("epsg:", "").replace("epsg", "").strip()
        if not ans.isdigit():
            print("  Please enter a number, for example 3067.")
            continue
        try:
            crs = CRS.from_epsg(int(ans))
        except Exception:
            print(f"  EPSG:{ans} is not a known code.")
            continue
        if lon0 is not None:                                    # does the OSM area fall inside the file in this CRS?
            cx, cy = Transformer.from_crs(4326, crs, always_xy=True).transform((lon0 + lon1) / 2, (lat0 + lat1) / 2)
            m = 500.0
            if not (header.mins[0] - m <= cx <= header.maxs[0] + m and header.mins[1] - m <= cy <= header.maxs[1] + m):
                print(f"  With EPSG:{ans} ({crs.name}) the OSM area lies at x {cx:.0f}, y {cy:.0f}, outside this LiDAR file - probably the wrong code.")
                continue
        print(f"  Using EPSG:{ans} ({crs.name})")
        return int(ans)
    sys.exit("No valid EPSG code given. Run again with --lidar-epsg CODE")


def lidar_crs(files, override, osm_path=None):
    """pyproj CRS of the LiDAR data: --lidar-epsg, else the file header, else ask the user."""
    from pyproj import CRS
    if override:
        return CRS.from_epsg(override)
    import laspy
    with laspy.open(files[0]) as rd:
        header = rd.header
        try:
            crs = header.parse_crs()
        except Exception:
            crs = None
    if crs is not None:
        return crs
    return CRS.from_epsg(ask_epsg(header, osm_path))


def horizontal_crs(crs):
    subs = list(getattr(crs, "sub_crs_list", []) or [])
    return subs[0] if subs else crs


def unit_factors(crs):
    """(horizontal, vertical) metres per CRS unit. Without a vertical CRS the vertical unit is assumed equal to the horizontal one."""
    h = horizontal_crs(crs)
    try:
        hf = float(h.axis_info[0].unit_conversion_factor) if h.axis_info else 1.0
    except Exception:
        hf = 1.0
    if getattr(h, "is_geographic", False):
        hf = 1.0                                                      # degrees: vertical is nearly always metres
    subs = list(getattr(crs, "sub_crs_list", []) or [])
    if len(subs) > 1 and subs[1].axis_info:
        vf = float(subs[1].axis_info[0].unit_conversion_factor)
    else:
        vf = hf
    return hf, vf


def is_metric_projected(crs):
    h = horizontal_crs(crs)
    return bool(h.is_projected) and abs(unit_factors(crs)[0] - 1.0) < 1e-9


def osm_center_lonlat(osm_path):
    """Centre (lon, lat) of an OSM file: its <bounds>, else the mean of its nodes."""
    lons, lats = [], []
    for _, el in ET.iterparse(osm_path, events=("start",)):
        if el.tag == "bounds":
            return ((float(el.get("minlon")) + float(el.get("maxlon"))) / 2, (float(el.get("minlat")) + float(el.get("maxlat"))) / 2)
        if el.tag == "node":
            lons.append(float(el.get("lon"))); lats.append(float(el.get("lat")))
    if not lons:
        sys.exit("The OSM file has no <bounds> and no nodes")
    return float(np.mean(lons)), float(np.mean(lats))


def choose_work_crs(override_epsg, lidar, osm_path):
    """Metric CRS the course is built in: --epsg, else the LiDAR CRS if it is metric, else the UTM zone of the OSM area."""
    from pyproj import CRS
    if override_epsg:
        crs = CRS.from_epsg(override_epsg)
        print(f"Working CRS: EPSG:{override_epsg} ({crs.name}), from --epsg")
        return crs
    if lidar is not None and is_metric_projected(lidar):
        print(f"Working CRS: {lidar.name} (the LiDAR coordinate system)")
        return lidar
    lon, lat = osm_center_lonlat(osm_path)
    zone = int((lon + 180.0) // 6.0) % 60 + 1
    code = (32600 if lat >= 0 else 32700) + zone
    crs = CRS.from_epsg(code)
    why = "LiDAR is not in metres" if lidar is not None else "no LiDAR, chosen from the OSM location"
    print(f"Working CRS: EPSG:{code} ({crs.name}), {why}")
    return crs


def read_lidar(files, bbox, want_veg, lidar, work, ground_class=2, veg_classes=(4, 5), ground_any=False):
    """Read ground (and vegetation) points inside bbox (in the working CRS). Coordinates are returned in the working CRS in metres.

    ground_any=True uses every non-noise point (for LiDAR without a ground classification).
    """
    import laspy
    same = lidar == work
    to_work = None if same else Transformer.from_crs(lidar, work, always_xy=True)
    hf, vf = unit_factors(lidar)
    if same:
        lb = bbox
    else:                                                       # bounding box in LiDAR coordinates: transform the outline
        t = np.linspace(0, 1, 21)
        ox = np.concatenate([bbox[0] + (bbox[2] - bbox[0]) * t, np.full(21, bbox[2]), bbox[2] - (bbox[2] - bbox[0]) * t, np.full(21, bbox[0])])
        oy = np.concatenate([np.full(21, bbox[1]), bbox[1] + (bbox[3] - bbox[1]) * t, np.full(21, bbox[3]), bbox[3] - (bbox[3] - bbox[1]) * t])
        lx, ly = Transformer.from_crs(work, lidar, always_xy=True).transform(ox, oy)
        lb = (float(np.min(lx)), float(np.min(ly)), float(np.max(lx)), float(np.max(ly)))
    g, v = [[], [], []], [[], [], []]
    for f in files:
        with laspy.open(f) as rd:
            for ch in rd.chunk_iterator(2_000_000):
                x, y = np.asarray(ch.x), np.asarray(ch.y)
                inb = (x >= lb[0]) & (x <= lb[2]) & (y >= lb[1]) & (y <= lb[3])
                if not inb.any():
                    continue
                c, z = np.asarray(ch.classification), np.asarray(ch.z)
                gm = inb & (~np.isin(c, (7, 18)) if ground_any else (c == ground_class))
                vm = (inb & np.isin(c, veg_classes)) if want_veg else None
                for m, dst in ((gm, g), (vm, v)):
                    if m is None or not m.any():
                        continue
                    xs_, ys_ = x[m], y[m]
                    if to_work is not None:
                        xs_, ys_ = to_work.transform(xs_, ys_)
                    dst[0].append(np.asarray(xs_)); dst[1].append(np.asarray(ys_)); dst[2].append(z[m] * vf)
    cat = lambda lst: [np.concatenate(a) if a else np.array([]) for a in lst]
    return cat(g), cat(v)


def grid_ground(gx, gy, gz, res, use_min=False):
    x0, y0 = gx.min(), gy.min()
    nx, ny = int((gx.max() - x0) / res) + 1, int((gy.max() - y0) / res) + 1
    S, N = np.zeros((ny, nx)), np.zeros((ny, nx))
    ix, iy = ((gx - x0) / res).astype(int), ((gy - y0) / res).astype(int)
    if use_min:                                  # unclassified data: the lowest point in each cell approximates the ground
        S[:] = np.inf
        np.minimum.at(S, (iy, ix), gz); np.add.at(N, (iy, ix), 1)
        H = np.where(N > 0, S, np.nan)
    else:
        np.add.at(S, (iy, ix), gz); np.add.at(N, (iy, ix), 1)
        H = np.where(N > 0, S / np.maximum(N, 1), np.nan)
    idx = distance_transform_edt(np.isnan(H), return_distances=False, return_indices=True)
    return gaussian_filter(H[tuple(idx)], 1.0), x0, y0


def detect_trees(vx, vy, vz, ground_at, min_dist, min_h=3.5):
    """Canopy-height-model peaks on a 1 m grid. Returns rows of (x, y, radius, height) in the LiDAR CRS."""
    x0, y0 = vx.min(), vy.min()
    nx, ny = int(vx.max() - x0) + 1, int(vy.max() - y0) + 1
    top = np.full((ny, nx), -np.inf)
    np.maximum.at(top, ((vy - y0).astype(int), (vx - x0).astype(int)), vz)
    ys, xs = np.mgrid[0:ny, 0:nx]
    gnd = ground_at(x0 + xs + .5, y0 + ys + .5)
    chm = np.where(np.isfinite(top), top - gnd, 0.0)
    chm[chm > 40.0] = 0.0                       # stray points in the air
    sm = gaussian_filter(chm, 1.0)
    size = max(3, int(round(min_dist)) * 2 + 1)
    local = maximum_filter(chm, 3)
    peaks = (sm == maximum_filter(sm, size=size)) & (sm >= min_h * 0.8) & (local >= min_h)
    py, px = np.nonzero(peaks)
    h = local[py, px]
    r = np.clip(0.2 * h, 1.5, 4.5)
    return np.column_stack([x0 + px + .5, y0 + py + .5, r, h])


# --------------------------------------------------------------------------- 3D export
CLASS_COLORS = {0: (92, 138, 69), 1: (134, 192, 108), 2: (95, 211, 111), 3: (230, 216, 161),
                4: (63, 143, 210), 5: (154, 145, 134), 6: (76, 192, 94), 7: (63, 107, 58)}
VIEWER_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>__TITLE__ 3D</title>
<style>
:root{--bg:#cfe3f2;--panel:rgba(255,255,255,.88);--fg:#14202b;color-scheme:light;box-sizing:border-box;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0e1620;--panel:rgba(20,30,42,.88);--fg:#e6eef6;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#0e1620;--panel:rgba(20,30,42,.88);--fg:#e6eef6;color-scheme:dark}
html,body{height:100%;margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
#c{position:fixed;inset:0;width:100%;height:100%;display:block}
#ui{position:fixed;left:10px;top:calc(10px + env(safe-area-inset-top,0px));background:var(--panel);padding:10px 12px;border-radius:10px;max-width:260px;backdrop-filter:blur(6px)}
#ui h1{font-size:15px;margin:0 0 6px}#ui label{display:block;margin:4px 0}#ui select,#ui input[type=range]{width:100%}
#hint{position:fixed;left:10px;bottom:calc(10px + env(safe-area-inset-bottom,0px));background:var(--panel);padding:6px 10px;border-radius:8px;font-size:12px}
</style></head><body>
<canvas id="c"></canvas>
<div id="ui"><h1>__TITLE__</h1>
<div id="stats"></div>
<label>Hole <select id="hole"><option value="">Overview</option></select></label>
<label><input type="checkbox" id="trees" checked> Trees</label><div id="legend"></div>
<label><input type="checkbox" id="lines" checked> Hole lines</label>
<label>Height exaggeration <span id="exv">1.0x</span><input type="range" id="ex" min="1" max="4" step="0.25" value="1"></label></div>
<div id="hint">Drag to rotate, wheel or pinch to zoom, right-drag to pan</div>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
const D=__DATA__;
const b64=(s,T)=>{const bin=atob(s),u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);return new T(u.buffer)};
const H=b64(D.heights,Float32Array),CL=b64(D.classes,Uint8Array);
const nx=D.nx,nz=D.nz,res=D.res,x0=D.x0,z0=D.z0;
const renderer=new THREE.WebGLRenderer({canvas:document.getElementById('c'),antialias:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
const scene=new THREE.Scene();
const dark=matchMedia('(prefers-color-scheme: dark)').matches;
scene.background=new THREE.Color(dark?0x0e1620:0xcfe3f2);scene.fog=new THREE.Fog(scene.background,900,2600);
const cam=new THREE.PerspectiveCamera(50,1,1,6000);
const ctl=new THREE.OrbitControls(cam,renderer.domElement);ctl.maxPolarAngle=Math.PI*0.495;ctl.enableDamping=true;
scene.add(new THREE.HemisphereLight(0xffffff,0x44553a,.75));
const sun=new THREE.DirectionalLight(0xffffff,.8);sun.position.set(-300,500,200);scene.add(sun);
const group=new THREE.Group();scene.add(group);
// terrain from grid (x east, y up, -z so that north is away from the viewer)
const pos=[],col=[],idx=[],vid=new Int32Array(nx*nz).fill(-1);
for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){const k=j*nx+i;if(CL[k]===255)continue;vid[k]=pos.length/3;
 pos.push(x0+i*res,H[k],-(z0+j*res));const c=D.colors[CL[k]];col.push(c[0]/255,c[1]/255,c[2]/255)}
for(let j=0;j<nz-1;j++)for(let i=0;i<nx-1;i++){const a=vid[j*nx+i],b=vid[j*nx+i+1],c=vid[(j+1)*nx+i],d=vid[(j+1)*nx+i+1];
 if(a<0||b<0||c<0||d<0)continue;idx.push(a,b,c,b,d,c)}
const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));
g.setAttribute('color',new THREE.Float32BufferAttribute(col,3));g.setIndex(idx);g.computeVertexNormals();
const terrain=new THREE.Mesh(g,new THREE.MeshStandardMaterial({vertexColors:true,roughness:1,metalness:0,flatShading:false}));group.add(terrain);
// trees: one low-poly model per species family, instanced
const treeGroup=new THREE.Group();group.add(treeGroup);let nTrees=0;const legend=document.getElementById('legend');
const m4=new THREE.Matrix4(),q=new THREE.Quaternion(),sc=new THREE.Vector3(),pv=new THREE.Vector3();
D.families.forEach(f=>{const V=b64(f.V,Float32Array),F=b64(f.F,Uint32Array),C=b64(f.C,Uint8Array),T=b64(f.T,Float32Array);
 const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.BufferAttribute(V,3));
 const cf=new Float32Array(C.length);for(let i=0;i<C.length;i++)cf[i]=C[i]/255;geo.setAttribute('color',new THREE.BufferAttribute(cf,3));
 geo.setIndex(new THREE.BufferAttribute(F,1));geo.computeVertexNormals();
 const im=new THREE.InstancedMesh(geo,new THREE.MeshStandardMaterial({vertexColors:true,roughness:1,flatShading:true}),f.count);
 for(let t=0;t<f.count;t++){const o=t*5;pv.set(T[o],T[o+1],T[o+2]);sc.set(T[o+3],T[o+4],T[o+3]);q.setFromAxisAngle(new THREE.Vector3(0,1,0),(t*2.399)%6.283);m4.compose(pv,q,sc);im.setMatrixAt(t,m4)}
 treeGroup.add(im);nTrees+=f.count;
 const row=document.createElement('div');row.style.cssText='display:flex;gap:6px;align-items:center;font-size:12px;margin:2px 0';
 const sw=document.createElement('span');sw.style.cssText='width:10px;height:10px;border-radius:50%;flex:none;background:rgb('+f.color.join(',')+')';
 const tx=document.createElement('span');tx.textContent=f.label+'  '+f.count.toLocaleString();tx.title=Object.entries(f.prefabs).map(e=>e[0]+': '+e[1]).join('\n');
 row.append(sw,tx);legend.appendChild(row)});
// hole lines + labels
const lineGroup=new THREE.Group();group.add(lineGroup);
const sel=document.getElementById('hole');
D.holes.forEach(h=>{const pts=h.pts.map(a=>new THREE.Vector3(a[0],a[1]+3,-a[2]));
 lineGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),new THREE.LineBasicMaterial({color:0xff3b30})));
 const cv=document.createElement('canvas');cv.width=cv.height=96;const x=cv.getContext('2d');x.fillStyle='#c0261b';x.beginPath();x.arc(48,48,44,0,7);x.fill();
 x.fillStyle='#fff';x.font='bold 54px sans-serif';x.textAlign='center';x.textBaseline='middle';x.fillText(h.num,48,52);
 const sp=new THREE.Sprite(new THREE.SpriteMaterial({map:new THREE.CanvasTexture(cv),depthTest:false}));sp.scale.set(30,30,1);sp.position.copy(pts[0]).add(new THREE.Vector3(0,22,0));lineGroup.add(sp);
 const o=document.createElement('option');o.value=h.num;o.textContent='Hole '+h.num+'  par '+h.par+'  '+Math.round(h.len)+' m';sel.appendChild(o)});
document.getElementById('stats').textContent=D.holes.length+' holes, par '+D.holes.reduce((a,h)=>a+h.par,0)+', '+nTrees.toLocaleString()+' trees';
const cx=x0+nx*res/2,cz=-(z0+nz*res/2);
function overview(){ctl.target.set(cx,40,cz);cam.position.set(cx+500,520,cz+650)}
overview();
sel.onchange=()=>{if(!sel.value){overview();return}const h=D.holes.find(k=>k.num==sel.value),a=h.pts[0],e=h.pts[h.pts.length-1];
 const dx=e[0]-a[0],dz=-(e[2]-a[2]),L=Math.hypot(dx,dz)||1;ctl.target.set((a[0]+e[0])/2,(a[1]+e[1])/2,-(a[2]+e[2])/2);
 cam.position.set(a[0]-dx/L*90,a[1]+70,-a[2]-dz/L*90)};
document.getElementById('trees').onchange=e=>treeGroup.visible=e.target.checked;
document.getElementById('lines').onchange=e=>lineGroup.visible=e.target.checked;
document.getElementById('ex').oninput=e=>{group.scale.y=+e.target.value;document.getElementById('exv').textContent=(+e.target.value).toFixed(1)+'x'};
function size(){const w=innerWidth,h=innerHeight;renderer.setSize(w,h,false);cam.aspect=w/h;cam.updateProjectionMatrix()}
addEventListener('resize',size);size();
(function loop(){requestAnimationFrame(loop);ctl.update();renderer.render(scene,cam)})();
</script></body></html>"""


# one low-poly model per tree family; (key, label, name fragments in the asset path)
TREE_FAMILIES = [("birch", "European white birch", ("white_birch", "birch")), ("maple", "Red maple", ("maple",)),
                 ("spruce", "Norway spruce", ("spruce",)), ("scots", "Scots pine", ("scotspine", "scots_pine")),
                 ("whitepine", "Eastern white pine", ("white_pine",)), ("douglas", "Douglas fir", ("douglas",)),
                 ("conifer", "Conifer / cedar", ("generic_conifer", "conifer", "cedar", "cypress", "fir", "pine")),
                 ("palm", "Palm", ("palm", "coconut")),
                 ("broadleaf", "Broadleaf tree", ("elm", "oak", "aspen", "poplar", "popular", "cherry", "jungle", "afghan", "ash", "beech", "linden", "walnut", "tree")),
                 ("other", "Other tree", ())]


def tree_family(path):
    low = path.lower()
    for key, _, frags in TREE_FAMILIES:
        if any(f in low for f in frags):
            return key
    return "other"


def tree_templates():
    """Unit-size models (height 1, crown radius 1, base at y=0, glTF axes) per family: {key: (V, F, C, crown colour)}."""
    TRUNK = (92, 66, 46)

    class M:
        def __init__(self): self.v, self.f, self.c = [], [], []

        def _add(self, verts, faces, col, ref):
            o = len(self.v)
            self.v += verts; self.c += [col + (255,)] * len(verts)
            for a, b, c in faces:
                tri = [verts[a], verts[b], verts[c]]
                n = np.cross(np.subtract(tri[1], tri[0]), np.subtract(tri[2], tri[0]))
                cen = np.mean(tri, 0)
                if np.dot(n, ref(cen)) < 0:
                    b, c = c, b                                  # make the face point outward
                self.f.append((o + a, o + b, o + c))

        def prism(self, y0, y1, r, col, n=6):
            ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
            v = [(r * np.cos(t), y0, r * np.sin(t)) for t in ang] + [(r * np.cos(t), y1, r * np.sin(t)) for t in ang]
            f = [q for i in range(n) for q in ((i, (i + 1) % n, n + (i + 1) % n), (i, n + (i + 1) % n, n + i))]
            self._add(v, f, col, lambda c: (c[0], 0, c[2]))

        def cone(self, y0, y1, r, col, n=7):
            ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
            v = [(r * np.cos(t), y0, r * np.sin(t)) for t in ang] + [(0, y1, 0)]
            self._add(v, [(i, (i + 1) % n, n) for i in range(n)], col, lambda c: (c[0], 0, c[2]))

        def blob(self, cy, rx, ry, col, seg=7):
            lats = np.radians([-50, 0, 50]); ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
            v = [(0, cy - ry, 0)] + [(rx * np.cos(l) * np.cos(t), cy + ry * np.sin(l), rx * np.cos(l) * np.sin(t)) for l in lats for t in ang] + [(0, cy + ry, 0)]
            f = [(0, 1 + (i + 1) % seg, 1 + i) for i in range(seg)]
            for r_ in range(2):
                for i in range(seg):
                    a, b = 1 + r_ * seg + i, 1 + r_ * seg + (i + 1) % seg
                    f += [(a, b, b + seg), (a, b + seg, a + seg)]
            top = len(v) - 1
            f += [(top, 1 + 2 * seg + i, 1 + 2 * seg + (i + 1) % seg) for i in range(seg)]
            self._add(v, f, col, lambda c: (c[0], c[1] - cy, c[2]))

        def tiers(self, y0, n, col, top=1.0, r0=1.0):
            span = (top - y0) / n
            for k in range(n):
                self.cone(y0 + k * span * 0.85, y0 + (k + 1) * span * 1.15 + (0.0 if k < n - 1 else 0.0), r0 * (1 - k / (n + 0.5)), col)

    out = {}
    def fin(key, m, crown): out[key] = (np.array(m.v, np.float32), np.array(m.f, np.int64), np.array(m.c, np.uint8), crown)
    m = M(); m.prism(0, .5, .06, (232, 230, 222)); m.blob(.68, .85, .34, (124, 178, 82)); fin("birch", m, (124, 178, 82))
    m = M(); m.prism(0, .42, .07, TRUNK); m.blob(.66, 1.0, .34, (176, 82, 48)); fin("maple", m, (176, 82, 48))
    m = M(); m.prism(0, .12, .06, TRUNK); m.tiers(.08, 4, (28, 76, 62), r0=.85); fin("spruce", m, (28, 76, 62))
    m = M(); m.prism(0, .72, .05, (150, 100, 62)); m.blob(.84, .62, .17, (60, 104, 54)); m.blob(.7, .45, .12, (52, 94, 50)); fin("scots", m, (60, 104, 54))
    m = M(); m.prism(0, .15, .06, TRUNK); m.tiers(.12, 3, (70, 128, 74), r0=1.0); fin("whitepine", m, (70, 128, 74))
    m = M(); m.prism(0, .1, .06, TRUNK); m.tiers(.06, 4, (36, 92, 52), r0=.95); fin("douglas", m, (36, 92, 52))
    m = M(); m.prism(0, .12, .06, TRUNK); m.cone(.1, 1.0, 1.0, (48, 108, 62)); fin("conifer", m, (48, 108, 62))
    m = M(); m.prism(0, .6, .05, (130, 100, 70)); m.blob(.8, .75, .13, (80, 150, 70)); fin("palm", m, (80, 150, 70))
    m = M(); m.prism(0, .4, .07, TRUNK); m.blob(.66, 1.0, .34, (100, 150, 72)); fin("broadleaf", m, (100, 150, 72))
    m = M(); m.prism(0, .35, .06, TRUNK); m.blob(.62, .8, .3, (92, 140, 70)); fin("other", m, (92, 140, 70))
    return out


def instantiate(V, F, C, pos, scale):
    """Place a unit model at many positions: pos (n,3), scale (n,3) -> merged vertices, faces, colours."""
    n, nv = len(pos), len(V)
    verts = (V[None, :, :] * scale[:, None, :] + pos[:, None, :]).reshape(-1, 3).astype(np.float32)
    faces = (F[None, :, :] + (np.arange(n) * nv)[:, None, None]).reshape(-1, 3)
    return verts, faces, np.tile(C, (n, 1))


def vertex_normals(verts, faces):
    n = np.zeros_like(verts, dtype=np.float64)
    t = verts[faces].astype(np.float64)
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.where(ln == 0, 1, ln)).astype(np.float32)


def write_glb(path, meshes):
    """Minimal binary glTF 2.0 writer (no dependencies). meshes: [(name, verts Nx3, faces Mx3, colors Nx4 uint8)]."""
    import struct
    blob = bytearray(); views, accs, prims, nodes, gl_meshes = [], [], [], [], []

    def add(data, target, ctype, count, atype, mn=None, mx=None, normalized=False):
        while len(blob) % 4: blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": target})
        blob.extend(data)
        acc = {"bufferView": len(views) - 1, "componentType": ctype, "count": count, "type": atype}
        if mn is not None: acc["min"], acc["max"] = mn, mx
        if normalized: acc["normalized"] = True
        accs.append(acc)
        return len(accs) - 1

    for name, v, f, c in meshes:
        v = np.ascontiguousarray(v, np.float32); f = np.ascontiguousarray(f, np.uint32)
        nrm = vertex_normals(v, f.astype(np.int64))
        ai = add(f.tobytes(), 34963, 5125, f.size, "SCALAR")
        ap_ = add(v.tobytes(), 34962, 5126, len(v), "VEC3", v.min(0).tolist(), v.max(0).tolist())
        an = add(nrm.tobytes(), 34962, 5126, len(v), "VEC3")
        ac = add(np.ascontiguousarray(c, np.uint8).tobytes(), 34962, 5121, len(v), "VEC4", normalized=True)
        gl_meshes.append({"name": name, "primitives": [{"attributes": {"POSITION": ap_, "NORMAL": an, "COLOR_0": ac},
                                                        "indices": ai, "material": 0, "mode": 4}]})
        nodes.append({"mesh": len(gl_meshes) - 1, "name": name})
    doc = {"asset": {"version": "2.0", "generator": "osm2tgc"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
           "nodes": nodes, "meshes": gl_meshes, "accessors": accs, "bufferViews": views,
           "buffers": [{"byteLength": len(blob)}],
           "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 1.0},
                          "doubleSided": True}]}
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    while len(blob) % 4: blob.append(0)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(js), b"JSON")); fh.write(js)
        fh.write(struct.pack("<I4s", len(blob), b"BIN\0")); fh.write(bytes(blob))


def export_3d(prefix, name, core, elev_of, shift, polys, trees, tree_paths, built, L, res):
    minx, minz, maxx, maxz = core.bounds
    xs = np.arange(minx, maxx + res, res); zs = np.arange(minz, maxz + res, res)
    XX, ZZ = np.meshgrid(xs, zs)
    nz_, nx_ = XX.shape
    fx, fz = XX.ravel(), ZZ.ravel()
    Y = (elev_of(fx, fz) + shift).astype(np.float32)
    valid = contains_xy(core, fx, fz)
    cls = np.zeros(fx.shape, np.uint8)

    def paint(geom, c):
        x0, z0, x1, z1 = geom.bounds
        sub = np.nonzero((fx >= x0) & (fx <= x1) & (fz >= z0) & (fz <= z1))[0]
        if len(sub):
            cls[sub[contains_xy(geom, fx[sub], fz[sub])]] = c
    for p in polys["wood"]:
        if len(p) >= 4: paint(Polygon(p).buffer(0), 7)
    for p in polys["fairway"]:
        if len(p) >= 4: paint(Polygon(p).buffer(0), 1)
    for p in polys["path"]:
        if len(p) >= 2: paint(LineString(p).buffer(1.3), 5)
    for p in polys["water"]:
        if len(p) >= 4: paint(Polygon(p).buffer(0), 4)
    for p in polys["bunker"]:
        if len(p) >= 4: paint(Polygon(p).buffer(0), 3)
    for p in polys["tee"]:
        if len(p) >= 4: paint(Polygon(p).buffer(0), 6)
    for p in polys["green"]:
        if len(p) >= 4: paint(Polygon(p).buffer(0), 2)
    cls_out = np.where(valid, cls, 255).astype(np.uint8)

    # ---- GLB (glTF is Y-up, right-handed: x east, y up, -z = north)
    vid = np.full(fx.shape, -1, np.int64)
    vid[valid] = np.arange(valid.sum())
    verts = np.column_stack([fx[valid], Y[valid], -fz[valid]])
    colors = np.array([CLASS_COLORS[c] + (255,) for c in cls[valid]], np.uint8)
    I, J = np.meshgrid(np.arange(nx_ - 1), np.arange(nz_ - 1))
    a_, b_, c_, d_ = [vid[(J + dj) * nx_ + I + di].ravel() for dj, di in ((0, 0), (0, 1), (1, 0), (1, 1))]
    ok = (a_ >= 0) & (b_ >= 0) & (c_ >= 0) & (d_ >= 0)
    faces = np.vstack([np.column_stack([a_[ok], c_[ok], b_[ok]]), np.column_stack([b_[ok], c_[ok], d_[ok]])])
    tri = verts[faces]; nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    faces[nrm[:, 1] < 0] = faces[nrm[:, 1] < 0][:, ::-1]

    templates = tree_templates()
    fam = np.array([tree_family(p) for p in tree_paths]) if len(trees) else np.array([])
    gy = (elev_of(trees[:, 0], trees[:, 1]) + shift) if len(trees) else np.zeros(0)
    labels = {k: l for k, l, _ in TREE_FAMILIES}
    meshes, fam_info = [("terrain", verts, faces, colors)], []
    for key, label, _ in TREE_FAMILIES:
        sel_ = fam == key
        if not sel_.any():
            continue
        t_ = trees[sel_]
        rr = np.maximum(t_[:, 2] * 0.9, 0.8)
        pos = np.column_stack([t_[:, 0], gy[sel_], -t_[:, 1]])
        scl = np.column_stack([rr, t_[:, 3], rr])
        V, F, C, crown = templates[key]
        tv_, tf_, tc_ = instantiate(V, F, C, pos, scl)
        meshes.append((f"{label} ({int(sel_.sum())})", tv_, tf_, tc_))
        prefabs = {}
        for pth in np.array(tree_paths)[sel_]:
            nm = pth.split("/")[-1]; prefabs[nm] = prefabs.get(nm, 0) + 1
        fam_info.append({"key": key, "label": label, "count": int(sel_.sum()), "color": list(crown), "prefabs": prefabs,
                         "V": V, "F": F, "C": C, "pos": pos, "scale": scl})
    glb = prefix + ".glb"
    write_glb(glb, meshes)
    print("  tree models in 3D: " + ", ".join(f"{f['label']} {f['count']}" for f in fam_info))

    # ---- HTML viewer
    import base64 as _b
    enc = lambda arr: _b.b64encode(arr.tobytes()).decode()
    holes = []
    for num, b in sorted(built.items()):
        pts = []
        for q in b["wp"]:
            lx, lz = L(q)
            pts.append([round(lx, 1), round(float(elev_of(np.array([lx]), np.array([lz]))[0] + shift), 1), round(lz, 1)])
        holes.append({"num": num, "par": b["par"], "len": b["length"], "pts": pts})
    data = {"nx": nx_, "nz": nz_, "res": res, "x0": float(xs[0]), "z0": float(zs[0]),
            "heights": enc(np.where(valid, Y, 0).astype(np.float32)), "classes": enc(cls_out),
            "families": [{"key": f["key"], "label": f["label"], "count": f["count"], "color": f["color"], "prefabs": f["prefabs"],
                          "V": enc(f["V"].astype(np.float32)), "F": enc(f["F"].astype(np.uint32)), "C": enc(f["C"][:, :3].astype(np.uint8)),
                          "T": enc(np.column_stack([f["pos"], f["scale"][:, 0], f["scale"][:, 1]]).astype(np.float32))} for f in fam_info],
            "colors": {str(k): list(v) for k, v in CLASS_COLORS.items()}, "holes": holes}
    html = prefix + "_viewer.html"
    open(html, "w", encoding="utf-8").write(VIEWER_HTML.replace("__TITLE__", name).replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    print(f"3D export: {glb} ({os.path.getsize(glb) / 1e6:.1f} MB, {len(verts):,} vertices, {len(trees):,} trees), {html} ({os.path.getsize(html) / 1e6:.1f} MB)")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--osm", required=True)
    ap.add_argument("--template", required=True, help="flat/empty template course, e.g. Boreal.course")
    ap.add_argument("--out", help="output .course file")
    ap.add_argument("--name", default="Generated Course")
    ap.add_argument("--lidar", action="append", default=[], help="LAZ/LAS file (repeatable, optional)")
    ap.add_argument("--lidar-epsg", type=int, help="EPSG code of the LiDAR data; if omitted and the file has none, you are asked for it")
    ap.add_argument("--epsg", type=int, help="working metric CRS (default: the LiDAR CRS if metric, else the UTM zone of the OSM area)")
    ap.add_argument("--ground-class", type=int, default=2, help="LAS class of ground points (default 2)")
    ap.add_argument("--veg-classes", default="4,5", help="LAS classes used for trees, comma separated (default 4,5; use 3,4,5 to include low vegetation)")
    ap.add_argument("--feature-radius", type=float, default=400.0, help="ignore OSM features further than this from any hole, metres (default 400, 0 = keep everything)")
    ap.add_argument("--sun-orientation", type=float, help="sun orientation (default 0 north hemisphere, 180 south hemisphere)")
    ap.add_argument("--res", type=float, default=2.0, help="terrain stamp spacing in metres (default 2)")
    ap.add_argument("--smoothing", type=int, default=1, choices=[0, 1, 2, 3],
                    help="terrain brush as in TGC-Designer-Tools: 0 hard square, 1 soft square (default), 2 medium circle, 3 soft circle")
    ap.add_argument("--fine-radius", type=float, default=150.0, help="detailed terrain band around holes/features, metres")
    ap.add_argument("--full-terrain", action="store_true", help="detailed terrain over the whole data area")
    ap.add_argument("--buffer-height", type=float, default=10.0, help="lowest valid terrain ends up this high (default 10 m)")
    ap.add_argument("--trees", choices=["auto", "lidar", "osm", "polygons", "none"], default="auto")
    ap.add_argument("--tree-min-dist", type=float, default=3.0, help="LiDAR tree spacing in metres")
    ap.add_argument("--max-trees", type=int, default=12000)
    ap.add_argument("--no-paths", action="store_true", help="skip walking paths / roads")
    ap.add_argument("--hole-name-filter", help="only holes whose OSM name contains this text")
    ap.add_argument("--no-snap", action="store_true", help="use raw OSM hole end points instead of tee/green centres")
    ap.add_argument("--preview", help="write a PNG overview (needs matplotlib)")
    ap.add_argument("--export-3d", metavar="PREFIX", help="also write PREFIX.glb (terrain, surfaces, trees) and PREFIX_viewer.html")
    ap.add_argument("--model-res", type=float, default=3.0, help="3D terrain grid spacing in metres (default 3)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--definitions", help="tgc_definitions.py: trees per theme, surface ids, brushes, themes, format keys "
                                          "(default: tgc_definitions.py next to this script, else built-in values)")
    ap.add_argument("--course-version", type=int, default=25, help="key into version_tags (25 = PGA 2K25 format, default)")
    ap.add_argument("--theme", help="theme id or name from the definitions (default: the template's theme)")
    ap.add_argument("--no-tree-variety", action="store_true", help="use only the first normal tree of the theme")
    ap.add_argument("--conifer-ratio", type=float, help="share of trees taken from the theme's skinny list (default: its share of the theme's tree types)")
    ap.add_argument("--tree-scale", type=float, help="override meters-to-scale factor (default DEFAULT_TREE_METERS_TO_TGC, 0.04)")
    ap.add_argument("--list-trees", action="store_true", help="print the trees that would be used for the theme, then exit")
    ap.add_argument("--version", action="version", version="osm2tgc 2.0")
    a = ap.parse_args()
    if not a.out and not a.list_trees:
        ap.error("--out is required")
    load_definitions(a.definitions, a.course_version)
    TAG = DEF["tags"]

    rnd, nrnd = random.Random(a.seed), np.random.default_rng(a.seed)
    lidar_c = lidar_crs(a.lidar, a.lidar_epsg, a.osm) if a.lidar else None
    epsg = choose_work_crs(a.epsg, lidar_c, a.osm)
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    veg_classes = tuple(int(c) for c in a.veg_classes.split(",") if c.strip())

    # ---------------------------------------------------------------- OSM
    print("Reading OSM ...")
    root = ET.parse(a.osm).getroot()
    ids, lons, lats, tree_ids = [], [], [], []
    for n in root.iter("node"):
        ids.append(n.get("id")); lons.append(float(n.get("lon"))); lats.append(float(n.get("lat")))
        for k in n.findall("tag"):
            if k.get("k") == "natural" and k.get("v") == "tree":
                tree_ids.append(n.get("id"))
    NX, NY = tr.transform(np.array(lons), np.array(lats))
    nodes = dict(zip(ids, zip(NX.tolist(), NY.tolist())))
    tree_nodes = [nodes[i_] for i_ in tree_ids]
    del ids, lons, lats, NX, NY
    way_by_id, ways = {}, []
    for w in root.iter("way"):
        tg = {k.get("k"): k.get("v") for k in w.findall("tag")}
        refs = [n.get("ref") for n in w.findall("nd") if n.get("ref") in nodes]
        if len(refs) >= 2:
            rec = (tg, [nodes[r] for r in refs], refs[0] == refs[-1])
            way_by_id[w.get("id")] = rec
            ways.append(rec)
    rels = []          # outer rings of golf multipolygons (the original tool handles fairway and rough)
    for r in root.iter("relation"):
        tg = {k.get("k"): k.get("v") for k in r.findall("tag")}
        if tg.get("golf") in ("fairway", "rough", "bunker", "water_hazard", "lateral_water_hazard"):
            for m in r.findall("member"):
                if m.get("type") == "way" and m.get("role") == "outer" and m.get("ref") in way_by_id:
                    wt, wp, wc = way_by_id[m.get("ref")]
                    if wc and len(wp) >= 4 and "golf" not in wt:
                        rels.append(({"golf": tg["golf"]}, wp, True))

    tees = [centroid(p) for t, p, c in ways if t.get("golf") == "tee" and len(p) > 2]
    greens = [centroid(p) for t, p, c in ways if t.get("golf") == "green" and len(p) > 2]
    holes = {}
    for t, p, c in ways:
        if t.get("golf") != "hole":
            continue
        if a.hole_name_filter and a.hole_name_filter.lower() not in t.get("name", "").lower():
            continue
        try:
            par, num = int(t.get("par", -1)), int(t.get("ref", -1))
        except ValueError:
            print("  invalid par/ref on a golf=hole way, skipped:", t)
            continue
        if num <= 0:
            num = len(holes) + 1
        holes[num] = (par, p)
    if not holes:
        sys.exit("No golf=hole ways found in the OSM file")

    def nearest(pt, c, maxd):
        if not c:
            return None
        q = min(c, key=lambda z: d(pt, z))
        return q if d(pt, q) <= maxd else None

    built = {}
    for num in sorted(holes):
        par, pts = holes[num]
        if tees and greens:                      # orient tee -> green
            sc = lambda s: d(s[0], nearest(s[0], tees, 1e12)) + d(s[-1], nearest(s[-1], greens, 1e12))
            if sc(pts[::-1]) < sc(pts):
                pts = pts[::-1]
        first, last = pts[0], pts[-1]
        if not a.no_snap:
            first = nearest(first, tees, 45) or first
            last = nearest(last, greens, 45) or last
        mid = pts[1:-1]
        ln = LineString([first, last]) if first != last else None
        if mid and ln is not None:               # the game keeps one bend: use the node furthest from the tee-green line
            bend = max(mid, key=lambda q: ln.distance(Point(q)))
        else:
            bend = ((first[0] + last[0]) / 2, (first[1] + last[1]) / 2)
        wp = [first, bend, last]
        built[num] = {"par": par, "wp": wp, "length": d(wp[0], wp[1]) + d(wp[1], wp[2])}
    print(f"  {len(built)} holes, par {sum(max(h['par'], 0) for h in built.values())}")

    allp = [p for h in built.values() for p in h["wp"]]          # the course is centred on its holes (an OSM file may hold much more)
    cx = (min(p[0] for p in allp) + max(p[0] for p in allp)) / 2
    cy = (min(p[1] for p in allp) + max(p[1] for p in allp)) / 2
    ext_x = max(p[0] for p in allp) - min(p[0] for p in allp)
    ext_z = max(p[1] for p in allp) - min(p[1] for p in allp)
    if ext_x > 2000 or ext_z > 2000:
        print(f"  WARNING: course is {ext_x:.0f} x {ext_z:.0f} m; the game maximum is 2000 x 2000 m")
    L = lambda p: (p[0] - cx, p[1] - cy)
    lat0 = Transformer.from_crs(epsg, 4326, always_xy=True).transform(cx, cy)[1]
    hole_union = unary_union([LineString([L(q) for q in h["wp"]]) for h in built.values()])
    skipped_far = 0

    # ---------------------------------------------------------------- features -> splines
    splines, polys = [], {k: [] for k in ("fairway", "green", "bunker", "water", "path", "wood", "tee")}
    for t, p, c in ways + rels:
        g, nat, hw, ww, bld = t.get("golf"), t.get("natural"), t.get("highway"), t.get("waterway"), t.get("building")
        lp = [L(q) for q in p]
        area = t.get("area") == "yes" or c
        if a.feature_radius > 0 and len(lp) >= 2:                  # ignore other courses / the rest of a large OSM extract
            geom = Polygon(lp).buffer(0) if (c and len(lp) >= 4) else LineString(lp)
            if geom.is_empty:
                geom = LineString(lp)
            if hole_union.distance(geom) > a.feature_radius:
                skipped_far += 1
                continue
        if g is not None:
            if g == "green":
                splines.append(green(lp)); polys["green"].append(lp)
            elif g == "tee":
                splines.append(green(lp)); polys["tee"].append(lp)
            elif g == "bunker":
                splines.append(bunker(lp)); polys["bunker"].append(lp)
            elif g in ("fairway", "driving_range"):
                splines.append(fairway(lp)); polys["fairway"].append(lp)
            elif g == "rough":
                splines.append(rough(lp))
            elif g in ("water_hazard", "lateral_water_hazard"):
                splines.append(water(lp, True)); polys["water"].append(lp)
            elif g == "cartpath":
                splines.append(cartpath(lp, area)); polys["path"].append(lp)
            elif g == "path" and not a.no_paths:
                splines.append(walkpath(lp, area))
            elif g == "clubhouse":
                splines.append(placeholder(lp))
        elif ww is not None:
            splines.append(water(lp, area)); (polys["water"] if area else polys["path"]).append(lp)
        elif bld is not None:
            if c: splines.append(placeholder(lp))
        elif nat == "wood" or t.get("landuse") == "forest":
            if c and len(lp) >= 4:
                splines.append(placeholder(lp)); polys["wood"].append(lp)
        elif nat == "water" and c and len(lp) >= 4:          # extension: ponds not tagged golf=water_hazard
            splines.append(water(lp, True)); polys["water"].append(lp)
        elif hw is not None and hw not in ("proposed", "construction") and not a.no_paths:
            if t.get("golf_cart") not in (None, "no"):
                splines.append(cartpath(lp, area))
            elif t.get("foot") != "no" and hw not in ("motorway", "motorway_link", "trunk", "trunk_link"):
                splines.append(walkpath(lp, area))
    print(f"  splines: {len(splines)}  ({', '.join(f'{k} {len(v)}' for k, v in polys.items() if v)})"
          + (f", {skipped_far} features further than {a.feature_radius:.0f} m from the holes ignored" if skipped_far else ""))

    # ---------------------------------------------------------------- terrain
    hole_lines = [LineString([L(q) for q in h["wp"]]) for h in built.values()]
    shapes = [Polygon(p).buffer(0) for k in ("fairway", "green", "tee", "bunker", "water") for p in polys[k] if len(p) >= 4]
    core = unary_union([l.buffer(a.fine_radius) for l in hole_lines] + [s.buffer(40) for s in shapes])
    minx, minz, maxx, maxz = core.bounds
    pad = 100.0
    veg_trees, ground = None, None
    want_veg = a.trees in ("auto", "lidar") and bool(a.lidar)
    if a.lidar:
        print("Reading LiDAR ...")
        bbox = (minx + cx - pad, minz + cy - pad, maxx + cx + pad, maxz + cy + pad)
        (gx, gy, gz), (vx, vy, vz) = read_lidar(a.lidar, bbox, want_veg, lidar_c, epsg, a.ground_class, veg_classes)
        use_min = False
        if len(gx) == 0:
            print(f"  no points with class {a.ground_class} (ground) in the course area - using the lowest point per 2 m cell as ground")
            (gx, gy, gz), _ = read_lidar(a.lidar, bbox, False, lidar_c, epsg, ground_any=True)
            use_min, want_veg, vx = True, False, np.array([])
        if len(gx) == 0:
            print("  WARNING: no LiDAR points inside the course area - terrain will be flat. Check that the LiDAR covers the OSM area.")
        else:
            print(f"  ground points {len(gx):,}   vegetation points {len(vx):,}")
            H, hx0, hy0 = grid_ground(gx, gy, gz, 2.0, use_min)
            gxs, gys = hx0 + np.arange(H.shape[1]) * 2.0, hy0 + np.arange(H.shape[0]) * 2.0
            itp = RegularGridInterpolator((gys, gxs), H, bounds_error=False, fill_value=None)
            ground = lambda x, y: itp(np.stack([np.clip(y, gys[0], gys[-1]), np.clip(x, gxs[0], gxs[-1])], -1))   # working-CRS metres
            if want_veg and len(vx) > 100:
                veg_trees = detect_trees(vx, vy, vz, ground, a.tree_min_dist)
                print(f"  LiDAR trees found: {len(veg_trees):,}")
            elif want_veg:
                print(f"  no vegetation points (classes {','.join(map(str, veg_classes))}) - trees will come from OSM instead")
    elev_of = (lambda x, z: ground(x + cx, z + cy)) if ground else (lambda x, z: np.full(np.shape(x), a.buffer_height))

    brush = {0: (72, 1.0), 1: (15, 4.0), 2: (9, 3.0), 3: (10, 3.0)}[a.smoothing]
    if DEF["brushes"] and brush[0] not in DEF["brushes"]:
        sys.exit(f"Brush {brush[0]} is not in the definitions' brushes table")
    print(f"  terrain brush {brush[0]} ({DEF['brushes'].get(brush[0], '?')}), scale {brush[1] * a.res:g}")

    def stamp(x, z, v, typ, sc):
        return {"tool": 0, "position": {"x": float(x), "y": "-Infinity", "z": float(z)}, "rotation": {"x": 0.0, "y": 0.0, "z": 0.0},
                "_orientation": 0.0, "scale": {"x": sc, "y": 1.0, "z": sc}, "type": typ, "value": float(v), "holeId": -1,
                "radius": 0.0, "orientation": 0.0}

    ext = 64
    cxs = np.arange(math.floor((minx - ext) / 16) * 16, maxx + ext, 16.0)
    czs = np.arange(math.floor((minz - ext) / 16) * 16, maxz + ext, 16.0)
    CX, CZ = [m.ravel() for m in np.meshgrid(cxs, czs)]
    fxs = np.arange(math.floor(minx / a.res) * a.res, maxx, a.res)
    fzs = np.arange(math.floor(minz / a.res) * a.res, maxz, a.res)
    FX, FZ = [m.ravel() for m in np.meshgrid(fxs, fzs)]
    if not a.full_terrain:
        keep = contains_xy(core, FX, FZ); FX, FZ = FX[keep], FZ[keep]
    cv, fv = np.round(elev_of(CX, CZ), 3), np.round(elev_of(FX, FZ), 3)

    # automatic elevation shift as in TGC-Designer-Tools (elevate_terrain): lowest valid point + buffer; drop stamps below -2 m
    shift = 0.0
    if ground is not None:
        vals = np.concatenate([cv, fv])
        s = np.sort(vals); gr = np.gradient(s); half = round(len(vals) / 2)
        thr = min(0.015, (np.median(gr[:half]) + gr[:half].max()) / 2.0)
        idx = np.where(gr[:half] > thr)[0]
        if len(idx):
            shift = -float(s[idx[-1] + 1:].min()) + a.buffer_height
        print(f"  terrain {vals.min():.1f}..{vals.max():.1f} m, shifting by {shift:+.1f} m")
    cv, fv = cv + shift, fv + shift
    height = [stamp(x, z, v, 10, 40.0) for x, z, v in zip(CX, CZ, cv) if v >= -2.0]
    height += [stamp(x, z, v, brush[0], brush[1] * a.res) for x, z, v in zip(FX, FZ, fv) if v >= -2.0]
    print(f"  height stamps: {len(height):,}")

    # ---------------------------------------------------------------- trees
    tpl = unpack(a.template)
    cd = _dec(tpl["binaryData"]["CourseDescription"])
    md = _dec(tpl["binaryData"]["CourseMetadata"])
    theme = cd.get("theme")
    if a.theme:
        by_name = {v: k for k, v in DEF["themes"].items()}
        theme = int(a.theme) if a.theme.isdigit() else by_name.get(a.theme.lower())
        if theme is None:
            sys.exit(f"Unknown theme '{a.theme}'. Known: {DEF['themes']}")
        cd["theme"] = theme
    normal, skinny = tree_sets(theme)
    if not normal and not skinny:
        print(f"  WARNING: no trees defined for theme {theme} ({DEF['themes'].get(theme, '?')}) - pass --definitions with tree lists for it. Using built-in boreal trees")
        normal, skinny = list(BROADLEAF), list(CONIFERS)
    scale_factor = a.tree_scale or DEF["scale_factor"]
    conifer_ratio = a.conifer_ratio if a.conifer_ratio is not None else (len(skinny) / max(len(normal) + len(skinny), 1))
    conifer_ratio = float(np.clip(conifer_ratio, 0.0, 1.0)) if (normal and skinny) else (1.0 if skinny else 0.0)
    print(f"  theme {theme} ({DEF['themes'].get(theme, '?')}): {len(normal)} normal + {len(skinny)} skinny tree types, scale {scale_factor} per metre, skinny share {conifer_ratio:.2f}")
    if a.list_trees:
        for t_ in normal: print("  normal :", t_.split("/")[-1])
        for t_ in skinny: print("  skinny :", t_.split("/")[-1])
        sys.exit(0)
    mode = a.trees
    if mode == "auto":
        mode = "lidar" if veg_trees is not None and len(veg_trees) else ("osm" if tree_nodes else ("polygons" if polys["wood"] else "none"))
    cand = []                                    # (x, z, radius, height) in course coordinates
    if mode == "lidar" and veg_trees is not None:
        cand = [(x - cx, y - cy, r, h) for x, y, r, h in veg_trees]
    elif mode == "osm":
        cand = [(p[0] - cx, p[1] - cy, 3.0, 10.0) for p in tree_nodes]
    elif mode == "polygons" and polys["wood"]:
        wood = unary_union([Polygon(p).buffer(0) for p in polys["wood"] if len(p) >= 4])
        sp = 7.0
        x0, z0, x1, z1 = wood.bounds
        GX, GZ = [m.ravel() for m in np.meshgrid(np.arange(x0, x1, sp), np.arange(z0, z1, sp))]
        GX = GX + nrnd.uniform(-2.4, 2.4, GX.size); GZ = GZ + nrnd.uniform(-2.4, 2.4, GZ.size)
        mm = contains_xy(wood, GX, GZ)
        cand = [(x, z, 3.0, 12.0 * nrnd.uniform(0.6, 1.2)) for x, z in zip(GX[mm], GZ[mm])]
    arr = np.zeros((0, 4))
    kinds = []
    tree_paths = []
    placed = []
    if cand:
        arr = np.array(cand)
        avoid = unary_union([Polygon(p).buffer(0).buffer(2) for k in ("fairway", "green", "tee", "bunker", "water") for p in polys[k] if len(p) >= 4] +
                            [LineString(p).buffer(3) for p in polys["path"] if len(p) >= 2] + [l.buffer(6) for l in hole_lines])
        inside = ((arr[:, 0] > cxs.min() + 8) & (arr[:, 0] < cxs.max() - 8) &
                  (arr[:, 1] > czs.min() + 8) & (arr[:, 1] < czs.max() - 8))      # only where terrain stamps exist
        arr = arr[inside & ~contains_xy(avoid, arr[:, 0], arr[:, 1])]
        if len(arr) > a.max_trees:
            arr = arr[nrnd.choice(len(arr), a.max_trees, replace=False)]
            print(f"  trees thinned to --max-trees {a.max_trees}")
        by = {}
        for x, z, r, h in arr:
            skinny_pick = bool(skinny) and (not normal or nrnd.random() < conifer_ratio)
            pool = skinny if skinny_pick else normal
            kinds.append(1 if skinny_pick else 0)
            if a.no_tree_variety:
                pool = pool[:1]
            path = pool[int(nrnd.integers(len(pool)))]
            tree_paths.append(path)
            hs = float(np.clip(h * scale_factor * nrnd.uniform(0.9, 1.1), 0.3, 1.6))     # real height (m) -> TGC scale
            rs = float(np.clip(hs * nrnd.uniform(0.85, 1.15), 0.3, 1.6))
            by.setdefault(path, []).append({
                "position": {"x": round(float(x), 3), "y": "-Infinity", "z": round(float(z), 3)},
                "rotation": {"x": 0.0, "y": int(nrnd.integers(0, 359)), "z": 0.0},
                "scale": {"x": round(rs, 3), "y": round(hs, 3), "z": round(rs, 3)}})
        placed = [{"Key": {"path": p}, "Value": {"items": it, "clusters": []}} for p, it in by.items()]
        print(f"  trees ({mode}): {len(arr):,}")

    # ---------------------------------------------------------------- assemble
    # template constants as set by the original tool: hole sizes zero so nothing is auto-generated over the OSM shapes
    cd.update(flattenFairways=False, flattenGreens=False, greenSpeed=0.136312455, greenFirmness=0.20308432,
              roughRadius=0.0, heavyRoughRadius=0.0, fairwayRadius=0.0, greenRadius=0.0, teeRadius=0.0,
              hazardGreenCount=0.0, hazardFairwayCount=0.0,
              sunOrientation=a.sun_orientation if a.sun_orientation is not None else (0.0 if lat0 >= 0 else 180.0))
    alat = abs(lat0)                                                  # same formula as the original tool, mirrored for the southern hemisphere
    cd["sunInclination"] = (90.0 - alat + 23.5) if alat >= 23.5 else 90.0 - alat
    Vp = lambda p: {"x": round(L(p)[0], 3), "y": 0.0, "z": round(L(p)[1], 3)}
    cd[TAG["holes"]] = []
    for num in sorted(built):
        b = built[num]
        h = copy.deepcopy(HOLE_DEFAULTS)
        h.update(waypoints=[Vp(p) for p in b["wp"]], **{TAG["tees"]: [{"position": Vp(b["wp"][0])}],
                 TAG["pins"]: [{"position": {"x": 0.0, "y": 0.0, "z": 0.0}}]},
                 greenSeed=rnd.randint(1, 2**31 - 1), fairwaySeed=rnd.randint(1, 2**31 - 1),
                 creatorDefinedPar=b["par"], par=b["par"] if b["par"] > 0 else 4)
        cd[TAG["holes"]].append(h)
    pars = [x["par"] for x in cd[TAG["holes"]]]
    cid = "offlineSave" + "".join(rnd.choice(string.ascii_lowercase + string.digits) for _ in range(13))
    ts = int(time.time() * 1000)
    cd.update(name=a.name, _id=cid, timeStamp=ts, holeCount=len(pars), par3Count=pars.count(3), par4Count=pars.count(4),
              par5Count=pars.count(5), seed=rnd.randint(1, 2**31 - 1), courseSeed=rnd.randint(1, 2**31 - 1),
              height=height, terrainHeight=[], **{TAG["splines"]: splines, TAG["objects"]: placed})
    md.update(name=a.name, courseId=cid, _id=cid + "-Meta", timeStamp=ts)    # the game fills in pars/lengths itself
    tpl["binaryData"]["CourseDescription"] = blob_enc(cd)
    tpl["binaryData"]["CourseMetadata"] = blob_enc(md)
    pack(tpl, a.out)
    chk = _dec(unpack(a.out)["binaryData"]["CourseDescription"])
    assert len(chk[TAG["holes"]]) == len(pars) and len(chk["height"]) == len(height)
    print(f"Wrote {a.out}  ({os.path.getsize(a.out) / 1e6:.1f} MB)  {len(pars)} holes, par {sum(pars)}")

    if a.export_3d:
        export_3d(a.export_3d, a.name, core, elev_of, shift, polys, arr, tree_paths, built, L, a.model_res)

    # ---------------------------------------------------------------- preview
    if a.preview:
        try:
            import matplotlib; matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed - preview skipped"); return
        fig, ax = plt.subplots(figsize=(11, 10)); ax.set_aspect("equal")
        if ground is not None:
            XX, ZZ = np.meshgrid(np.arange(minx, maxx, 6.0), np.arange(minz, maxz, 6.0))
            ax.contourf(XX, ZZ, elev_of(XX, ZZ) + shift, 30, cmap="terrain", alpha=0.55)
        sty = {"fairway": "#7bc96f", "green": "#2e9e3c", "tee": "#1f6e2b", "bunker": "#e8d9a0", "water": "#4aa3df"}
        for k, c in sty.items():
            for p in polys[k]:
                ax.fill([q[0] for q in p], [q[1] for q in p], color=c, ec="k", lw=0.3)
        for p in polys["path"]:
            ax.plot([q[0] for q in p], [q[1] for q in p], color="#888", lw=0.8)
        if len(arr):
            ax.scatter(arr[:, 0], arr[:, 1], s=1.5, c="#14502a", alpha=0.5)
        for num, b in sorted(built.items()):
            xs_ = [L(q)[0] for q in b["wp"]]; zs_ = [L(q)[1] for q in b["wp"]]
            ax.plot(xs_, zs_, "r-", lw=1); ax.text(xs_[0], zs_[0], str(num), fontsize=9, weight="bold", color="darkred")
        ax.set_title(f"{a.name}: {len(pars)} holes, par {sum(pars)}")
        fig.savefig(a.preview, dpi=110, bbox_inches="tight"); print("Preview:", a.preview)


if __name__ == "__main__":
    main()
