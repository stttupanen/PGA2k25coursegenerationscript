"""
merge_laz.py - merge LAS/LAZ tiles into one file that covers the same area as an OSM file.

Works for any area of the world:
  * the area is the <bounds> of the OSM file (in lon/lat), converted to the coordinate system of each tile
  * tiles may be in different coordinate systems (UTM zones, national grids, feet): points are converted
    into the coordinate system of the first tile, heights too if the vertical units differ
  * tiles may have different point formats / LAS versions: the attributes they share are copied
  * a tile without a coordinate system gets the one given with --epsg, or the one of the first tile
  * tiles are read in chunks and tiles outside the area are skipped, so large datasets are fine

Install:  pip install numpy pyproj laspy lazrs

Usage:  python merge_laz.py [osm_file] [input_folder] [output_file] [options]
  python merge_laz.py map.osm input_laz merged.laz
  python merge_laz.py map.osm tiles/ merged.laz --margin 50 --dedupe --recursive
Options: --margin METRES  --epsg CODE  --dedupe  --recursive  --chunk N
"""
import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import laspy
import numpy as np
from pyproj import CRS, Transformer

# ---- defaults (can be changed on the command line) ----
INPUT_FOLDER = r"input_laz"
OSM_FILE = r"map.osm"
OUTPUT_FILE = "merged.laz"
MARGIN = 0.0            # extra metres around the OSM area (0 = exactly the OSM bounds)
CHUNK_SIZE = 2_000_000  # points read at a time, keeps memory use low


# --------------------------------------------------------------------------- coordinate systems
def clean_wkt(text):
    """Some LAZ writers store the WKT as a quoted string with escaped quotes; undo that."""
    text = text.replace("\x00", "").strip()
    if len(text) > 1 and text[0] == text[-1] == '"':
        text = text[1:-1]
    return text.replace('\\"', '"').strip()


def crs_from_header(header):
    """pyproj CRS stored in a LAS/LAZ header, or None. Tolerates malformed WKT; falls back to an EPSG code found inside it."""
    try:
        crs = header.parse_crs()
        if crs is not None:
            return crs
    except Exception:
        pass
    for v in header.vlrs:
        if getattr(v, "record_id", None) != 2112:                    # OGC WKT coordinate system record
            continue
        raw = getattr(v, "string", None)
        if raw is None:
            raw = bytes(getattr(v, "record_data", b"")).decode("utf-8", "ignore")
        text = clean_wkt(raw)
        try:
            return CRS.from_wkt(text)
        except Exception:
            pass
        for code in re.findall(r'AUTHORITY\["EPSG","(\d+)"\]', text):  # e.g. the projected part of a compound CRS
            try:
                c = CRS.from_epsg(int(code))
                if c.is_projected:
                    print(f"  WKT in the header could not be parsed; using EPSG:{code} ({c.name}) found in it")
                    return c
            except Exception:
                continue
    return None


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
        hf = 1.0                                                      # degrees: heights are nearly always metres
    subs = list(getattr(crs, "sub_crs_list", []) or [])
    vf = float(subs[1].axis_info[0].unit_conversion_factor) if len(subs) > 1 and subs[1].axis_info else hf
    return hf, vf


def ask_epsg(header, extent, source):
    """Ask for the EPSG code of data without a coordinate system; checks that the OSM area falls inside the data."""
    lon0, lat0, lon1, lat1 = extent
    print(f"\n{source} has no coordinate system (EPSG code) in its header.")
    print(f"  Its coordinates run x {header.mins[0]:.0f}..{header.maxs[0]:.0f}, y {header.mins[1]:.0f}..{header.maxs[1]:.0f}")
    print("  Examples: 3067 = ETRS-TM35FIN (Finland), 3301 = Estonia, 25832/25833 = ETRS89 UTM 32N/33N,")
    print("            32632 = WGS 84 UTM 32N, 27700 = British National Grid, 2056 = Swiss LV95, 6350 = NAD83 CONUS Albers")
    for _ in range(3):
        try:
            ans = input("Enter the EPSG code of the LiDAR data (for example 3067): ").strip()
        except EOFError:
            sys.exit("No EPSG code available and no one to ask - pass it with --epsg CODE")
        ans = ans.lower().replace("epsg:", "").replace("epsg", "").strip()
        if not ans.isdigit():
            print("  Please enter a number, for example 3067.")
            continue
        try:
            crs = CRS.from_epsg(int(ans))
        except Exception:
            print(f"  EPSG:{ans} is not a known code.")
            continue
        cx, cy = Transformer.from_crs(4326, horizontal_crs(crs), always_xy=True).transform((lon0 + lon1) / 2, (lat0 + lat1) / 2)
        if not (header.mins[0] - 500 <= cx <= header.maxs[0] + 500 and header.mins[1] - 500 <= cy <= header.maxs[1] + 500):
            print(f"  With EPSG:{ans} ({crs.name}) the OSM area lies at x {cx:.0f}, y {cy:.0f}, outside this file - probably the wrong code.")
            continue
        print(f"  Using EPSG:{ans} ({crs.name})")
        return crs
    sys.exit("No valid EPSG code given. Run again with --epsg CODE")


# --------------------------------------------------------------------------- OSM area
def osm_extent(osm_file):
    """(min_lon, min_lat, max_lon, max_lat) from <bounds>, else from the nodes."""
    lons, lats = [], []
    for _, el in ET.iterparse(osm_file, events=("start",)):
        if el.tag == "bounds":
            return (float(el.get("minlon")), float(el.get("minlat")), float(el.get("maxlon")), float(el.get("maxlat")))
        if el.tag == "node":
            lons.append(float(el.get("lon"))); lats.append(float(el.get("lat")))
    if not lons:
        raise ValueError(f"{osm_file} has neither <bounds> nor nodes")
    return min(lons), min(lats), max(lons), max(lats)


def area_outline(extent, margin):
    """Outline of the OSM rectangle as lon/lat points, grown by `margin` metres whatever the units of the LiDAR."""
    lon0, lat0, lon1, lat1 = extent
    if margin:
        dlat = margin / 111_320.0
        dlon = margin / (111_320.0 * max(np.cos(np.radians((lat0 + lat1) / 2)), 0.01))
        lon0, lon1, lat0, lat1 = lon0 - dlon, lon1 + dlon, lat0 - dlat, lat1 + dlat
    t = np.linspace(0, 1, 21)
    lons = np.concatenate([lon0 + (lon1 - lon0) * t, np.full(21, lon1), lon1 - (lon1 - lon0) * t, np.full(21, lon0)])
    lats = np.concatenate([np.full(21, lat0), lat0 + (lat1 - lat0) * t, np.full(21, lat1), lat1 - (lat1 - lat0) * t])
    return lons, lats


def box_in(crs, lons, lats):
    """(xmin, xmax, ymin, ymax) of the outline in the horizontal part of `crs`."""
    x, y = Transformer.from_crs(4326, horizontal_crs(crs), always_xy=True).transform(lons, lats)
    return float(np.min(x)), float(np.max(x)), float(np.min(y)), float(np.max(y))


# --------------------------------------------------------------------------- merging
def find_files(path, recursive=False):
    p = Path(path)
    if p.is_file():
        return [str(p)]
    it = p.rglob("*") if recursive else p.glob("*")
    return sorted(str(f) for f in it if f.is_file() and f.suffix.lower() in (".laz", ".las"))


def merge_laz_files(input_files, output_file, osm_file, margin=MARGIN, epsg=None, dedupe=False, chunk_size=CHUNK_SIZE):
    """
    Merge multiple LAS/LAZ files into one, keeping only the points that lie
    inside the area covered by the OSM file.
    """
    if not input_files:
        raise ValueError("No input files provided")
    out_path = Path(output_file).resolve()
    input_files = [f for f in input_files if Path(f).resolve() != out_path]

    extent = osm_extent(osm_file)
    print(f"OSM area ({osm_file}): lon {extent[0]:.6f}..{extent[2]:.6f}, lat {extent[1]:.6f}..{extent[3]:.6f}"
          + (f", plus {margin:g} m margin" if margin else ""))
    lons, lats = area_outline(extent, margin)

    # ---- read all headers
    tiles = []
    for f in input_files:
        with laspy.open(f) as rd:
            h = rd.header
            tiles.append({"file": f, "header": h, "crs": crs_from_header(h)})
    template = tiles[0]["header"]

    # ---- output coordinate system = first tile's
    forced = CRS.from_epsg(epsg) if epsg else None
    out_crs = tiles[0]["crs"] or forced
    if out_crs is None:
        out_crs = ask_epsg(template, extent, Path(tiles[0]["file"]).name)
    for t in tiles:
        if t["crs"] is None:
            t["crs"] = forced or out_crs
            print(f"  {Path(t['file']).name} has no coordinate system, assuming {horizontal_crs(t['crs']).name}")
    out_h = horizontal_crs(out_crs)
    out_hf, out_vf = unit_factors(out_crs)
    oxmin, oxmax, oymin, oymax = box_in(out_crs, lons, lats)
    print(f"Output coordinate system: {out_h.name}")
    print(f"  area x {oxmin:.1f}..{oxmax:.1f}, y {oymin:.1f}..{oymax:.1f} ({(oxmax - oxmin) * out_hf:.0f} x {(oymax - oymin) * out_hf:.0f} m)")

    # ---- output header: first tile's format; finest scale of all tiles; offsets near the area
    out_header = template.copy()
    out_header.partial_reset()                  # new file: forget old point count and bounds
    out_header.scales = np.min([t["header"].scales for t in tiles], axis=0)
    out_header.offsets = np.array([np.floor(oxmin), np.floor(oymin), template.offsets[2]])
    out_dims = [d for d in out_header.point_format.dimension_names if d not in ("X", "Y", "Z")]

    writer, total, used = None, 0, 0
    try:
        for t in tiles:
            f, h, crs = t["file"], t["header"], t["crs"]
            name = Path(f).name
            tile_h = horizontal_crs(crs)
            txmin, txmax, tymin, tymax = box_in(crs, lons, lats)
            # skip tiles that do not touch the area, without reading them
            if h.maxs[0] < txmin or h.mins[0] > txmax or h.maxs[1] < tymin or h.mins[1] > tymax:
                print(f"Skipping {name} (outside the OSM area)")
                continue
            same = tile_h == out_h
            to_out = None if same else Transformer.from_crs(tile_h, out_h, always_xy=True)
            zfac = unit_factors(crs)[1] / out_vf        # tile height units -> output height units
            src_dims = set(h.point_format.dimension_names)
            lost = sorted(src_dims - set(out_dims) - {"X", "Y", "Z"})
            filled = sorted(set(out_dims) - src_dims - ({"scan_angle_rank"} if "scan_angle" in src_dims else set()))
            note = []
            if h.point_format.id != template.point_format.id:
                note.append(f"point format {h.point_format.id} converted to {template.point_format.id}")
            if lost: note.append("not in output format: " + ", ".join(lost))
            if filled: note.append("set to 0: " + ", ".join(filled))
            if not same: note.append("coordinates converted")
            print(f"Reading {name}" + (f"  ({'; '.join(note)})" if note else ""))

            kept = 0
            with laspy.open(f) as rd:
                for chunk in rd.chunk_iterator(chunk_size):
                    x, y = np.asarray(chunk.x), np.asarray(chunk.y)
                    inside = (x >= txmin) & (x <= txmax) & (y >= tymin) & (y <= tymax)
                    if not inside.any():
                        continue
                    xs, ys, zs = x[inside], y[inside], np.asarray(chunk.z)[inside] * zfac
                    if to_out is not None:
                        xs, ys = to_out.transform(xs, ys)
                        xs, ys = np.asarray(xs), np.asarray(ys)
                        ok = (xs >= oxmin) & (xs <= oxmax) & (ys >= oymin) & (ys <= oymax)   # exact area in the output system
                    else:
                        ok = np.ones(len(xs), bool)
                    if not ok.any():
                        continue
                    sel = np.nonzero(inside)[0][ok]

                    if writer is None:
                        print(f"Writing merged file: {output_file}")
                        writer = laspy.open(output_file, mode="w", header=out_header)

                    points = laspy.ScaleAwarePointRecord.zeros(len(sel), header=out_header)
                    for dim in out_dims:                # copy every attribute both formats have
                        if dim in src_dims:
                            vals = chunk[dim][sel]
                            if dim in ("return_number", "number_of_returns") and out_header.point_format.id < 6:
                                vals = np.minimum(vals, 7)      # legacy formats have 3 bits for these
                            points[dim] = vals
                    if "scan_angle_rank" in out_dims and "scan_angle_rank" not in src_dims and "scan_angle" in src_dims:
                        points["scan_angle_rank"] = np.clip(np.round(chunk["scan_angle"][sel] * 0.006), -90, 90)   # 0.006 degree units -> whole degrees
                    points.x, points.y, points.z = xs[ok], ys[ok], zs[ok]
                    writer.write_points(points)
                    kept += int(len(sel))

            print(f"  {kept:,} of {h.point_count:,} points inside the OSM area")
            total += kept
            used += kept > 0
    finally:
        if writer is not None:
            writer.close()

    if writer is None:
        raise ValueError("No LiDAR points fall inside the OSM area. "
                         "Check that the LAZ files cover the area of the OSM file and the coordinate system is right.")

    if dedupe:                                  # tiles often overlap at their edges: drop points that are exactly equal
        las = laspy.read(output_file)
        key = np.stack([las.X, las.Y, las.Z], axis=1)
        order = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
        ks = key[order]
        first = np.ones(len(ks), bool)
        first[1:] = np.any(ks[1:] != ks[:-1], axis=1)
        keep = np.sort(order[first])
        removed = len(key) - len(keep)
        if removed:
            las.points = las.points[keep]
            las.write(output_file)
        print(f"  removed {removed:,} duplicate points")
        total -= removed

    print(f"Done. Merged {used} of {len(tiles)} files into {output_file} ({total:,} points)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("osm_file", nargs="?", default=OSM_FILE, help=f"OSM file that defines the area (default {OSM_FILE})")
    ap.add_argument("input_folder", nargs="?", default=INPUT_FOLDER, help="folder with .laz/.las files, or a single file")
    ap.add_argument("output_file", nargs="?", default=OUTPUT_FILE, help=f"output file (default {OUTPUT_FILE})")
    ap.add_argument("--margin", type=float, default=MARGIN, help="extra metres around the OSM area (default 0)")
    ap.add_argument("--epsg", type=int, help="EPSG code for tiles that have no coordinate system")
    ap.add_argument("--dedupe", action="store_true", help="remove exactly duplicated points (overlapping tile edges); needs memory for the whole output")
    ap.add_argument("--recursive", action="store_true", help="also look in sub folders")
    ap.add_argument("--chunk", type=int, default=CHUNK_SIZE, help="points read at a time")
    a = ap.parse_args()

    files = find_files(a.input_folder, a.recursive)
    if not files:
        sys.exit(f"No .laz or .las files found in {a.input_folder}")
    merge_laz_files(files, a.output_file, a.osm_file, a.margin, a.epsg, a.dedupe, a.chunk)
