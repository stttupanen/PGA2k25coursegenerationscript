import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import laspy
import numpy as np
from pyproj import CRS, Transformer

# ---- settings (can also be given on the command line, see the bottom of the file) ----
INPUT_FOLDER = r"input_laz"
OSM_FILE = r"map.osm"
OUTPUT_FILE = "merged.laz"
MARGIN = 0.0            # extra metres around the OSM area (0 = exactly the OSM bounds)
FALLBACK_EPSG = 3067    # used only if the LAZ files have no CRS in their header
CHUNK_SIZE = 2_000_000  # points read at a time, keeps memory use low


def osm_extent(osm_file):
    """Return (min_lon, min_lat, max_lon, max_lat) of the OSM file.

    Uses the <bounds> element; if it is missing, the extent of all nodes.
    """
    root = ET.parse(osm_file).getroot()
    b = root.find("bounds")
    if b is not None:
        return (
            float(b.get("minlon")), float(b.get("minlat")),
            float(b.get("maxlon")), float(b.get("maxlat")),
        )
    lons, lats = [], []
    for n in root.iter("node"):
        lons.append(float(n.get("lon")))
        lats.append(float(n.get("lat")))
    if not lons:
        raise ValueError(f"{osm_file} has neither <bounds> nor nodes")
    return min(lons), min(lats), max(lons), max(lats)


def clip_box(osm_file, crs, margin=0.0):
    """OSM area converted to the LAZ coordinate system: (xmin, xmax, ymin, ymax)."""
    lon0, lat0, lon1, lat1 = osm_extent(osm_file)
    t = np.linspace(0, 1, 21)
    # transform the whole outline so the box also covers the area if the CRS is rotated
    lons = np.concatenate([lon0 + (lon1 - lon0) * t, np.full(21, lon1),
                           lon1 - (lon1 - lon0) * t, np.full(21, lon0)])
    lats = np.concatenate([np.full(21, lat0), lat0 + (lat1 - lat0) * t,
                           np.full(21, lat1), lat1 - (lat1 - lat0) * t])
    x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(lons, lats)
    return (float(np.min(x)) - margin, float(np.max(x)) + margin,
            float(np.min(y)) - margin, float(np.max(y)) + margin)


def merge_laz_files(input_files, output_file, osm_file, margin=MARGIN):
    """
    Merge multiple LAS/LAZ files into one, keeping only the points that lie
    inside the area covered by the OSM file.
    """

    if not input_files:
        raise ValueError("No input files provided")

    # Read first file header as template
    with laspy.open(input_files[0]) as reader:
        template = reader.header
        crs = template.parse_crs()
    if crs is None:
        crs = CRS.from_epsg(FALLBACK_EPSG)
        print(f"No CRS in {input_files[0]}, assuming EPSG:{FALLBACK_EPSG}")

    xmin, xmax, ymin, ymax = clip_box(osm_file, crs, margin)
    print(f"OSM area ({osm_file}) in {crs.to_string()}: "
          f"x {xmin:.1f}..{xmax:.1f}, y {ymin:.1f}..{ymax:.1f} "
          f"({xmax - xmin:.0f} x {ymax - ymin:.0f} m)")

    out_header = template.copy()
    out_header.partial_reset()        # new file: forget old point count and bounds
    writer = None
    total = 0
    used = 0

    try:
        for file in input_files:
            with laspy.open(file) as reader:
                h = reader.header

                # Verify compatible point formats
                if h.point_format.id != template.point_format.id:
                    raise ValueError(
                        f"Point format mismatch: {file} "
                        f"({h.point_format.id}) != "
                        f"{template.point_format.id}"
                    )

                # Skip tiles that do not touch the OSM area, without reading them
                if (h.maxs[0] < xmin or h.mins[0] > xmax
                        or h.maxs[1] < ymin or h.mins[1] > ymax):
                    print(f"Skipping {file} (outside the OSM area)")
                    continue

                print(f"Reading {file}")
                kept = 0
                for chunk in reader.chunk_iterator(CHUNK_SIZE):
                    x = np.asarray(chunk.x)
                    y = np.asarray(chunk.y)
                    inside = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
                    if not inside.any():
                        continue

                    if writer is None:
                        print(f"Writing merged file: {output_file}")
                        writer = laspy.open(output_file, mode="w", header=out_header)

                    # copy every point attribute; x, y, z are re-scaled for the output header
                    points = laspy.ScaleAwarePointRecord.zeros(
                        int(inside.sum()), header=out_header
                    )
                    for dim in template.point_format.dimension_names:
                        if dim in ("X", "Y", "Z"):
                            continue
                        points[dim] = chunk[dim][inside]
                    points.x = x[inside]
                    points.y = y[inside]
                    points.z = np.asarray(chunk.z)[inside]
                    writer.write_points(points)
                    kept += int(inside.sum())

                print(f"  {kept:,} of {h.point_count:,} points inside the OSM area")
                total += kept
                used += kept > 0
    finally:
        if writer is not None:
            writer.close()

    if writer is None:
        raise ValueError(
            "No LiDAR points fall inside the OSM area. "
            "Check that the LAZ files cover the area of the OSM file."
        )

    print(
        f"Done. Merged {used} of {len(input_files)} files "
        f"into {output_file} ({total:,} points)"
    )


if __name__ == "__main__":
    # usage: python merge_laz.py [osm_file] [input_folder] [output_file]
    osm_file = sys.argv[1] if len(sys.argv) > 1 else OSM_FILE
    input_folder = sys.argv[2] if len(sys.argv) > 2 else INPUT_FOLDER
    output_file = sys.argv[3] if len(sys.argv) > 3 else OUTPUT_FILE

    files = sorted(
        [str(f) for f in Path(input_folder).glob("*.laz")]
    )

    merge_laz_files(files, output_file, osm_file)
