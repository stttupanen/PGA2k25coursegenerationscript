"""
LiDAR LAZ/LAS File Viewer
Reads a .laz or .las file and visualizes the point cloud in an interactive 3D window.

Requirements:
    pip install laspy[lazrs] matplotlib numpy

Usage:
    python lidar_viewer.py path/to/file.laz
    python lidar_viewer.py path/to/file.laz --color intensity
    python lidar_viewer.py path/to/file.laz --color rgb
    python lidar_viewer.py path/to/file.laz --color classification
    python lidar_viewer.py path/to/file.laz --max-points 500000
"""

import sys
import argparse
import numpy as np

try:
    import laspy
except ImportError:
    sys.exit("Missing dependency: pip install laspy[lazrs]")

try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
except ImportError:
    sys.exit("Missing dependency: pip install matplotlib")


# ── ASPRS classification colors ────────────────────────────────────────────
CLASSIFICATION_COLORS = {
    0:  [0.5, 0.5, 0.5],   # Never classified  – gray
    1:  [0.7, 0.7, 0.7],   # Unclassified      – light gray
    2:  [0.6, 0.4, 0.2],   # Ground            – brown
    3:  [0.3, 0.7, 0.3],   # Low vegetation    – light green
    4:  [0.1, 0.6, 0.1],   # Medium vegetation – green
    5:  [0.0, 0.4, 0.0],   # High vegetation   – dark green
    6:  [1.0, 0.3, 0.0],   # Building          – orange-red
    7:  [1.0, 0.0, 0.0],   # Noise             – red
    9:  [0.0, 0.5, 1.0],   # Water             – blue
    10: [0.8, 0.8, 0.0],   # Rail              – yellow
    11: [0.9, 0.6, 0.0],   # Road surface      – amber
    17: [0.6, 0.0, 0.8],   # Bridge deck       – purple
    18: [1.0, 0.0, 0.5],   # High noise        – pink
}
DEFAULT_CLASS_COLOR = [0.5, 0.5, 0.5]


# ── File loading ───────────────────────────────────────────────────────────

def load_laz(path: str, max_points: int) -> laspy.LasData:
    print(f"Reading: {path}")
    las = laspy.read(path)
    total = len(las.x)
    print(f"  Total points : {total:,}")
    print(f"  LAS version  : {las.header.version}")
    print(f"  Point format : {las.header.point_format.id}")

    if total > max_points:
        print(f"  Subsampling  : keeping {max_points:,} of {total:,} points")
        idx = np.random.choice(total, max_points, replace=False)
        las = las[idx]

    return las


def xyz_array(las: laspy.LasData) -> np.ndarray:
    return np.vstack([las.x, las.y, las.z]).T.astype(np.float64)


# ── Coloring modes ─────────────────────────────────────────────────────────

def colors_by_height(points: np.ndarray) -> np.ndarray:
    """Blue → cyan → green → yellow → red gradient mapped to Z height."""
    z = points[:, 2]
    t = (z - z.min()) / (z.max() - z.min() + 1e-9)
    r = np.clip(2 * t - 0.5, 0, 1)
    g = np.clip(1 - np.abs(2 * t - 0.7) * 2, 0, 1)
    b = np.clip(1 - 2 * t, 0, 1)
    return np.stack([r, g, b], axis=1)


def colors_by_intensity(las: laspy.LasData):
    if not hasattr(las, "intensity"):
        print("  Warning: no intensity field – falling back to height coloring")
        return None
    intensity = las.intensity.astype(np.float64)
    t = (intensity - intensity.min()) / (intensity.max() - intensity.min() + 1e-9)
    return np.stack([t, t, t], axis=1)


def colors_by_rgb(las: laspy.LasData):
    for attr in ("red", "green", "blue"):
        if not hasattr(las, attr):
            print("  Warning: no RGB fields – falling back to height coloring")
            return None
    r = las.red.astype(np.float64)
    g = las.green.astype(np.float64)
    b = las.blue.astype(np.float64)
    scale = 65535.0 if max(r.max(), g.max(), b.max()) > 255 else 255.0
    return np.stack([r / scale, g / scale, b / scale], axis=1)


def colors_by_classification(las: laspy.LasData):
    if not hasattr(las, "classification"):
        print("  Warning: no classification field – falling back to height coloring")
        return None
    classes = np.array(las.classification, dtype=np.int32)
    colors = np.full((len(classes), 3), DEFAULT_CLASS_COLOR)
    for cls, col in CLASSIFICATION_COLORS.items():
        colors[classes == cls] = col
    return colors


# ── Stats ──────────────────────────────────────────────────────────────────

def print_stats(points: np.ndarray) -> None:
    mn, mx = points.min(axis=0), points.max(axis=0)
    print(f"\n  Bounding box:")
    print(f"    X : {mn[0]:.2f}  →  {mx[0]:.2f}  (span {mx[0]-mn[0]:.2f})")
    print(f"    Y : {mn[1]:.2f}  →  {mx[1]:.2f}  (span {mx[1]-mn[1]:.2f})")
    print(f"    Z : {mn[2]:.2f}  →  {mx[2]:.2f}  (span {mx[2]-mn[2]:.2f})")
    print(f"  Displayed points: {len(points):,}\n")


# ── Legend for classification mode ────────────────────────────────────────

def add_classification_legend(ax) -> None:
    labels = {
        0: "Never classified", 1: "Unclassified", 2: "Ground",
        3: "Low vegetation",   4: "Med vegetation", 5: "High vegetation",
        6: "Building",         7: "Noise",          9: "Water",
        10: "Rail",            11: "Road",          17: "Bridge",
        18: "High noise",
    }
    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=CLASSIFICATION_COLORS.get(c, DEFAULT_CLASS_COLOR),
                   markersize=7, label=lbl)
        for c, lbl in labels.items()
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=7,
              framealpha=0.4, facecolor="#111")


# ── Visualization ──────────────────────────────────────────────────────────

def visualize(points: np.ndarray, colors: np.ndarray,
              title: str, mode: str) -> None:
    print("Opening viewer window ...")
    print("  Mouse: left-drag=rotate  right-drag/scroll=zoom  middle-drag=pan\n")

    # Normalise coordinates to avoid floating-point display issues
    centre = points.mean(axis=0)
    pts = points - centre

    fig = plt.figure(figsize=(14, 9), facecolor="#0d0d14")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0d0d14")

    ax.scatter(
        pts[:, 0], pts[:, 1], pts[:, 2],
        c=colors,
        s=0.5,
        linewidths=0,
        depthshade=False,
        rasterized=True,
    )

    # Equal aspect ratio
    span = pts.max(axis=0) - pts.min(axis=0)
    max_span = span.max() / 2
    mid = np.zeros(3)
    ax.set_xlim(mid[0] - max_span, mid[0] + max_span)
    ax.set_ylim(mid[1] - max_span, mid[1] + max_span)
    ax.set_zlim(mid[2] - max_span, mid[2] + max_span)

    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#333344")

    tick_kw = dict(colors="#888899", labelsize=7)
    ax.tick_params(axis="x", **tick_kw)
    ax.tick_params(axis="y", **tick_kw)
    ax.tick_params(axis="z", **tick_kw)
    ax.xaxis.label.set_color("#888899")
    ax.yaxis.label.set_color("#888899")
    ax.zaxis.label.set_color("#888899")
    ax.set_xlabel("X (m)", labelpad=2)
    ax.set_ylabel("Y (m)", labelpad=2)
    ax.set_zlabel("Z (m)", labelpad=2)

    fig.suptitle(title, color="#ddddee", fontsize=11, y=0.97)
    ax.text2D(0.01, 0.01, f"{len(points):,} points  |  color: {mode}",
              transform=ax.transAxes, color="#888899", fontsize=8)

    if mode == "classification":
        add_classification_legend(ax)

    if mode in ("height", "intensity"):
        z_vals = points[:, 2]
        sm = plt.cm.ScalarMappable(
            cmap="RdYlGn" if mode == "height" else "gray",
            norm=plt.Normalize(z_vals.min(), z_vals.max())
        )
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.05, aspect=30)
        cbar.set_label("Height (m)" if mode == "height" else "Intensity",
                       color="#888899", fontsize=8)
        cbar.ax.yaxis.set_tick_params(colors="#888899", labelsize=7)

    plt.tight_layout()
    plt.show()


# ── Entry point ────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="LiDAR LAZ/LAS point cloud viewer")
    parser.add_argument("file", help="Path to .laz or .las file")
    parser.add_argument(
        "--color",
        choices=["height", "intensity", "rgb", "classification"],
        default="height",
        help="Coloring mode (default: height)",
    )
    parser.add_argument(
        "--max-points", type=int, default=500_000, metavar="N",
        help="Max points to display (default: 500,000)",
    )
    args = parser.parse_args()

    las = load_laz(args.file, args.max_points)
    points = xyz_array(las)
    print_stats(points)

    mode = args.color
    colors = None
    if mode == "intensity":
        colors = colors_by_intensity(las)
    elif mode == "rgb":
        colors = colors_by_rgb(las)
    elif mode == "classification":
        colors = colors_by_classification(las)

    if colors is None:
        colors = colors_by_height(points)
        mode = "height"

    print(f"  Color mode: {mode}")
    visualize(points, colors, f"LiDAR Viewer  –  {args.file}", mode)


if __name__ == "__main__":
    main()