"""Generate the manuscript PPDF ray-tracing schematic."""

from __future__ import annotations

from pathlib import Path
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Polygon, Rectangle


OUTPUT_PATH = (
    Path(__file__).resolve().parents[2]
    / "papers/xbme/figures/Figure_4_font_enlarged.png"
)


def point_at_y(start, direction_point, y):
    """Return the point on a line at a requested y coordinate."""
    fraction = (y - start[1]) / (direction_point[1] - start[1])
    x = start[0] + fraction * (direction_point[0] - start[0])
    return x, y


def add_direct_label(ax, text, xy, xytext, color="#222222", fontsize=16):
    """Place a label in the clear right margin with a short leader."""
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        fontsize=fontsize,
        color=color,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=color, linewidth=0.95),
        bbox=dict(facecolor="white", edgecolor="none", pad=0.20),
        zorder=20,
    )


def add_intervening_crystals(ax, y, ray_start, ray_direction):
    """Draw the single upstream crystal crossed in one SC-SPECT ring."""
    crystal_width = 0.62
    crystal_height = 0.38
    center_x, _ = point_at_y(
        ray_start,
        ray_direction,
        y + crystal_height / 2.0,
    )

    ax.add_patch(
        Rectangle(
            (center_x - crystal_width / 2.0, y),
            crystal_width,
            crystal_height,
            facecolor="#F4C430",
            edgecolor="#5C4A14",
            linewidth=0.8,
            zorder=6,
        )
    )

    # Highlight the actual path length through the crossed crystal.
    p0 = point_at_y(ray_start, ray_direction, y)
    p1 = point_at_y(ray_start, ray_direction, y + crystal_height)
    ax.plot(
        [p0[0], p1[0]],
        [p0[1], p1[1]],
        color="#C58A00",
        linewidth=4.0,
        solid_capstyle="butt",
        zorder=10,
    )


def main():
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 16,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
            "mathtext.fallback": "stix",
        }
    )

    fig, ax = plt.subplots(figsize=(8.2, 9.6))
    ax.set_xlim(-4.6, 6.8)
    ax.set_ylim(-0.25, 14.45)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()

    # Image FOV and source pixel j.
    pixel_center = (-1.35, 1.35)
    fov_x0, fov_y0, fov_side = -2.75, 0.20, 2.80
    ax.add_patch(
        Rectangle(
            (fov_x0, fov_y0),
            fov_side,
            fov_side,
            facecolor="#FAFAFA",
            edgecolor="#555555",
            linewidth=1.15,
            linestyle=(0, (5, 4)),
            zorder=0,
        )
    )
    pixel_size = 0.25
    ax.add_patch(
        Rectangle(
            (pixel_center[0] - pixel_size / 2, pixel_center[1] - pixel_size / 2),
            pixel_size,
            pixel_size,
            facecolor="#E76F51",
            edgecolor="#A9442E",
            linewidth=0.9,
            zorder=12,
        )
    )
    ax.text(fov_x0, fov_y0 - 0.22, "Image FOV", fontsize=16, ha="left", va="top")
    ax.text(
        pixel_center[0] - 0.18,
        pixel_center[1] - 0.38,
        r"pixel $j$",
        color="#A9442E",
        fontsize=17,
        ha="center",
        va="top",
    )

    # One physical target detector crystal with one sampled sub-element.
    detector_x0, detector_y0 = 0.25, 11.20
    detector_width, detector_height = 2.55, 1.35
    target_center = (1.55, 11.92)
    target_width, target_height = 0.68, 0.44
    target_bounds = (
        target_center[0] - target_width / 2.0,
        target_center[1] - target_height / 2.0,
        target_width,
        target_height,
    )

    ax.add_patch(
        Rectangle(
            (detector_x0, detector_y0),
            detector_width,
            detector_height,
            facecolor="#FFF2BE",
            edgecolor="#D97721",
            linewidth=1.55,
            zorder=3,
        )
    )
    ax.add_patch(
        Rectangle(
            (target_bounds[0], target_bounds[1]),
            target_bounds[2],
            target_bounds[3],
            facecolor="#35B779",
            edgecolor="#147D55",
            linewidth=1.25,
            zorder=8,
        )
    )
    ax.text(
        detector_x0 + detector_width / 2.0,
        detector_y0 + detector_height + 0.34,
        r"detector crystal $i$",
        color="#B95518",
        fontsize=18,
        ha="center",
        va="bottom",
    )
    add_direct_label(
        ax,
        r"detector sub-element $k\in K_i$",
        (
            target_bounds[0] + 0.88 * target_bounds[2],
            target_bounds[1] + 0.82 * target_bounds[3],
        ),
        (3.05, 12.28),
        color="#147D55",
        fontsize=16,
    )

    # Central ray, boundary rays, and angular span.
    ray_start = pixel_center
    ray_direction = target_center
    target_lower_left = (target_bounds[0], target_bounds[1])
    target_upper_right = (
        target_bounds[0] + target_bounds[2],
        target_bounds[1] + target_bounds[3],
    )
    target_top_on_ray = point_at_y(
        ray_start,
        ray_direction,
        target_bounds[1] + target_bounds[3],
    )
    for boundary in (target_lower_left, target_upper_right):
        ax.plot(
            [ray_start[0], boundary[0]],
            [ray_start[1], boundary[1]],
            color="#AA8BD4",
            linewidth=1.0,
            linestyle=(0, (4, 3)),
            zorder=1,
        )
    ax.plot(
        [ray_start[0], target_top_on_ray[0]],
        [ray_start[1], target_top_on_ray[1]],
        color="#6F42C1",
        linewidth=1.8,
        zorder=9,
    )

    arrow_start = point_at_y(ray_start, ray_direction, 3.35)
    arrow_end = point_at_y(ray_start, ray_direction, 4.20)
    ax.annotate(
        "",
        xy=arrow_end,
        xytext=arrow_start,
        arrowprops=dict(arrowstyle="-|>", color="#6F42C1", linewidth=1.9),
        zorder=14,
    )
    ax.text(
        arrow_start[0] - 0.28,
        3.78,
        "photon direction",
        color="#6F42C1",
        fontsize=16,
        ha="right",
        va="center",
    )

    angle_a = math.degrees(
        math.atan2(target_lower_left[1] - ray_start[1], target_lower_left[0] - ray_start[0])
    )
    angle_b = math.degrees(
        math.atan2(target_upper_right[1] - ray_start[1], target_upper_right[0] - ray_start[0])
    )
    theta_min, theta_max = sorted((angle_a, angle_b))
    ax.add_patch(
        Arc(
            ray_start,
            1.18,
            1.18,
            theta1=theta_min,
            theta2=theta_max,
            color="#6F42C1",
            linewidth=1.3,
            zorder=13,
        )
    )
    arc_mid_angle = math.radians((theta_min + theta_max) / 2.0)
    arc_midpoint = (
        ray_start[0] + 0.59 * math.cos(arc_mid_angle),
        ray_start[1] + 0.59 * math.sin(arc_mid_angle),
    )
    ax.annotate(
        r"$\Delta\theta_{ijk}$",
        xy=arc_midpoint,
        xytext=(-2.48, 2.22),
        color="#6F42C1",
        fontsize=17,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color="#6F42C1", linewidth=0.9),
        bbox=dict(facecolor="white", edgecolor="none", pad=0.18),
        zorder=20,
    )

    # Biconical aperture and tungsten-path notation.
    plate_y0, plate_y1 = 4.85, 5.82
    plate_mid_y = (plate_y0 + plate_y1) / 2.0
    plate_x0, plate_x1 = -3.85, 3.85
    center_bottom = point_at_y(ray_start, ray_direction, plate_y0)[0]
    center_mid = point_at_y(ray_start, ray_direction, plate_mid_y)[0]
    center_top = point_at_y(ray_start, ray_direction, plate_y1)[0]
    ax.add_patch(
        Rectangle(
            (plate_x0, plate_y0),
            plate_x1 - plate_x0,
            plate_y1 - plate_y0,
            facecolor="#777777",
            edgecolor="#222222",
            linewidth=1.15,
            zorder=2,
        )
    )
    aperture = Polygon(
        [
            (center_bottom - 0.52, plate_y0),
            (center_mid - 0.17, plate_mid_y),
            (center_top - 0.52, plate_y1),
            (center_top + 0.52, plate_y1),
            (center_mid + 0.17, plate_mid_y),
            (center_bottom + 0.52, plate_y0),
        ],
        closed=True,
        facecolor="white",
        edgecolor="#C43C39",
        linewidth=1.2,
        zorder=5,
    )
    ax.add_patch(aperture)
    ax.text(
        plate_x0,
        plate_y1 + 0.23,
        "Tungsten collimator with biconical aperture",
        fontsize=16.5,
        ha="left",
        va="bottom",
    )
    add_direct_label(
        ax,
        "tungsten intersection\n" + r"length $l^W_{ijk}$",
        (2.92, plate_mid_y),
        (3.20, 6.30),
        color="#333333",
        fontsize=15.5,
    )

    # Optional upstream detector crystals in SC-SPECT.
    for row_y in (7.12, 8.22, 9.32):
        add_intervening_crystals(ax, row_y, ray_start, ray_direction)

    other_mid = point_at_y(ray_start, ray_direction, 8.50)
    add_direct_label(
        ax,
        "upstream detector crystals\n(three SC-SPECT rings)",
        (other_mid[0] + 0.48, other_mid[1]),
        (3.18, 8.82),
        color="#715000",
        fontsize=16,
    )
    ax.text(
        3.18,
        7.82,
        r"total path $l^{G,\mathrm{other}}_{ijk}$",
        color="#715000",
        fontsize=16,
        ha="left",
        va="center",
    )
    ax.text(
        3.18,
        7.30,
        r"MPH: $l^{G,\mathrm{other}}_{ijk}=0$",
        color="#333333",
        fontsize=15.5,
        ha="left",
        va="center",
    )

    # Pre-target and target-interaction GAGG paths.
    pre_start = point_at_y(ray_start, ray_direction, detector_y0)
    pre_end = point_at_y(ray_start, ray_direction, target_bounds[1])
    target_end = point_at_y(ray_start, ray_direction, target_bounds[1] + target_bounds[3])
    ax.plot(
        [pre_start[0], pre_end[0]],
        [pre_start[1], pre_end[1]],
        color="#E67E22",
        linewidth=4.2,
        solid_capstyle="butt",
        zorder=11,
    )
    ax.plot(
        [pre_end[0], target_end[0]],
        [pre_end[1], target_end[1]],
        color="#087F5B",
        linewidth=4.2,
        solid_capstyle="butt",
        zorder=12,
    )
    add_direct_label(
        ax,
        "preceding detector-crystal\n" + r"path $l^{G,\mathrm{pre}}_{ijk}$",
        ((pre_start[0] + pre_end[0]) / 2.0, (pre_start[1] + pre_end[1]) / 2.0),
        (3.05, 10.72),
        color="#A44F10",
        fontsize=15.5,
    )
    add_direct_label(
        ax,
        "interaction path\n" + r"$l^{G,\mathrm{target}}_{ijk}$",
        ((pre_end[0] + target_end[0]) / 2.0, (pre_end[1] + target_end[1]) / 2.0),
        (3.05, 11.72),
        color="#087F5B",
        fontsize=15.5,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(OUTPUT_PATH, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved schematic: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
