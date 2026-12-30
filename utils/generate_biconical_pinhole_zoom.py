"""Generate a dimensioned biconical-pinhole inset without scanner dependencies."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc


def plot_biconical_pinhole_zoom(
    output_path: Path,
    pinhole_diameter_mm: float,
    opening_angle_deg: float,
    collimator_thickness_mm: float,
    axis_angle_deg: float = 25.0,
) -> None:
    half_thickness = collimator_thickness_mm / 2.0
    half_aperture = pinhole_diameter_mm / 2.0
    half_angle_deg = opening_angle_deg / 2.0
    half_angle_rad = np.deg2rad(half_angle_deg)
    half_width_at_surface = half_aperture + half_thickness * np.tan(half_angle_rad)
    tungsten_extent = half_width_at_surface + 4.0

    angle_rad = np.deg2rad(axis_angle_deg)
    rotation = np.array(
        [
            [np.cos(angle_rad), -np.sin(angle_rad)],
            [np.sin(angle_rad), np.cos(angle_rad)],
        ]
    )

    def rotate(points):
        return np.asarray(points, dtype=float) @ rotation.T

    upper_tungsten = rotate(
        [
            [-half_thickness, half_width_at_surface],
            [0.0, half_aperture],
            [half_thickness, half_width_at_surface],
            [half_thickness, tungsten_extent],
            [-half_thickness, tungsten_extent],
        ]
    )
    lower_tungsten = rotate(
        [
            [-half_thickness, -half_width_at_surface],
            [0.0, -half_aperture],
            [half_thickness, -half_width_at_surface],
            [half_thickness, -tungsten_extent],
            [-half_thickness, -tungsten_extent],
        ]
    )
    upper_edge = rotate(
        [
            [-half_thickness, half_width_at_surface],
            [0.0, half_aperture],
            [half_thickness, half_width_at_surface],
        ]
    )
    lower_edge = rotate(
        [
            [-half_thickness, -half_width_at_surface],
            [0.0, -half_aperture],
            [half_thickness, -half_width_at_surface],
        ]
    )

    plot_radius = np.hypot(half_thickness, tungsten_extent) + 1.0
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    for polygon in (upper_tungsten, lower_tungsten):
        ax.fill(
            polygon[:, 0],
            polygon[:, 1],
            facecolor="gray",
            edgecolor="black",
            linewidth=1.8,
            zorder=2,
        )
    ax.plot(upper_edge[:, 0], upper_edge[:, 1], color="red", linewidth=2.2, zorder=3)
    ax.plot(lower_edge[:, 0], lower_edge[:, 1], color="red", linewidth=2.2, zorder=3)

    axis_points = rotate([[-plot_radius * 0.88, 0.0], [plot_radius * 0.88, 0.0]])
    ax.plot(
        axis_points[:, 0],
        axis_points[:, 1],
        color="#555555",
        linewidth=1.1,
        linestyle=(0, (5, 4)),
        zorder=1,
    )

    throat_points = rotate([[0.0, -half_aperture], [0.0, half_aperture]])
    ax.annotate(
        "",
        xy=throat_points[1],
        xytext=throat_points[0],
        arrowprops=dict(arrowstyle="<->", color="black", linewidth=1.6),
        zorder=5,
    )
    throat_label_position = rotate([[-2.6, 0.7]])[0]
    ax.text(
        *throat_label_position,
        f"{pinhole_diameter_mm:g} mm",
        fontsize=26,
        ha="center",
        va="center",
        rotation=axis_angle_deg,
        rotation_mode="anchor",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.15),
        zorder=6,
    )

    angle_radius = min(4.8, plot_radius * 0.76)

    def add_half_angle(theta1, theta2, label_local_y, arrow_at_theta):
        ax.add_patch(
            Arc(
                (0.0, 0.0),
                2.0 * angle_radius,
                2.0 * angle_radius,
                theta1=theta1,
                theta2=theta2,
                color="black",
                linewidth=2.2,
                zorder=5,
            )
        )
        nearby_theta = arrow_at_theta + (3.0 if arrow_at_theta == theta1 else -3.0)
        endpoint_rad = np.deg2rad(arrow_at_theta)
        nearby_rad = np.deg2rad(nearby_theta)
        endpoint = angle_radius * np.array([np.cos(endpoint_rad), np.sin(endpoint_rad)])
        nearby = angle_radius * np.array([np.cos(nearby_rad), np.sin(nearby_rad)])
        ax.annotate(
            "",
            xy=endpoint,
            xytext=nearby,
            arrowprops=dict(
                arrowstyle="-|>", color="black", linewidth=1.5, mutation_scale=13
            ),
            zorder=6,
        )
        label_position = rotate([[plot_radius * 0.92, label_local_y]])[0]
        ax.text(
            *label_position,
            rf"{half_angle_deg:g}$^\circ$",
            fontsize=24,
            ha="center",
            va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.10),
            zorder=7,
        )

    add_half_angle(
        axis_angle_deg + 1.0,
        axis_angle_deg + half_angle_deg,
        2.1,
        axis_angle_deg + half_angle_deg,
    )
    add_half_angle(
        axis_angle_deg - half_angle_deg,
        axis_angle_deg - 1.0,
        -2.1,
        axis_angle_deg - half_angle_deg,
    )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-plot_radius - 0.3, plot_radius + 0.3)
    ax.set_ylim(-plot_radius - 0.3, plot_radius + 0.3)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pinhole-diameter-mm", type=float, required=True)
    parser.add_argument("--opening-angle-deg", type=float, default=27.0)
    parser.add_argument("--collimator-thickness-mm", type=float, required=True)
    parser.add_argument("--axis-angle-deg", type=float, default=25.0)
    args = parser.parse_args()
    plot_biconical_pinhole_zoom(
        output_path=args.output,
        pinhole_diameter_mm=args.pinhole_diameter_mm,
        opening_angle_deg=args.opening_angle_deg,
        collimator_thickness_mm=args.collimator_thickness_mm,
        axis_angle_deg=args.axis_angle_deg,
    )


if __name__ == "__main__":
    main()
