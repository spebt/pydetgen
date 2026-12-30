# main_script.py
import torch
from torch import save as torch_save, cat, tensor
import os
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc

# Assuming helper.py is in the same directory
# Make sure helper.py is available in the same directory as this script.
from helper import (
    generate_transaxial_spect_geometry,
    plot_polygons_from_vertices_2d_mpl,
)

def plot_fov_square(ax, side_length_mm: float, center=(0.0, 0.0), **kwargs):
    """Plot a square FOV overlay centered on the scanner axis."""
    cx, cy = center
    half_side = side_length_mm / 2.0
    square = plt.Rectangle(
        (cx - half_side, cy - half_side),
        side_length_mm,
        side_length_mm,
        fill=False,
        **kwargs,
    )
    ax.add_patch(square)


def plot_biconical_pinhole_zoom(
    cfg,
    output_path: str,
    axis_angle_deg: float = 25.0,
):
    """Plot a dimensioned biconical pinhole inset aligned to a radial line."""
    half_thickness = cfg["collimator_thickness_mm"] / 2.0
    half_aperture = cfg["pinhole_diameter_mm"] / 2.0
    half_angle_rad = np.deg2rad(cfg["pinhole_opening_angle_deg"] / 2.0)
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

    circle_radius = np.hypot(half_thickness, tungsten_extent) + 1.0
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.set_facecolor("white")
    ax.fill(
        upper_tungsten[:, 0],
        upper_tungsten[:, 1],
        facecolor="gray",
        edgecolor="black",
        linewidth=1.8,
        zorder=2,
    )
    ax.fill(
        lower_tungsten[:, 0],
        lower_tungsten[:, 1],
        facecolor="gray",
        edgecolor="black",
        linewidth=1.8,
        zorder=2,
    )
    ax.plot(upper_edge[:, 0], upper_edge[:, 1], color="red", linewidth=2.2, zorder=3)
    ax.plot(lower_edge[:, 0], lower_edge[:, 1], color="red", linewidth=2.2, zorder=3)

    # Dashed central axis aligned to the radial direction in the layout figure.
    axis_points = rotate([[-circle_radius * 0.88, 0.0], [circle_radius * 0.88, 0.0]])
    ax.plot(
        axis_points[:, 0],
        axis_points[:, 1],
        color="#555555",
        linewidth=1.1,
        linestyle=(0, (5, 4)),
        zorder=1,
    )

    # Throat diameter at the shared apex plane.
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
        throat_label_position[0],
        throat_label_position[1],
        f'{cfg["pinhole_diameter_mm"]:g} mm',
        fontsize=26,
        ha="center",
        va="center",
        rotation=axis_angle_deg,
        rotation_mode="anchor",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.15),
        zorder=6,
    )

    # On one cone, show each wall's half-angle relative to the radial axis.
    half_angle_deg = cfg["pinhole_opening_angle_deg"] / 2.0
    angle_radius = 4.8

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

        # One arrowhead terminates each half-angle at its corresponding wall.
        nearby_theta = arrow_at_theta + (3.0 if arrow_at_theta == theta1 else -3.0)
        endpoint_rad = np.deg2rad(arrow_at_theta)
        nearby_rad = np.deg2rad(nearby_theta)
        endpoint = angle_radius * np.array(
            [np.cos(endpoint_rad), np.sin(endpoint_rad)]
        )
        nearby = angle_radius * np.array(
            [np.cos(nearby_rad), np.sin(nearby_rad)]
        )
        ax.annotate(
            "",
            xy=endpoint,
            xytext=nearby,
            arrowprops=dict(
                arrowstyle="-|>",
                color="black",
                linewidth=1.5,
                mutation_scale=13,
            ),
            zorder=6,
        )

        label_position = rotate([[6.4, label_local_y]])[0]
        ax.text(
            label_position[0],
            label_position[1],
            rf'{half_angle_deg:g}$^\circ$',
            fontsize=24,
            ha="center",
            va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.10),
            zorder=7,
        )

    # Leave a small gap at the centerline so the two measurements read separately.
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
    ax.set_xlim(-circle_radius - 0.3, circle_radius + 0.3)
    ax.set_ylim(-circle_radius - 0.3, circle_radius + 0.3)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_radius_line(ax, radius_mm: float, angle_deg: float, label: str):
    """Draw a clean radius line with its length centered beside the line."""
    angle_rad = np.deg2rad(angle_deg)
    endpoint = np.array([np.cos(angle_rad), np.sin(angle_rad)]) * radius_mm
    ax.plot([0.0, endpoint[0]], [0.0, endpoint[1]], color="black", linewidth=1.6)

    midpoint = endpoint * 0.56
    normal = np.array([-np.sin(angle_rad), np.cos(angle_rad)])
    # Offset the enlarged manuscript label far enough that its white backing
    # does not partially cover the radius line.
    text_position = midpoint + normal * 35.0
    text_rotation = (angle_deg + 90.0) % 180.0 - 90.0
    ax.text(
        text_position[0],
        text_position[1],
        label,
        ha="center",
        va="center",
        fontsize=26,
        rotation=text_rotation,
        rotation_mode="anchor",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.12),
    )


def plot_detector_closeup(detector_units, output_path: str, n_detectors: int = 4):
    """Plot adjacent MPH detector crystals with transverse dimensions."""
    centers = detector_units.mean(dim=1).detach().cpu().numpy()
    angles = np.arctan2(centers[:, 1], centers[:, 0])
    angular_distance = np.abs(np.angle(np.exp(1j * (angles - np.pi / 2.0))))
    selected_indices = np.argsort(angular_distance)[:n_detectors]
    selected = detector_units[selected_indices]
    selected = selected[torch.argsort(selected.mean(dim=1)[:, 0])]

    selected_np = selected.detach().cpu().numpy()
    x_min, y_min = selected_np.min(axis=(0, 1))
    x_max, y_max = selected_np.max(axis=(0, 1))
    dimension_offset = 1.15
    padding_x = 2.15
    padding_y = 2.05

    fig, ax = plt.subplots(figsize=(9, 4.2))
    plot_polygons_from_vertices_2d_mpl(
        selected,
        ax,
        facecolor="#ADD8E6",
        edgecolor="#0000FF",
        linewidth=0.8,
    )

    # Tangential crystal width (horizontal in this top-of-ring close-up).
    first = selected_np[0]
    crystal_x_min = first[:, 0].min()
    crystal_x_max = first[:, 0].max()
    width_y = y_min - dimension_offset
    ax.annotate(
        "",
        xy=(crystal_x_min, width_y),
        xytext=(crystal_x_max, width_y),
        arrowprops=dict(arrowstyle="<->", color="black", linewidth=1.15),
    )
    ax.plot(
        [crystal_x_min, crystal_x_min],
        [y_min, width_y + 0.12],
        color="black",
        linewidth=0.8,
    )
    ax.plot(
        [crystal_x_max, crystal_x_max],
        [y_min, width_y + 0.12],
        color="black",
        linewidth=0.8,
    )
    ax.text(
        (crystal_x_min + crystal_x_max) / 2.0,
        width_y - 0.32,
        "3.5 mm",
        ha="center",
        va="top",
        fontsize=24,
        fontname="Times New Roman",
    )

    # Radial detector thickness (vertical in this close-up).
    height_x = x_max + dimension_offset
    ax.annotate(
        "",
        xy=(height_x, y_min),
        xytext=(height_x, y_max),
        arrowprops=dict(arrowstyle="<->", color="black", linewidth=1.15),
    )
    ax.plot([x_max, height_x - 0.12], [y_min, y_min], color="black", linewidth=0.8)
    ax.plot([x_max, height_x - 0.12], [y_max, y_max], color="black", linewidth=0.8)
    ax.text(
        height_x + 0.28,
        (y_min + y_max) / 2.0,
        "6 mm",
        ha="left",
        va="center",
        fontsize=24,
        fontname="Times New Roman",
    )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(x_min - 0.7, x_max + padding_x)
    ax.set_ylim(y_min - padding_y, y_max + 0.7)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    # --- 1. Define Configuration Parameters ---
    cfg = {
        "pinhole_diameter_mm": 3.0,
        "pinhole_opening_angle_deg": 27.0,
        "n_pinholes": 18,
        "collimator_ring_radius_mm": 215.0,
        "collimator_thickness_mm": 20.0,
        "detector_ring_radius_mm": 215.0 + 542.0,
        "detector_thickness_mm": 6,
        "detector_crystal_width_mm": 3.5,
    }

    # --- 2. Generate the Base Scanner Layout ---
    print("Generating bi-conical (double-tapered) pinhole geometry...")
    detector_units, inner_collimator, outer_collimator = generate_transaxial_spect_geometry(**cfg)

    # --- 3. Combine Collimator Parts ---
    combined_plate_segments = cat((inner_collimator, outer_collimator), dim=0)
    print(f"\nCombined inner and outer collimator rings into a single tensor.")

    # --- 4. Define the Single Base Layout ---
    # Rotation logic has been removed. We are only defining the base layout.
    base_layout = {
        "position": tensor([0.0, 0.0, 0.0]),
        "detector units": detector_units,
        "plate segments": combined_plate_segments,
    }
    
    # The 'all_layouts' dictionary now contains only the single base layout.
    output_data = {
        "scanner MD5": "placeholder_md5_for_biconical_single_position_scanner",
        "motion_parameters": {
            "n_rotational_steps_defined": 1,
            "n_translational_shifts_grid": [1, 1],
            "translational_step_size_mm": [0.0, 0.0],
            "generated_n_positions": 1
        },
        "layouts": {f"position {0:03d}": base_layout}
    }

    # --- 5. Save the Layout to a Single .tensor File ---
    output_dir = "../../../data/scanner_layouts/"
    os.makedirs(output_dir, exist_ok=True)
    out_file_name = os.path.join(output_dir, "mph_hourglass_single_position_base_3mm_18pinholes.tensor")
    
    print(f"\nSaving single SPECT layout to:\n  {out_file_name}")
    torch_save(output_data, out_file_name)
    print("\nLayout saved successfully.")

    # --- 6. VISUALIZATION SECTION ---
    print("\nGenerating plot of the base scanner layout...")

    # Create the clean full-configuration plot.
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Plot the detector and collimator components from the base layout
    plot_polygons_from_vertices_2d_mpl(
        base_layout["detector units"],
        ax,
        facecolor="#ADD8E6",
        edgecolor="#0000FF",
        linewidth=0.22,
    )
    plot_polygons_from_vertices_2d_mpl(
        base_layout["plate segments"],
        ax,
        facecolor="gray",
        edgecolor="black",
        linewidth=0.8,
    )

    # --- FOV OVERLAY (128 mm x 128 mm square from the manuscript) ---
    fov_side_length_mm = 128.0
    plot_fov_square(
        ax,
        fov_side_length_mm,
        edgecolor="red",
        linewidth=2.2,
        linestyle=":",
    )

    # Radius labels are the only annotations retained in the full view.
    plot_radius_line(ax, cfg["detector_ring_radius_mm"], 145.0, "757 mm")
    plot_radius_line(ax, cfg["collimator_ring_radius_mm"], 215.0, "215 mm")

    # Remove axes, ticks, grid, legend, and surrounding plot furniture.
    ax.set_aspect('equal', adjustable='box')
    outer_limit = cfg["detector_ring_radius_mm"] + cfg["detector_thickness_mm"] + 35.0
    ax.set_xlim([-outer_limit, outer_limit])
    ax.set_ylim([-outer_limit, outer_limit])
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    plot_filename = "../../../papers/xbme/archive/MPH_geometry_FOV.png"
    fig.savefig(plot_filename, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {plot_filename}")

    detector_closeup_filename = "../../../papers/xbme/archive/MPH_detector_closeup_dimensioned.png"
    plot_detector_closeup(base_layout["detector units"], detector_closeup_filename)
    print(f"Detector close-up saved to {detector_closeup_filename}")

    pinhole_zoom_filename = "../../../papers/xbme/archive/MPH_biconical_pinhole_zoom.png"
    plot_biconical_pinhole_zoom(cfg, pinhole_zoom_filename)
    print(f"Pinhole zoom saved to {pinhole_zoom_filename}")
