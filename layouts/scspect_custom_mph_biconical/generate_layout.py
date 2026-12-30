import torch
import os
import matplotlib.pyplot as plt
import numpy as np

from helper import (
    generate_sc_spect_detectors,
    generate_biconical_collimators,
    plot_polygons_from_vertices_2d_mpl,
)

def plot_fov_circle(ax, radius_mm: float, center=(0.0, 0.0), **kwargs):
    """Plot a circular FOV overlay."""
    cx, cy = center
    circle = plt.Circle((cx, cy), radius_mm, fill=False, **kwargs)
    ax.add_patch(circle)


def plot_fov_square(ax, side_length_mm: float, center=(0.0, 0.0), **kwargs):
    """Plot a square FOV centered on the scanner axis."""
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


def plot_radius_line(ax, radius_mm, angle_deg, label):
    """Draw a left-hemisphere radius line with a readable length label."""
    angle_rad = np.deg2rad(angle_deg)
    endpoint = np.array([np.cos(angle_rad), np.sin(angle_rad)]) * radius_mm
    ax.plot([0.0, endpoint[0]], [0.0, endpoint[1]], color="black", linewidth=1.4)

    midpoint = endpoint * 0.58
    normal = np.array([-np.sin(angle_rad), np.cos(angle_rad)])
    # Keep enlarged manuscript labels clear of the radius line so the opaque
    # label background does not partially cover the line and make it look soft.
    text_position = midpoint + normal * 20.0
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


def save_layout_plot(base_layout, cfg, output_path, plot_limit, closeup=False):
    """Save either the complete scanner or a collimator-ring close-up."""
    fig, ax = plt.subplots(figsize=(12, 12))

    if not closeup:
        plot_polygons_from_vertices_2d_mpl(
            base_layout["detector units"],
            ax,
            facecolor="lightblue",
            edgecolor="blue",
            linewidth=0.18,
            label="Detector crystals (4 rings)",
        )
    plot_polygons_from_vertices_2d_mpl(
        base_layout["plate segments"],
        ax,
        facecolor="gray",
        edgecolor="black",
        linewidth=0.65 if closeup else 0.35,
        label="Biconical collimator ring",
    )
    plot_fov_square(
        ax,
        cfg["fov_side_length_mm"],
        edgecolor="red",
        linewidth=2.2,
        linestyle=":",
        label="FOV (10 mm x 10 mm)",
    )

    if not closeup:
        ring_angles_deg = [220.0, 200.0, 160.0, 140.0]
        for radius_mm, angle_deg in zip(cfg["det_rings_r_in"], ring_angles_deg):
            plot_radius_line(ax, radius_mm, angle_deg, f"{radius_mm:.0f} mm")

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim([-plot_limit, plot_limit])
    ax.set_ylim([-plot_limit, plot_limit])
    if closeup:
        ax.set_xlabel("X (mm)", fontsize=18)
        ax.set_ylabel("Y (mm)", fontsize=18)
        ax.grid(True, alpha=0.12)
        ax.legend(fontsize=14, loc="upper right")
        ax.tick_params(axis="both", which="major", labelsize=14)
        fig.tight_layout()
    else:
        ax.set_axis_off()
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def save_detector_closeup(base_layout, cfg, output_path, n_detectors=4):
    """Save adjacent SC-SPECT detectors with transverse dimensions."""
    detectors = base_layout["detector units"]
    crystals_per_cassette = (
        cfg["det_rings_n_crystals"][0] // cfg["n_cassette_positions"]
    )

    # Use the innermost-ring cassette centered at 90 degrees so the adjacent
    # crystals read horizontally in the manuscript inset.
    cassette_index = cfg["n_cassette_positions"] // 4
    cassette_start = cassette_index * crystals_per_cassette
    cassette = detectors[
        cassette_start : cassette_start + crystals_per_cassette
    ]
    centers = cassette.mean(dim=1)
    selected_indices = torch.argsort(torch.abs(centers[:, 0]))[:n_detectors]
    selected = cassette[selected_indices]
    selected = selected[torch.argsort(selected.mean(dim=1)[:, 0])]

    selected_np = selected.detach().cpu().numpy()
    x_min, y_min = selected_np.min(axis=(0, 1))
    x_max, y_max = selected_np.max(axis=(0, 1))
    dimension_offset = 0.75
    padding_x = 1.65
    padding_bottom = 1.95
    padding_top = 1.75

    fig, ax = plt.subplots(figsize=(8, 6.2))
    plot_polygons_from_vertices_2d_mpl(
        selected,
        ax,
        facecolor="lightblue",
        edgecolor="blue",
        linewidth=0.8,
    )

    # Tangential crystal width.
    first = selected_np[0]
    crystal_x_min = first[:, 0].min()
    crystal_x_max = first[:, 0].max()
    width_y = y_max + dimension_offset
    ax.annotate(
        "",
        xy=(crystal_x_min, width_y),
        xytext=(crystal_x_max, width_y),
        arrowprops=dict(arrowstyle="<->", color="black", linewidth=1.15),
    )
    ax.plot(
        [crystal_x_min, crystal_x_min],
        [y_max, width_y - 0.08],
        color="black",
        linewidth=0.8,
    )
    ax.plot(
        [crystal_x_max, crystal_x_max],
        [y_max, width_y - 0.08],
        color="black",
        linewidth=0.8,
    )
    ax.text(
        (crystal_x_min + crystal_x_max) / 2.0,
        width_y + 0.18,
        "0.84 mm",
        ha="center",
        va="bottom",
        fontsize=24,
        fontname="Times New Roman",
    )

    # Tangential air gap between the first two neighboring crystals.
    second = selected_np[1]
    gap_start = first[:, 0].max()
    gap_end = second[:, 0].min()
    gap_y = y_min - dimension_offset
    ax.annotate(
        "",
        xy=(gap_start, gap_y),
        xytext=(gap_end, gap_y),
        arrowprops=dict(arrowstyle="<->", color="black", linewidth=1.0),
    )
    ax.plot([gap_start, gap_start], [y_min, gap_y + 0.08], color="black", linewidth=0.8)
    ax.plot([gap_end, gap_end], [y_min, gap_y + 0.08], color="black", linewidth=0.8)
    ax.text(
        (gap_start + gap_end) / 2.0,
        gap_y - 0.2,
        "0.84 mm air gap",
        ha="center",
        va="top",
        fontsize=24,
        fontname="Times New Roman",
    )

    # Radial detector thickness.
    height_x = x_max + dimension_offset
    ax.annotate(
        "",
        xy=(height_x, y_min),
        xytext=(height_x, y_max),
        arrowprops=dict(arrowstyle="<->", color="black", linewidth=1.15),
    )
    ax.plot([x_max, height_x - 0.08], [y_min, y_min], color="black", linewidth=0.8)
    ax.plot([x_max, height_x - 0.08], [y_max, y_max], color="black", linewidth=0.8)
    ax.text(
        height_x + 0.2,
        (y_min + y_max) / 2.0,
        "6 mm",
        ha="left",
        va="center",
        fontsize=24,
        fontname="Times New Roman",
    )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(x_min - 0.55, x_max + padding_x)
    ax.set_ylim(y_min - padding_bottom, y_max + padding_top)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    # --- 1. Define Configuration Parameters ---
    cfg = {
        # Active Detector Ring specs (4 concentric rings)
        "detector_width_mm": 0.84,
        "detector_thickness_mm": 6.0,
        "detector_axial_length_mm": 20.0,
        "detector_tangential_gap_mm": 0.84,
        # Forty 9-degree cassette positions; each cassette has one block per ring.
        "n_cassette_positions": 40,
        "det_rings_r_in": [130.0, 195.0, 260.0, 325.0],
        "det_rings_n_crystals": [480, 720, 960, 1200],
        
        # Bi-conical Collimator specs (Double-tapered)
        "pinhole_diameter_mm": 0.4,
        "pinhole_opening_angle_deg": 27.0,
        "n_pinholes": 72,
        # Centered at 65 mm radius with 2.5 mm total radial thickness.
        "collimator_ring_radius_mm": 65.0, 
        "collimator_thickness_mm": 2.5,
        
        "fov_side_length_mm": 10.0,
    }

    # --- 2. Generate the Hybrid Geometry ---
    print("Generating 4-ring SC-SPECT active detectors...")
    detector_units = generate_sc_spect_detectors(cfg)
    
    print("Generating MPH bi-conical collimators...")
    inner_collimator, outer_collimator = generate_biconical_collimators(
        pinhole_diameter_mm=cfg["pinhole_diameter_mm"],
        pinhole_opening_angle_deg=cfg["pinhole_opening_angle_deg"],
        n_pinholes=cfg["n_pinholes"],
        collimator_ring_radius_mm=cfg["collimator_ring_radius_mm"],
        collimator_thickness_mm=cfg["collimator_thickness_mm"]
    )
    
    # Combine inner and outer tapered parts into a single tensor
    plate_segments = torch.cat((inner_collimator, outer_collimator), dim=0)

    print(f"Total Detector Crystals generated: {detector_units.shape[0]}")
    print(
        f"Detector cassette positions generated: {cfg['n_cassette_positions']} "
        "(one detector block per ring at each position)"
    )
    print(f"Total Solid Collimator Segments generated: {plate_segments.shape[0]}")

    # --- 3. Define the Single Base Layout ---
    base_layout = {
        "position": torch.tensor([0.0, 0.0, 0.0]),
        "detector units": detector_units,
        "plate segments": plate_segments,
    }
    
    output_data = {
        "scanner MD5": f"sc_spect_hybrid_mph_biconical_ççç",
        "applied_config": dict(cfg),
        "motion_parameters": {
            "n_rotational_steps_defined": 1,
            "n_translational_shifts_grid": [1, 1],
            "translational_step_size_mm": [0.0, 0.0],
            "generated_n_positions": 1
        },
        "layouts": {f"position {0:03d}": base_layout}
    }

    # --- 4. Save the Layout ---
    output_dir = "../../../data/scanner_layouts/"
    os.makedirs(output_dir, exist_ok=True)
    out_file_name = os.path.join(output_dir, f"hybrid_sc_spect_mph_biconical_base_{cfg['n_pinholes']}_{cfg['collimator_thickness_mm']}_{cfg['pinhole_diameter_mm']}.tensor")
    
    print(f"\nSaving hybrid layout to:\n  {out_file_name}")
    torch.save(output_data, out_file_name)
    print("Layout saved successfully.")

    # --- 5. VISUALIZATION ---
    manuscript_dir = "../../../papers/xbme/archive"
    full_plot_filename = os.path.join(
        manuscript_dir, "SC_SPECT_full_configuration.png"
    )
    closeup_plot_filename = os.path.join(
        manuscript_dir, "SC_SPECT_collimator_ring_closeup.png"
    )
    detector_closeup_filename = os.path.join(
        manuscript_dir, "SC_SPECT_detector_closeup_dimensioned.png"
    )

    print("\nGenerating full scanner configuration plot...")
    save_layout_plot(base_layout, cfg, full_plot_filename, plot_limit=350.0)
    print(f"Plot saved to {full_plot_filename}")

    print("Generating collimator-ring close-up plot...")
    save_layout_plot(
        base_layout,
        cfg,
        closeup_plot_filename,
        plot_limit=72.0,
        closeup=True,
    )
    print(f"Plot saved to {closeup_plot_filename}")

    print("Generating detector close-up plot...")
    save_detector_closeup(
        base_layout,
        cfg,
        detector_closeup_filename,
        n_detectors=4,
    )
    print(f"Plot saved to {detector_closeup_filename}")
