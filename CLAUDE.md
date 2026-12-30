# pydetgen

Python toolkit for generating nuclear medicine detector/scanner geometry layouts for use with the `pymatcal` reconstruction pipeline. Layouts are saved as PyTorch `.tensor` files containing hexahedral geometry descriptors for detectors, collimators, and optional collimator holes.

## What this repo does

Each layout script generates a scanner geometry by:
1. Computing detector and collimator component vertices (2D quads or 3D hexahedra)
2. Packing them into a structured dictionary with a scanner MD5 hash
3. Saving a `.tensor` file loadable by `pymatcal`

Output `.tensor` files have this structure:
```
scanner MD5: <hash string>
applied_config: <dict of physical parameters>
layouts:
  position 000:
    position: [rot, x_mm, y_mm]  (2D) or [0,0,0] (3D)
    detector units:       (N_det, 4, 2)   — 2D quad vertices in mm
    plate segments:       (N_seg, 4, 2)   — 2D quad vertices in mm
    detector units 3d:    (N_det, 8, 3)   — 3D hexahedral vertices in mm
    plate segments 3d:    (N_seg, 8, 3)   — 3D hexahedral vertices in mm
```

## Coordinate system (3D layouts)

- **X**: transverse (left-right)
- **Y**: depth — increases away from FOV toward collimator then detector
- **Z**: axial (up-down)
- FOV centre is at world origin (0, 0, 0)

## Layout types

### `layouts/mph_layout/`
2D transaxial cross-section of a multi-pinhole (MPH) SPECT scanner.
- Bi-conical (double-tapered) pinhole collimator across two concentric rings
- Returns: detector quad tensor `(N_det, 4, 2)`, inner/outer collimator quad tensors `(N_seg, 4, 2)`
- Key parameters: `pinhole_diameter_mm`, `pinhole_opening_angle_deg`, `n_pinholes`, `collimator_ring_radius_mm`, `detector_ring_radius_mm`, `detector_crystal_width_mm`

### `layouts/mph_layout_3d/`
3D extension of the MPH layout — extrudes the 2D geometry along the Z axis into hexahedra.
- Generates `detector_hexes`, `inner_coll_hexes`, `outer_coll_hexes` as `(N, 8, 3)` tensors
- Extra config keys: `collimator_axial_mm`, `detector_axial_mm`, `z_center_mm`

### `layouts/sct_layout_3d/`
3D flat-panel SPECT-CT (SCT) scanner with a parallel-hole collimator.
- Collimator: single tungsten plate (140x6x140 mm) with randomized cylindrical holes approximated as N-sided prisms
- Detector: 4-layer flat-panel stack — 3 Mosaic layers (32x16 crystals, 3x6x3 mm) + 1 HR layer (64x64 crystals, 2x6x2 mm), total 5632 crystals
- Holes stored separately as `collimator holes` `(M, 5)` = `[x_center, y_front, y_back, z_center, radius_mm]` and `collimator hole prisms` for pymatcal's void-subtraction mechanism
- Physical chain along Y is derived from `fov_to_collimator_gap_mm`, `collimator_thickness_y_mm`, `collimator_to_detector_gap_mm`, `detector_layer_gap_mm`

### `layouts/scspect_custom_mph_biconical/` and `layouts/scspect_custom_mph_straight/`
Custom hybrid SC-SPECT MPH variants — biconical and straight-bore pinhole designs respectively.

### `layouts/randomized_hexagonal_layout/`
Hexagonal detector arrangement with randomized positioning.

## Utility scripts (`utils/`)

| Script | Usage |
|--------|-------|
| `list_scanner_layouts.py` | `python list_scanner_layouts.py <file.tensor>` — prints all keys/shapes recursively |
| `plot_scanner_layouts.py` | `python plot_scanner_layouts.py <file.tensor> <pos_idx,...>` — 2D matplotlib plot of detector units + plate segments + FOV rectangle |
| `transform_scanner_multiple_positions.py` | Applies rotational/translational multi-position transforms to a base layout |

## Dependencies

- `torch` (PyTorch) — tensor math, geometry rotation, file I/O
- `matplotlib` — 2D/3D visualization
- `numpy` — auxiliary math

## Running a layout generator

Each `generate_layout.py` / `generate_*_3d.py` is a standalone script. Edit the `cfg` dict at the top, then run directly:

```bash
cd layouts/mph_layout
python generate_layout.py

cd layouts/mph_layout_3d
python generate_mph_scanner_3d.py

cd layouts/sct_layout_3d
python generate_sct_scanner_3d.py
```

Output `.tensor` files default to `data/scanner_layouts/` relative to the repo root (3D layouts) or a configured `vscratch` path (2D MPH layout).

## Helper modules

Each layout directory contains a `helper.py` / `helper_3d.py` / `helper_sct_3d.py` with geometry primitives:
- `generate_transaxial_spect_geometry()` — 2D MPH pinhole geometry
- `generate_transaxial_spect_geometry_3d()` — 3D extruded MPH geometry
- `rotate_and_repeat_4gon()` — rotational tiling of quad polygons
- `extrude_quads_to_hexahedra()` — 2D quad → 3D hex extrusion
- `generate_md5_from_tensors()` — reproducible scanner identity hash
- `plot_hexahedra_mpl3d()` / `autoscale_3d_to_points()` — 3D visualization helpers
