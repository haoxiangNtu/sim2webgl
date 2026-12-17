# sim2webgl

Convert 3D finite-element (FEM/FEA), discrete-element (DEM), CFD, and CAD surface meshes (`.stl`, `.npz`, `.vtu`, `.vtk`, `.obj`, `.ply`) into a **single self-contained offline WebGL2 HTML file** (typically `150 KB` to `850 KB`) with zero external JavaScript dependencies and no web server required.

Designed for journal supplementary material ZIPs, thesis appendices, GitHub Pages project pages, and sending interactive 3D stress/pressure results to collaborators or clients over email.

## Installation

```bash
pip install sim2webgl

# Optional loaders for VTK (.vtu/.vtk) and OBJ/PLY formats:
pip install "sim2webgl[mesh]"
```

Or install directly from GitHub:

```bash
pip install git+https://github.com/haoxiangNtu/sim2webgl.git
```

## Quickstart

### 1. Command Line

```bash
# Run built-in arch bending stress demo -> viewer.html
sim2webgl --demo -o arch_demo.html

# Convert an STL mesh (pure NumPy loader, zero extra dependencies)
sim2webgl specimen.stl --title "TPMS Lattice Geometry" -o lattice.html

# Convert a FEniCS / OpenFOAM / Chrono surface VTU with a point-data field
sim2webgl result_surface.vtu --field von_mises --unit MPa -o fig4_stress.html
```

Open `fig4_stress.html` directly from disk (`file:///...`) in any desktop or mobile browser.

### 2. Python API (FEniCSx / Abaqus / Project Chrono / PyTorch / NumPy)

```python
import numpy as np
from sim2webgl import export_webgl2_html

# vertices: (N, 3) float32, faces: (M, 3) uint32, scalar: (N,) float32
info = export_webgl2_html(
    vertices=verts,
    faces=faces,
    scalar=contact_pressure_kpa,
    field_name="Contact Pressure",
    unit="kPa",
    title="Plantar Contact Benchmark",
    out_html="supplementary_fig2.html",
)
print(info)
```

## Community Edition vs. Sim2WebGL Pro

| Capability | `sim2webgl` (MIT) | [Sim2WebGL Pro](https://lhxplorer3.gumroad.com/l/sim2webgl-pro) (`$39` / `$119`) |
| :--- | :--- | :--- |
| Zero-server single-file WebGL2 HTML (`file://` offline) | Yes | Yes |
| Maximum triangle count per HTML export | `25,000` triangles | `1,000,000+` triangles |
| Scalar fields per HTML viewer | Single field | Multi-field dropdown switcher |
| GLSL colormaps | Viridis | Turbo, Viridis, Plasma, Coolwarm |
| Real-time X / Y / Z shader cross-section clipping slicer | No | Yes (live interior inspection) |
| Deformation vector warp & load-step animation | No | Yes (`0x` to `3x` warp amplification) |
| Built-in paper BibTeX citation modal | No | Yes |

For dense 3D meshes (`> 25,000` faces), internal cross-section slicing, multi-field trajectories, and paper showcase headers, download **Sim2WebGL Pro**:
https://lhxplorer3.gumroad.com/l/sim2webgl-pro

## License

MIT License (Community Edition).
