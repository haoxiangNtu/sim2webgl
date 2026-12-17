"""CLI entrypoint for sim2webgl."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import MeshSizeLimitError, PRO_URL, export_webgl2_html, load_stl_numpy


def _make_demo_arch_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a clean 3D arch shell with synthetic von Mises bending stress for --demo."""
    nu, nv = 60, 28
    u = np.linspace(0.0, math.pi, nu, dtype=np.float32)
    v = np.linspace(-18.0, 18.0, nv, dtype=np.float32)
    UU, VV = np.meshgrid(u, v, indexing="ij")
    R = 45.0
    x = R * np.cos(UU)
    z = R * np.sin(UU)
    y = VV
    verts = np.column_stack([x.ravel(), y.ravel(), z.ravel()]).astype(np.float32)
    faces = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            a = i * nv + j
            b = (i + 1) * nv + j
            c = (i + 1) * nv + (j + 1)
            d = i * nv + (j + 1)
            faces.append([a, b, c])
            faces.append([a, c, d])
    faces_arr = np.asarray(faces, dtype=np.uint32)
    crown = np.clip(np.sin(UU).ravel(), 0.0, 1.0)
    edge = np.clip(1.0 - (np.abs(VV).ravel() / 18.0) ** 2, 0.0, 1.0)
    stress_mpa = (14.0 + 96.0 * (crown ** 2.2) * (0.45 + 0.55 * edge)).astype(np.float32)
    return verts, faces_arr, stress_mpa


def _load_any_mesh(path: Path, field_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, str]:
    ext = path.suffix.lower()
    if ext == ".npz":
        data = np.load(path)
        verts = data["vertices"]
        faces = data["faces"]
        if field_key and field_key in data.files:
            return verts, faces, data[field_key], field_key
        for k in data.files:
            if k not in ("vertices", "faces", "displacement"):
                return verts, faces, data[k], k
        return verts, faces, None, "Coordinate Z"
    if ext == ".stl":
        verts, faces = load_stl_numpy(path)
        return verts, faces, None, "Coordinate Z"
    if ext in (".vtu", ".vtk", ".xdmf"):
        try:
            import meshio
        except ImportError as exc:
            raise RuntimeError("Install optional VTK support via: pip install 'sim2webgl[mesh]'") from exc
        m = meshio.read(str(path))
        verts = np.asarray(m.points[:, :3], dtype=np.float32)
        tri_blocks = [c.data for c in m.cells if c.type == "triangle"]
        if not tri_blocks:
            raise RuntimeError(f"No surface triangle cells found in {path.name}; extract surface triangles first.")
        faces = np.vstack(tri_blocks).astype(np.uint32)
        scalar = None
        fname = "Coordinate Z"
        if field_key and field_key in m.point_data:
            arr = np.asarray(m.point_data[field_key])
            scalar = np.linalg.norm(arr, axis=1) if arr.ndim > 1 else arr
            fname = field_key
        elif m.point_data:
            k0 = next(iter(m.point_data))
            arr = np.asarray(m.point_data[k0])
            scalar = np.linalg.norm(arr, axis=1) if arr.ndim > 1 else arr
            fname = k0
        return verts, faces, scalar, fname

    try:
        import trimesh
    except ImportError as exc:
        raise RuntimeError("Install optional mesh loaders via: pip install 'sim2webgl[mesh]'") from exc
    tm = trimesh.load(str(path), force="mesh")
    return np.asarray(tm.vertices, dtype=np.float32), np.asarray(tm.faces, dtype=np.uint32), None, "Coordinate Z"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sim2webgl",
        description="Export a 3D mesh (.stl, .npz, .vtu, .vtk, .obj, .ply) to a single offline WebGL2 HTML file.",
    )
    parser.add_argument("input", nargs="?", default="", help="Input mesh or .npz archive")
    parser.add_argument("-o", "--out", default="viewer.html", help="Output HTML file path (default: viewer.html)")
    parser.add_argument("--field", default="", help="Point-data / array name to visualize")
    parser.add_argument("--unit", default="", help="Physical unit label (e.g. kPa, MPa, m/s)")
    parser.add_argument("--title", default="3D Simulation WebGL2 Viewer", help="Viewer header title")
    parser.add_argument("--demo", action="store_true", help="Generate a demo FEM arch HTML viewer")
    parser.add_argument("--pro", action="store_true", help="Show Sim2WebGL Pro capabilities and link")
    args = parser.parse_args(argv)

    if args.pro:
        print(
            "Sim2WebGL Pro ($39 Personal / $119 Research Group):\n"
            "  - 1,000,000+ triangle meshes (<1 MB single-file HTML)\n"
            "  - Real-time X / Y / Z fragment-shader cross-section clipping plane\n"
            "  - Multi-field dropdown + 4 scientific colormaps (Turbo, Viridis, Plasma, Coolwarm)\n"
            "  - Deformation load-step animation & 1-click BibTeX citation modal\n"
            f"  Download: {PRO_URL}"
        )
        return 0

    if args.demo:
        verts, faces, stress = _make_demo_arch_mesh()
        info = export_webgl2_html(
            verts, faces, scalar=stress, field_name="von Mises Stress", unit="MPa",
            title="Arch Bending Stress Demo (sim2webgl)", out_html=args.out,
        )
        print(json.dumps(info, indent=2))
        return 0

    if not args.input:
        parser.print_help()
        return 1

    try:
        verts, faces, scalar, fname = _load_any_mesh(Path(args.input), args.field)
        info = export_webgl2_html(
            verts, faces, scalar=scalar, field_name=fname, unit=args.unit,
            title=args.title, out_html=args.out,
        )
        print(json.dumps(info, indent=2))
        return 0
    except MeshSizeLimitError as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
