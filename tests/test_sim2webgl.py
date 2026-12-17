"""Unit tests for sim2webgl Community Edition."""

from pathlib import Path
import tempfile
import numpy as np

from sim2webgl import MAX_COMMUNITY_TRIANGLES, MeshSizeLimitError, export_webgl2_html
from sim2webgl.cli import main


def test_demo_cli_and_pro_boundary():
    with tempfile.TemporaryDirectory() as tmp:
        out_html = Path(tmp) / "arch.html"
        rc = main(["--demo", "-o", str(out_html)])
        assert rc == 0
        text = out_html.read_text(encoding="utf-8")
        assert "webgl2" in text
        assert "lhxplorer3.gumroad.com/l/sim2webgl-pro" in text

        # Verify >25,000 triangle boundary points cleanly to Sim2WebGL Pro
        v = np.zeros((100, 3), dtype=np.float32)
        f = np.zeros((MAX_COMMUNITY_TRIANGLES + 1, 3), dtype=np.uint32)
        try:
            export_webgl2_html(v, f, out_html=Path(tmp) / "big.html")
            raise AssertionError("Expected MeshSizeLimitError")
        except MeshSizeLimitError as exc:
            assert "sim2webgl-pro" in str(exc)


if __name__ == "__main__":
    test_demo_cli_and_pro_boundary()
    print("ALL_TESTS_PASSED")
