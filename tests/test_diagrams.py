"""Unit and integration tests for AeroGuard architecture and pipeline diagrams.

Verifies that ``scripts/make_diagrams.py`` generates all three publication-quality
diagrams (pipeline_diagram.png, cnn_architecture.png, decision_flow.png) with:
- Non-empty file size (> 100 KB each).
- Widescreen slide resolution (width >= 1600 px at 150 dpi).
- Valid image formats readable by Pillow.
- Execution via both direct module functions and CLI.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image

from aeroguard.config import FIGURES_DIR, ROOT
from scripts.make_diagrams import (
    build_cnn_architecture_diagram,
    build_decision_flow_diagram,
    build_pipeline_diagram,
)


def test_diagram_generators_work_in_tmp_path(tmp_path: Path) -> None:
    """Verify diagram builder functions successfully output valid PNGs in an isolated directory."""
    pipe_path = tmp_path / "test_pipeline.png"
    cnn_path = tmp_path / "test_cnn.png"
    dec_path = tmp_path / "test_decision.png"

    res_pipe = build_pipeline_diagram(pipe_path, dpi=150)
    res_cnn = build_cnn_architecture_diagram(cnn_path, dpi=150)
    res_dec = build_decision_flow_diagram(dec_path, dpi=150)

    for p in (res_pipe, res_cnn, res_dec):
        assert p.is_file(), f"Expected file {p} to exist."
        assert p.stat().st_size > 50_000, f"File {p} small: {p.stat().st_size} bytes."

        with Image.open(p) as img:
            assert img.format == "PNG", f"File {p} is not a PNG: {img.format}"
            width, height = img.size
            assert width >= 1600, f"Image {p.name} width {width} < 1600 px requirement."
            assert height >= 1000, f"Image {p.name} height {height} < 1000 px."


def test_canonical_diagrams_exist_and_meet_slide_specs() -> None:
    """Verify that canonical diagrams in reports/figures/ exist and satisfy SPEC criteria."""
    diagrams = [
        "pipeline_diagram.png",
        "cnn_architecture.png",
        "decision_flow.png",
    ]

    for fname in diagrams:
        fpath = FIGURES_DIR / fname
        assert fpath.is_file(), f"Canonical diagram missing: {fpath}"
        assert fpath.stat().st_size > 100_000, f"{fname} too small: {fpath.stat().st_size} B"

        with Image.open(fpath) as img:
            assert img.format == "PNG", f"{fname} is not a valid PNG."
            w, h = img.size
            assert w >= 1600, f"{fname} width {w} px does not meet >= 1600 px slide requirement."
            assert h >= 1000, f"{fname} height {h} px is unexpectedly small."


def test_make_diagrams_cli_runs_successfully(tmp_path: Path) -> None:
    """Verify CLI entry point of scripts/make_diagrams.py executes cleanly."""
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "make_diagrams.py"),
        "--out-dir",
        str(tmp_path),
        "--dpi",
        "150",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI failed with code {proc.returncode}:\n{proc.stderr}"
    assert "Generated 3 diagrams successfully" in proc.stdout

    for name in ["pipeline_diagram.png", "cnn_architecture.png", "decision_flow.png"]:
        created = tmp_path / name
        assert created.is_file()
        assert created.stat().st_size > 50_000
