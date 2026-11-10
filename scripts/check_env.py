"""Verify the AeroGuard Python environment, dependencies, and GPU/CPU execution.

This script is run after creating or updating `.venv` to confirm that all
required runtime libraries import cleanly, PyTorch executes on CPU (and CUDA
when available), LightGBM fits on synthetic rows, and SHAP/Streamlit load
without error.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import sys
import traceback

RUNTIME_PACKAGES: tuple[tuple[str, str], ...] = (
    ("torch", "torch"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("lightgbm", "lightgbm"),
    ("shap", "shap"),
    ("matplotlib", "matplotlib"),
    ("plotly", "plotly"),
    ("streamlit", "streamlit"),
    ("joblib", "joblib"),
)

DEV_PACKAGES: tuple[str, ...] = (
    "pytest",
    "pytest-cov",
    "ruff",
    "python-pptx",
    "pypandoc_binary",
)


def check_packages() -> dict[str, str]:
    """Import required runtime packages and collect installed package versions.

    Returns:
        Mapping of distribution name to installed version string.

    Raises:
        RuntimeError: If any required runtime package cannot be imported.
    """
    versions: dict[str, str] = {}
    for dist_name, import_name in RUNTIME_PACKAGES:
        try:
            module = importlib.import_module(import_name)
        except Exception as exc:
            raise RuntimeError(f"Failed to import required package '{import_name}': {exc}") from exc
        version = getattr(module, "__version__", None)
        if version is None:
            version = importlib.metadata.version(dist_name)
        versions[dist_name] = str(version)

    for dist_name in DEV_PACKAGES:
        try:
            versions[dist_name] = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            versions[dist_name] = "not installed"

    return versions


def check_torch() -> str:
    """Verify PyTorch tensor matmul on CPU and, when available, CUDA.

    Returns:
        Active compute device string (`"cuda"` or `"cpu"`).

    Raises:
        RuntimeError: If CPU or CUDA tensor computation produces invalid output.
    """
    import torch

    try:
        cpu_a = torch.randn(16, 16, device="cpu")
        cpu_b = torch.randn(16, 16, device="cpu")
        cpu_c = cpu_a @ cpu_b
        if cpu_c.shape != (16, 16) or not torch.isfinite(cpu_c).all():
            raise RuntimeError("PyTorch CPU matmul produced invalid output.")
        print("PyTorch CPU matmul: OK")

        force_cpu = os.environ.get("AEROGUARD_DEVICE", "").strip().lower() == "cpu"
        if torch.cuda.is_available() and not force_cpu:
            gpu_name = torch.cuda.get_device_name(0)
            cuda_version = torch.version.cuda
            arch_list = torch.cuda.get_arch_list()
            print(f"CUDA GPU: {gpu_name}")
            print(f"CUDA version: {cuda_version}")
            print(f"CUDA arch list: {arch_list}")

            gpu_a = torch.randn(16, 16, device="cuda")
            gpu_b = torch.randn(16, 16, device="cuda")
            gpu_c = gpu_a @ gpu_b
            torch.cuda.synchronize()
            if gpu_c.shape != (16, 16) or not torch.isfinite(gpu_c).all():
                raise RuntimeError("PyTorch CUDA matmul produced invalid output.")
            print("PyTorch CUDA matmul: OK")
            return "cuda"

        reason = "AEROGUARD_DEVICE=cpu" if force_cpu else "CUDA unavailable"
        print(f"CUDA check skipped ({reason}); using CPU.")
        return "cpu"
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"PyTorch check failed: {exc}") from exc


def check_lightgbm_and_shap() -> None:
    """Run a tiny LightGBM fit on 50 random rows and verify SHAP + Streamlit.

    Raises:
        RuntimeError: If LightGBM fitting, SHAP explanation, or Streamlit check fails.
    """
    try:
        import lightgbm as lgb
        import numpy as np
        import shap
        import streamlit as st

        rng = np.random.default_rng(42)
        features = rng.normal(size=(50, 4))
        target = features @ np.array([1.5, -0.7, 0.3, 0.0]) + rng.normal(scale=0.1, size=50)

        model = lgb.LGBMRegressor(n_estimators=10, random_state=42, verbose=-1)
        model.fit(features, target)
        preds = model.predict(features[:5])
        if preds.shape != (5,) or not np.isfinite(preds).all():
            raise RuntimeError("LightGBM tiny fit/predict produced invalid output.")
        print("LightGBM tiny fit (50 rows): OK")

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(features[:5])
        if np.asarray(shap_values).shape != (5, 4):
            raise RuntimeError("SHAP TreeExplainer output shape mismatch.")
        print(f"SHAP import & TreeExplainer: OK (version {shap.__version__})")
        print(f"Streamlit import: OK (version {st.__version__})")
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"LightGBM/SHAP/Streamlit check failed: {exc}") from exc


def main() -> int:
    """Run all AeroGuard environment checks and report status.

    Returns:
        Process exit code (`0` on success, `1` on failure).
    """
    print(f"Python: {platform.python_version()} ({sys.executable})")
    try:
        versions = check_packages()
        print("Installed packages:")
        for name, version in versions.items():
            print(f"  - {name}: {version}")

        device = check_torch()
        check_lightgbm_and_shap()
    except RuntimeError as exc:
        print(f"ENV CHECK FAILED: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1

    print(f"ENV OK (device: {device})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
