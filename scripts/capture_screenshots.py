"""Capture chrome-free 1600 px screenshots of the AeroGuard Streamlit app.

Launches ``app.py`` in the background via Streamlit, drives each interactive
workflow (Engine Inspector states across SAFE TO FLY / PLAN SOON / PULL NOW,
cost-ratio R slider sensitivity from R_MIN to R_MAX, Fleet Overview, Model
Performance benchmarks and Policy Simulation, CSV upload success and error
handling, and How It Works documentation) with headless Chromium via Playwright,
saves PNGs into ``reports/screenshots/``, and cleanly terminates the background
Streamlit server.
"""

from __future__ import annotations

import argparse
import logging
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aeroguard.config import (  # noqa: E402
    DATA_SAMPLE,
    R_DEFAULT,
    R_MAX,
    R_MIN,
    ROOT,
    SCREENSHOTS_DIR,
)
from aeroguard.utils import ensure_dir  # noqa: E402

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page

logger = logging.getLogger(__name__)

DEFAULT_PORT: int = 8501
DEFAULT_WIDTH: int = 1600
DEFAULT_HEIGHT: int = 1240
SERVER_STARTUP_TIMEOUT_S: float = 60.0
UI_TIMEOUT_MS: int = 120000


def _wait_for_server(url: str, timeout: float = SERVER_STARTUP_TIMEOUT_S) -> None:
    """Poll the local Streamlit HTTP server until it returns status 200.

    Args:
        url: Base HTTP URL of the Streamlit server.
        timeout: Maximum seconds to wait before raising ``TimeoutError``.

    Raises:
        TimeoutError: If the server does not respond with HTTP 200 within ``timeout``.
    """
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError) as exc:
            last_error = exc
        time.sleep(0.5)
    raise TimeoutError(f"Streamlit server at {url} did not become ready: {last_error}")


def _stop_server(proc: subprocess.Popen[bytes]) -> None:
    """Terminate the background Streamlit server process and its process tree.

    Args:
        proc: Running ``subprocess.Popen`` handle for Streamlit.
    """
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
        return
    except subprocess.TimeoutExpired:
        pass

    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            check=False,
            capture_output=True,
            text=True,
        )
    else:
        proc.kill()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        logger.warning("Timed out waiting for Streamlit PID %d to exit.", proc.pid)


def _wait_streamlit_idle(page: Page, settle_ms: int = 900) -> None:
    """Wait until Streamlit finishes running and charts/images settle.

    Args:
        page: Active Playwright ``Page``.
        settle_ms: Additional settle wait in milliseconds after Streamlit reports idle.

    Raises:
        RuntimeError: If an unhandled Streamlit exception box appears in the DOM.
    """
    page.wait_for_function(
        """() => {
            const app = document.querySelector('[data-testid="stApp"]');
            if (!app) return false;
            if (app.getAttribute('data-test-script-state') !== 'notRunning') return false;
            const spinners = document.querySelectorAll('[data-testid="stSpinner"]');
            if (spinners.length > 0) return false;
            return true;
        }""",
        timeout=UI_TIMEOUT_MS,
    )
    page.wait_for_function(
        """() => {
            const imgs = Array.from(document.querySelectorAll('img'));
            return imgs.every(img => img.complete);
        }""",
        timeout=UI_TIMEOUT_MS,
    )
    page.wait_for_timeout(settle_ms)
    exc_count = page.locator('[data-testid="stException"]').count()
    if exc_count > 0:
        err_text = page.locator('[data-testid="stException"]').first.inner_text()
        raise RuntimeError(f"Streamlit rendered an exception: {err_text}")


def _scroll_main_to_top(page: Page) -> None:
    """Scroll the main Streamlit pane and viewport cleanly back to the top."""
    page.evaluate(
        """() => {
            window.scrollTo(0, 0);
            for (const sel of [
                '[data-testid="stMain"]',
                'section.main',
                '[data-testid="stAppViewContainer"]'
            ]) {
                const el = document.querySelector(sel);
                if (el) el.scrollTop = 0;
            }
        }"""
    )
    page.wait_for_timeout(200)


def _scroll_heading_into_view(page: Page, heading_text: str) -> None:
    """Scroll the first visible heading matching ``heading_text`` to top of view."""
    locator = page.get_by_role("heading", name=heading_text).first
    locator.wait_for(state="visible", timeout=UI_TIMEOUT_MS)
    locator.evaluate("el => el.scrollIntoView({block: 'start', behavior: 'instant'})")
    page.wait_for_timeout(500)


def _select_tab(page: Page, tab_label_part: str) -> None:
    """Click a top-level Streamlit tab whose label contains ``tab_label_part``."""
    tab = page.get_by_role("tab", name=re.compile(re.escape(tab_label_part)))
    tab.first.click()
    _wait_streamlit_idle(page)


def _select_radio(page: Page, option_text: str) -> None:
    """Select a visible Streamlit radio option matching ``option_text``."""
    radio_label = (
        page.locator('[data-testid="stRadio"] label')
        .filter(has_text=re.compile(rf"^{re.escape(option_text)}$"))
        .first
    )
    radio_label.click()
    _wait_streamlit_idle(page)


def _select_main_selectbox(page: Page, option_text: str, label: str = "Select Engine ID") -> None:
    """Choose an option from a Streamlit combobox selectbox by aria label.

    Args:
        page: Active Playwright ``Page``.
        option_text: Exact visible option text to select.
        label: Accessible ``aria-label`` of the combobox widget.
    """
    combobox = page.get_by_role("combobox", name=label).first
    combobox.wait_for(state="visible", timeout=UI_TIMEOUT_MS)
    combobox.click()

    listbox = page.locator('[role="listbox"]').last
    listbox.wait_for(state="visible", timeout=UI_TIMEOUT_MS)

    combobox.fill(option_text)
    page.wait_for_timeout(250)

    option = (
        listbox.locator('[role="option"]')
        .filter(has_text=re.compile(rf"^{re.escape(option_text)}$"))
        .first
    )
    if option.count() > 0:
        option.click()
    else:
        page.keyboard.press("Enter")
    _wait_streamlit_idle(page)


def _set_slider_value(page: Page, slider: Locator, target: float) -> None:
    """Move a Streamlit React-Aria range slider cleanly to ``target`` and commit.

    Args:
        page: Active Playwright ``Page``.
        slider: Locator targeting the slider ``<input type="range">``.
        target: Desired numeric slider value.

    Raises:
        RuntimeError: If the slider does not reach ``target`` within bounds.
    """
    slider.wait_for(state="attached", timeout=UI_TIMEOUT_MS)
    min_val = float(slider.get_attribute("min") or 0.0)
    max_val = float(slider.get_attribute("max") or 100.0)
    step_val = float(slider.get_attribute("step") or 1.0)
    cur_val = float(slider.input_value() or min_val)

    if abs(cur_val - target) < 1e-6:
        return

    if abs(target - min_val) < 1e-6:
        slider.focus()
        slider.press("Home")
        page.wait_for_timeout(300)
        _wait_streamlit_idle(page)
        return

    if abs(target - max_val) < 1e-6:
        slider.focus()
        slider.press("End")
        page.wait_for_timeout(300)
        _wait_streamlit_idle(page)
        return

    # Click the horizontal track container to jump near target, triggering React Aria commit
    track = slider.locator(
        "xpath=ancestor::div[@role='group'][1]//div[@data-orientation='horizontal']"
    ).first
    box = track.bounding_box()
    if box is None:
        raise RuntimeError("Could not determine slider track bounding box.")

    frac = (target - min_val) / max(max_val - min_val, 1e-9)
    click_x = box["x"] + box["width"] * frac
    click_y = box["y"] + box["height"] * 0.5
    page.mouse.click(click_x, click_y)
    page.wait_for_timeout(400)
    _wait_streamlit_idle(page, settle_ms=400)

    # Fine-step with arrow keys until exact target is reached
    max_steps = int(abs(max_val - min_val) / max(step_val, 1e-9)) + 5
    for _ in range(min(max_steps, 40)):
        cur_val = float(slider.input_value() or min_val)
        diff = target - cur_val
        if abs(diff) < step_val * 0.5:
            break
        slider.focus()
        slider.press("ArrowRight" if diff > 0 else "ArrowLeft")
        page.wait_for_timeout(120)

    page.wait_for_timeout(400)
    _wait_streamlit_idle(page)
    final_val = float(slider.input_value() or min_val)
    if abs(final_val - target) > step_val * 0.5:
        raise RuntimeError(f"Failed to set slider to {target}; got {final_val}.")


def _save_png(page: Page, out_dir: Path, filename: str) -> Path:
    """Capture a PNG screenshot of the clean app viewport and return its path."""
    target_path = out_dir / filename
    page.screenshot(path=str(target_path), type="png", animations="disabled")
    logger.info("Saved %s", target_path)
    return target_path


def capture_all_screenshots(
    out_dir: Path = SCREENSHOTS_DIR,
    port: int = DEFAULT_PORT,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> list[Path]:
    """Start AeroGuard in background, capture all 11 screenshots, and stop the app.

    Args:
        out_dir: Output directory for PNG files (defaults to ``SCREENSHOTS_DIR``).
        port: Local TCP port for the temporary Streamlit server.
        width: Headless Chromium viewport width in pixels (chrome excluded).
        height: Headless Chromium viewport height in pixels (chrome excluded).

    Returns:
        List of saved screenshot ``Path`` objects in capture order.

    Raises:
        RuntimeError: If Playwright is unavailable or a required UI assertion fails.
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright is required to capture screenshots. Install it via "
            "`.\\.venv\\Scripts\\python.exe -m pip install playwright` and "
            "`.\\.venv\\Scripts\\python.exe -m playwright install chromium`."
        ) from exc

    ensure_dir(out_dir)
    app_path = ROOT / "app.py"
    url = f"http://127.0.0.1:{port}"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(port),
        "--server.headless",
        "true",
    ]

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    saved: list[Path] = []
    try:
        _wait_for_server(url)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": width, "height": height},
                device_scale_factor=1,
            )
            page = context.new_page()
            page.set_default_timeout(UI_TIMEOUT_MS)

            page.goto(url, wait_until="domcontentloaded")
            page.get_by_text("AeroGuard: Jet Engine RUL").wait_for(
                state="visible",
                timeout=UI_TIMEOUT_MS,
            )
            _wait_streamlit_idle(page)

            # 01–03: Holdout Engine 7 across SAFE TO FLY (cycle 1), PLAN SOON (178), PULL NOW (259)
            _select_radio(page, "Holdout run-to-failure engines")
            _select_main_selectbox(page, "7", label="Select Engine ID")

            cycle_slider = page.get_by_role("slider", name="Inspection Cycle (window ends here)")
            _set_slider_value(page, cycle_slider, 1.0)
            page.get_by_text("Decision RUL: 124.5 cycles").wait_for(
                state="visible", timeout=UI_TIMEOUT_MS
            )
            page.get_by_text("Cycle 1", exact=True).wait_for(state="visible", timeout=UI_TIMEOUT_MS)
            _scroll_main_to_top(page)
            saved.append(_save_png(page, out_dir, "01_inspector_safe.png"))

            _set_slider_value(page, cycle_slider, 178.0)
            page.get_by_text("Decision RUL: 39.2 cycles").wait_for(
                state="visible", timeout=UI_TIMEOUT_MS
            )
            page.get_by_text("Cycle 178", exact=True).wait_for(
                state="visible", timeout=UI_TIMEOUT_MS
            )
            _scroll_main_to_top(page)
            saved.append(_save_png(page, out_dir, "02_inspector_plan.png"))

            _set_slider_value(page, cycle_slider, 259.0)
            page.get_by_text("Decision RUL: 0.0 cycles").wait_for(
                state="visible", timeout=UI_TIMEOUT_MS
            )
            page.get_by_text("Cycle 259", exact=True).wait_for(
                state="visible", timeout=UI_TIMEOUT_MS
            )
            _scroll_main_to_top(page)
            saved.append(_save_png(page, out_dir, "03_inspector_pull.png"))

            # 04–05: Official test fleet Engine 40 (last cycle 133) at R=R_MIN (1) vs R=R_MAX (20)
            _select_radio(page, "Official test fleet")
            _select_main_selectbox(page, "40", label="Select Engine ID")

            r_slider = page.get_by_role(
                "slider", name="Cost ratio R (penalty for late vs. early pull)"
            )
            _set_slider_value(page, r_slider, float(R_MIN))
            page.get_by_text("Decision RUL: 32.8 cycles").wait_for(
                state="visible", timeout=UI_TIMEOUT_MS
            )
            _scroll_main_to_top(page)
            saved.append(_save_png(page, out_dir, "04_slider_R1.png"))

            _set_slider_value(page, r_slider, float(R_MAX))
            page.get_by_text("Decision RUL: 13.1 cycles").wait_for(
                state="visible", timeout=UI_TIMEOUT_MS
            )
            _scroll_main_to_top(page)
            saved.append(_save_png(page, out_dir, "05_slider_R20.png"))

            # Reset to clean default R=R_DEFAULT before Tab 2–4 captures
            page.goto(url, wait_until="domcontentloaded")
            page.get_by_text("AeroGuard: Jet Engine RUL").wait_for(
                state="visible",
                timeout=UI_TIMEOUT_MS,
            )
            _wait_streamlit_idle(page)
            r_slider = page.get_by_role(
                "slider", name="Cost ratio R (penalty for late vs. early pull)"
            )
            cur_r = float(r_slider.input_value() or R_DEFAULT)
            if abs(cur_r - float(R_DEFAULT)) > 1e-6:
                _set_slider_value(page, r_slider, float(R_DEFAULT))

            # 06: Tab 2 Fleet Overview
            _select_tab(page, "Fleet Overview")
            page.get_by_text("Prioritised Maintenance Schedule").wait_for(
                state="visible",
                timeout=UI_TIMEOUT_MS,
            )
            _scroll_heading_into_view(page, "Look at these first")
            saved.append(_save_png(page, out_dir, "06_fleet_overview.png"))

            # 07: Tab 3 Model Performance (top: benchmark comparison + scatter plot)
            _select_tab(page, "Model Performance")
            page.get_by_text("1. Benchmark Model Comparison").wait_for(
                state="visible",
                timeout=UI_TIMEOUT_MS,
            )
            _scroll_main_to_top(page)
            saved.append(_save_png(page, out_dir, "07_model_performance.png"))

            # 08: Tab 3 Section 4 Policy Simulation interactive curves
            _scroll_heading_into_view(page, "4. Policy Simulation & Cost Optimization")
            _wait_streamlit_idle(page, settle_ms=600)
            saved.append(_save_png(page, out_dir, "08_policy_simulation.png"))

            # 09–10: Tab 1 Upload CSV success (degrading engine) & error (malformed CSV)
            _select_tab(page, "Engine Inspector")
            _select_radio(page, "Upload CSV")
            file_input = page.locator('[data-testid="stFileUploader"] input[type="file"]').first
            file_input.wait_for(state="attached", timeout=UI_TIMEOUT_MS)

            file_input.set_input_files(str(DATA_SAMPLE / "sample_degrading_engine.csv"))
            _wait_streamlit_idle(page, settle_ms=1100)
            page.get_by_text("PLAN SOON").first.wait_for(state="visible", timeout=UI_TIMEOUT_MS)
            _scroll_main_to_top(page)
            saved.append(_save_png(page, out_dir, "09_upload_success.png"))

            # Clear previous uploaded file if clear button is rendered, then upload malformed CSV
            clear_btn = page.locator('[data-testid="stFileUploaderDeleteBtn"] button').first
            if clear_btn.count() > 0:
                clear_btn.click()
                _wait_streamlit_idle(page, settle_ms=400)

            file_input = page.locator('[data-testid="stFileUploader"] input[type="file"]').first
            file_input.set_input_files(str(DATA_SAMPLE / "sample_malformed.csv"))
            _wait_streamlit_idle(page, settle_ms=800)
            page.get_by_text("Missing required column(s): sensor_11.").wait_for(
                state="visible",
                timeout=UI_TIMEOUT_MS,
            )
            _scroll_main_to_top(page)
            saved.append(_save_png(page, out_dir, "10_upload_error.png"))

            # 11: Tab 4 How it works (scroll slightly to show Problem Statement + Pipeline Diagram)
            _select_tab(page, "How it works")
            page.get_by_text("How It Works: Methodology & Architecture").wait_for(
                state="visible",
                timeout=UI_TIMEOUT_MS,
            )
            _scroll_heading_into_view(page, "1. Problem Statement & Target Persona")
            _wait_streamlit_idle(page, settle_ms=500)
            saved.append(_save_png(page, out_dir, "11_how_it_works.png"))

            browser.close()
    finally:
        _stop_server(proc)

    return saved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for screenshot capture.

    Args:
        argv: Optional list of argument strings (defaults to ``sys.argv[1:]``).

    Returns:
        Parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(
        description="Capture 1600 px screenshots of the AeroGuard Streamlit app via Playwright."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=SCREENSHOTS_DIR,
        help="Destination directory for screenshot PNGs.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="TCP port for the temporary local Streamlit server.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_WIDTH,
        help="Browser viewport width in pixels.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_HEIGHT,
        help="Browser viewport height in pixels.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for capturing AeroGuard application screenshots."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args(argv)
    paths = capture_all_screenshots(
        out_dir=args.out_dir,
        port=args.port,
        width=args.width,
        height=args.height,
    )
    print(f"Captured {len(paths)} screenshots in {args.out_dir}:")
    for p in paths:
        print(f"  - {p.name} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
