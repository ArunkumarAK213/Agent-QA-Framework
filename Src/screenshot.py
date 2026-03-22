"""
AgentQA - Visual Regression
Screenshot capture and pixel-diff comparison for UI stability testing.
Baselines are stored per-environment; comparisons run on every test run.
"""
import asyncio
import hashlib
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from playwright.async_api import Page

try:
    from pixelmatch.contrib.PIL import pixelmatch
    from PIL import Image
    HAS_PIXELMATCH = True
except ImportError:
    HAS_PIXELMATCH = False
    print("[Visual] pixelmatch not installed. Run: pip install pixelmatch Pillow")

BASELINE_DIR = Path("reports/visual/baselines")
DIFF_DIR = Path("reports/visual/diffs")
ACTUAL_DIR = Path("reports/visual/actuals")


@dataclass
class VisualResult:
    test_name: str
    passed: bool
    diff_percentage: float        # 0.0–100.0
    threshold_percentage: float   # Configured tolerance
    baseline_path: Optional[Path] = None
    actual_path: Optional[Path] = None
    diff_path: Optional[Path] = None
    is_new_baseline: bool = False  # True if no baseline existed yet
    error: Optional[str] = None


def _ensure_dirs():
    for d in [BASELINE_DIR, DIFF_DIR, ACTUAL_DIR]:
        d.mkdir(parents=True, exist_ok=True)


async def capture_screenshot(
    page: Page,
    name: str,
    full_page: bool = False,
    clip: Optional[dict] = None,
) -> Path:
    """Capture a screenshot and save it to the actuals directory."""
    _ensure_dirs()
    # Sanitize name for filesystem
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    path = ACTUAL_DIR / f"{safe_name}.png"
    kwargs = {"path": str(path), "full_page": full_page}
    if clip:
        kwargs["clip"] = clip
    await page.screenshot(**kwargs)
    return path


async def compare_screenshot(
    page: Page,
    test_name: str,
    threshold_percentage: float = 0.1,
    full_page: bool = False,
    update_baseline: bool = False,
) -> VisualResult:
    """
    Capture a screenshot and compare it to the stored baseline.
    If no baseline exists, the current screenshot becomes the baseline.

    Args:
        page: Playwright Page object
        test_name: Unique name for this visual checkpoint
        threshold_percentage: Maximum allowed pixel difference (0.1 = 0.1%)
        full_page: Capture full scrollable page vs visible viewport
        update_baseline: Force-update baseline even if one exists

    Returns:
        VisualResult with pass/fail and diff details
    """
    _ensure_dirs()
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in test_name)

    actual_path = await capture_screenshot(page, test_name, full_page=full_page)
    baseline_path = BASELINE_DIR / f"{safe_name}.png"
    diff_path = DIFF_DIR / f"{safe_name}_diff.png"

    # No baseline yet — create it and pass
    if not baseline_path.exists() or update_baseline:
        import shutil
        shutil.copy(actual_path, baseline_path)
        return VisualResult(
            test_name=test_name,
            passed=True,
            diff_percentage=0.0,
            threshold_percentage=threshold_percentage,
            baseline_path=baseline_path,
            actual_path=actual_path,
            is_new_baseline=True,
        )

    if not HAS_PIXELMATCH:
        return VisualResult(
            test_name=test_name,
            passed=False,
            diff_percentage=0.0,
            threshold_percentage=threshold_percentage,
            error="pixelmatch not installed: pip install pixelmatch Pillow",
        )

    # Load both images and run pixel diff
    img_expected = Image.open(baseline_path).convert("RGBA")
    img_actual = Image.open(actual_path).convert("RGBA")

    # Resize actual to match baseline dimensions if they differ (e.g., after viewport change)
    if img_expected.size != img_actual.size:
        img_actual = img_actual.resize(img_expected.size, Image.LANCZOS)

    img_diff = Image.new("RGBA", img_expected.size)
    num_diff_pixels = pixelmatch(
        img_expected, img_actual, img_diff,
        threshold=0.1,         # Per-pixel color tolerance
        includeAA=False,       # Ignore anti-aliasing differences
    )
    img_diff.save(diff_path)

    total_pixels = img_expected.size[0] * img_expected.size[1]
    diff_percentage = (num_diff_pixels / total_pixels) * 100

    return VisualResult(
        test_name=test_name,
        passed=diff_percentage <= threshold_percentage,
        diff_percentage=round(diff_percentage, 4),
        threshold_percentage=threshold_percentage,
        baseline_path=baseline_path,
        actual_path=actual_path,
        diff_path=diff_path,
    )


async def update_all_baselines(page: Page, test_names: list[str]) -> list[Path]:
    """Bulk-update all baselines. Run after intentional UI changes."""
    updated = []
    for name in test_names:
        result = await compare_screenshot(page, name, update_baseline=True)
        if result.baseline_path:
            updated.append(result.baseline_path)
            print(f"[Visual] Baseline updated: {result.baseline_path}")
    return updated
