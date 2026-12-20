"""Visual forensics for news screenshots and images (ELA + metadata + overlay edge checks)."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from io import BytesIO
from typing import Literal

import numpy as np
from PIL import ExifTags, Image, ImageChops, ImageEnhance

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


EDITING_SOFTWARE_SIGNATURES = (
    "photoshop",
    "gimp",
    "canva",
    "picsart",
    "snapseed",
    "pixellab",
    "illustrator",
    "coreldraw",
    "lightroom",
    "capcut",
    "inshot",
    "kinemaster",
    "meme",
)


@dataclass
class ImageForensicsResult:
    """Visual tampering and metadata diagnostics for an uploaded image."""

    tampering_score: float
    tampering_risk: Literal["low", "medium", "high"]
    mean_ela: float
    max_ela: float
    regional_ela_variance: float
    width: int
    height: int
    image_format: str
    software_tag: str | None
    metadata_warnings: list[str] = field(default_factory=list)
    forensic_findings: list[str] = field(default_factory=list)
    ela_heatmap_data_url: str | None = None


def _extract_metadata(image: Image.Image) -> tuple[str | None, list[str]]:
    warnings: list[str] = []
    software_tag: str | None = None

    info = image.info or {}
    for key in ("Software", "software", "Creator", "creator", "Producer"):
        if key in info and info[key]:
            software_tag = str(info[key]).strip()
            break

    try:
        exif = image.getexif()
    except Exception:
        exif = None

    if exif:
        for tag_id, value in exif.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
            if tag_name in {"Software", "ProcessingSoftware"} and value:
                software_tag = str(value).strip()
    elif (image.format or "").upper() == "JPEG":
        warnings.append(
            "EXIF metadata is absent or stripped (common in WhatsApp/social forwards or re-saved edits)."
        )

    if software_tag:
        lower_tag = software_tag.lower()
        if any(sig in lower_tag for sig in EDITING_SOFTWARE_SIGNATURES):
            warnings.append(f"Image metadata references editing software: {software_tag}.")
        else:
            warnings.append(f"Image software tag recorded: {software_tag}.")

    return software_tag, warnings


def _compute_overlay_sharpness_variance(rgb_array: np.ndarray) -> float:
    """Detect mismatched text-overlay sharpness across a 4x4 grid."""
    if cv2 is not None:
        gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        energy = np.abs(lap)
    else:
        gray = rgb_array.mean(axis=2)
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        energy = gx + gy

    h, w = energy.shape
    if h < 16 or w < 16:
        return 0.0
    cell_h, cell_w = max(1, h // 4), max(1, w // 4)
    region_means = []
    for r in range(4):
        for c in range(4):
            patch = energy[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
            if patch.size:
                region_means.append(float(patch.mean()))
    if len(region_means) < 2:
        return 0.0
    mean_val = float(np.mean(region_means)) or 1.0
    return float(np.std(region_means) / mean_val)


def analyze_image_forensics(image_bytes: bytes, *, ela_quality: int = 90) -> ImageForensicsResult:
    """Run Error Level Analysis (ELA), metadata inspection, and regional overlay checks."""
    with Image.open(BytesIO(image_bytes)) as opened:
        image_format = (opened.format or "UNKNOWN").upper()
        width, height = opened.size
        software_tag, metadata_warnings = _extract_metadata(opened)
        rgb_image = opened.convert("RGB")

    # Recompress at fixed JPEG quality to measure compression error residuals.
    recompressed_buf = BytesIO()
    rgb_image.save(recompressed_buf, format="JPEG", quality=ela_quality)
    recompressed_buf.seek(0)
    with Image.open(recompressed_buf) as recompressed:
        ela_diff = ImageChops.difference(rgb_image, recompressed)

    ela_array = np.asarray(ela_diff, dtype=np.float32)
    mean_ela = float(ela_array.mean())
    max_ela = float(ela_array.max())
    high_diff_ratio = float((ela_array.mean(axis=2) > 12.0).mean())

    # Divide ELA into a 4x4 grid; localized splicing creates high inter-region variance.
    gray_ela = ela_array.mean(axis=2)
    h, w = gray_ela.shape
    cell_h, cell_w = max(1, h // 4), max(1, w // 4)
    cell_means = []
    for r in range(4):
        for c in range(4):
            patch = gray_ela[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
            if patch.size:
                cell_means.append(float(patch.mean()))
    regional_variance = float(np.std(cell_means)) if cell_means else 0.0

    # Enhance ELA image for visual inspection in UI.
    extrema = ela_diff.getextrema()
    max_channel = max(channel_max for _, channel_max in extrema) or 1
    scale = min(30.0, 255.0 / max_channel)
    enhanced_ela = ImageEnhance.Brightness(ela_diff).enhance(scale)
    enhanced_ela.thumbnail((720, 720))
    heatmap_buf = BytesIO()
    enhanced_ela.save(heatmap_buf, format="PNG")
    heatmap_b64 = base64.b64encode(heatmap_buf.getvalue()).decode("ascii")
    ela_heatmap_data_url = f"data:image/png;base64,{heatmap_b64}"

    sharpness_cv = _compute_overlay_sharpness_variance(np.asarray(rgb_image, dtype=np.uint8))

    # Combine heuristic forensic signals into a 0-100 tampering indicator.
    score = 0.0
    findings: list[str] = []

    if regional_variance > 4.5:
        score += min(35.0, (regional_variance - 4.5) * 6.0)
        findings.append(
            f"Uneven JPEG compression residuals across regions (regional std {regional_variance:.2f}), "
            "which can indicate pasted text boxes or edited TV tickers."
        )
    elif regional_variance > 2.2:
        score += 14.0
        findings.append(
            f"Moderate regional compression difference detected (regional std {regional_variance:.2f})."
        )

    if high_diff_ratio > 0.12:
        score += min(25.0, high_diff_ratio * 90.0)
        findings.append(
            f"{high_diff_ratio * 100:.1f}% of pixels show elevated Error Level Analysis (ELA) residuals."
        )

    if sharpness_cv > 0.75:
        score += min(20.0, (sharpness_cv - 0.75) * 20.0)
        findings.append(
            "Sharpness contrast varies significantly between image regions, typical of added graphic/text overlays."
        )

    if software_tag and any(sig in software_tag.lower() for sig in EDITING_SOFTWARE_SIGNATURES):
        score += 25.0
        findings.append(f"Metadata indicates graphic editing software ({software_tag}).")
    elif metadata_warnings:
        score += 8.0

    tampering_score = round(min(100.0, score), 2)
    if tampering_score >= 55:
        tampering_risk: Literal["low", "medium", "high"] = "high"
    elif tampering_score >= 25:
        tampering_risk = "medium"
    else:
        tampering_risk = "low"

    if not findings:
        findings.append(
            "No strong compression anomalies or editing software signatures were detected by ELA."
        )

    return ImageForensicsResult(
        tampering_score=tampering_score,
        tampering_risk=tampering_risk,
        mean_ela=round(mean_ela, 3),
        max_ela=round(max_ela, 3),
        regional_ela_variance=round(regional_variance, 3),
        width=width,
        height=height,
        image_format=image_format,
        software_tag=software_tag,
        metadata_warnings=metadata_warnings,
        forensic_findings=findings,
        ela_heatmap_data_url=ela_heatmap_data_url,
    )
