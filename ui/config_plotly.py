"""Plotly configuration for TraceISO."""

import re
from pathlib import Path
from typing import Optional

# Legacy/general Plotly sizes. Results figures override these through the named
# screen/export profiles in ``ui.theme`` so download typography is independent
# from the compact on-screen view.
PLOTLY_BASE_FONT_SIZE = 16
PLOTLY_AXIS_TITLE_FONT_SIZE = 18
PLOTLY_TITLE_FONT_SIZE = 20
PLOTLY_LEGEND_FONT_SIZE = 15
PLOTLY_ANNOTATION_FONT_SIZE = 15

DRIFT_PREVIEW_HEIGHT = 620
DRIFT_PREVIEW_COMPACT_HEIGHT = 460
BALANCED_DISTRIBUTION_MIN_HEIGHT = 440


# DL1 (UI/UX plan 2): chart image downloads get descriptive, filesystem-safe
# names. Slashes (a ratio's "/"), backslashes, the characters Windows forbids
# in file names and control characters become "_"; other text is kept.
_UNSAFE_NAME_CHARACTERS = re.compile(r'[\\/<>:"|?*\x00-\x1f]')


def export_name_part(text: object) -> str:
    """One part of a download file name, made filesystem-safe."""
    return _UNSAFE_NAME_CHARACTERS.sub("_", str(text)).strip()


def chart_export_name(*parts: object) -> str:
    """Join the non-empty parts with "_", each made safe by ``export_name_part``."""
    return "_".join(
        safe for safe in (export_name_part(p) for p in parts if p is not None) if safe
    )


def session_export_stem() -> str:
    """The loaded session's file name without its extension, or "traceiso"."""
    try:
        from ui.state import get_state

        loaded = get_state().loaded_file
    except Exception:
        loaded = None
    stem = Path(str(loaded)).stem if loaded else ""
    return export_name_part(stem) or "traceiso"


def get_plotly_config(
    filename: str = "traceiso_export",
    format: Optional[str] = None,
    *,
    width: int = 1400,
    height: int = 900,
) -> dict:
    """Return a standard Plotly configuration dict for clean toolbars and high-res export."""
    if format is None:
        try:
            from ui.utils import get_plot_config

            format = str(get_plot_config().get("download_format", "png"))
        except Exception:
            format = "png"
    if format not in {"png", "svg"}:
        raise ValueError("Plot export format must be 'png' or 'svg'.")
    image_options = {
        "format": format,
        "filename": filename,
        "height": height,
        "width": width,
        "setBackground": "white",
    }
    if format == "png":
        image_options["scale"] = 3  # Preserve print-quality resolution.
    return {
        "displaylogo": False,
        "modeBarButtonsToRemove": [
            "lasso2d",
            "select2d",
            "autoScale2d",
            "hoverCompareCartesian",
            "hoverClosestCartesian",
            "toggleSpikelines"
        ],
        "toImageButtonOptions": image_options,
    }
