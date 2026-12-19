"""Deferred PNG and SVG downloads for the complete Plotly figure."""

from typing import Optional

import streamlit as st


def _render_figure_image(figure_json: str, image_format: str, scale: float) -> bytes:
    """Render an exported figure to image bytes (runs only when downloaded)."""
    import plotly.io as pio

    fig = pio.from_json(figure_json)
    return fig.to_image(format=image_format, scale=scale)


# Failures of deferred image renders, per session: a dict in session state,
# keyed by (scope, download-button key), so by run and plot. Streamlit
# runs the download callable on a worker thread with no script context, so the
# worker cannot use st.session_state or write to the page. It writes only the
# exception text into the dict it closed over; the next script render of that
# button pops the entry, says so once, and logs the text (dev mode).
_IMAGE_EXPORT_ERRORS_KEY = "_inspector_image_errors"
_IMAGE_EXPORT_ERROR_MAX_CHARS = 200
_CAMERA_HINT = "Use the camera icon in the plot toolbar to save the current view."
_IMAGE_DOWNLOAD_FAILED = (
    "Image download failed — use the camera icon in the plot toolbar to save "
    "the current view."
)


def _chromium_browser_available() -> bool:
    """Whether kaleido >= 1 can find the Chromium-based browser it renders with.

    A path lookup only (no browser is started). kaleido < 1 ships its own
    renderer and has no ``choreographer`` dependency, so it counts as available.
    An inconclusive lookup also counts as available; a real failure is then
    reported after the click.
    """
    try:
        from choreographer.browsers.chromium import Chromium
    except ImportError:
        return True
    try:
        return Chromium.find_browser(skip_local=False) is not None
    except Exception:
        return True


def _image_export_unavailable_reason() -> Optional[str]:
    """Why server-side image export cannot work here, or None when it can.

    Cheap checks only, so opening a plot still renders no image.
    """
    import importlib.util

    if importlib.util.find_spec("kaleido") is None:
        return "Image download needs the kaleido package."
    if not _chromium_browser_available():
        return (
            "Image download needs Google Chrome or another Chromium-based browser "
            "on this computer; the kaleido image engine renders with it."
        )
    return None


def _image_export_errors() -> dict[tuple[str, str], str]:
    """This session's store of deferred image-render failures (render thread only)."""
    errors = st.session_state.get(_IMAGE_EXPORT_ERRORS_KEY)
    if not isinstance(errors, dict):
        errors = {}
        st.session_state[_IMAGE_EXPORT_ERRORS_KEY] = errors
    return errors


def _log_image_export_error(source: str, text: str) -> None:
    """Record a deferred image-render failure in the developer diagnostics.

    Called in the render thread, where session state is available;
    ``record_error`` keeps it only in dev mode.
    """
    from ui.diagnostics import record_error

    record_error(source, RuntimeError(f"Image download failed: {text}"))


def render_figure_download(
    figure,
    *,
    image_format: str,
    filename: str,
    key: str,
    help_text: str,
    scale: float,
    scope: str = "",
    source: str = "ui/components/figure_download.py",
) -> None:
    """Offer the full figure as a deferred image download.

    A worker thread renders the serialized figure only when requested. A failed
    render is reported beside this button on its next render within the scope.
    """
    unavailable = _image_export_unavailable_reason()
    if unavailable:
        st.caption(f"{unavailable} {_CAMERA_HINT}")
        return
    errors = _image_export_errors()
    error_key = (scope, key)
    failure = errors.pop(error_key, None)
    if failure is not None:
        st.caption(_IMAGE_DOWNLOAD_FAILED)
        _log_image_export_error(source, failure)
    figure_json = figure.to_json()

    def render_image() -> bytes:
        # Runs on a worker thread: only records a failure in the dict it closed
        # over. A later success does not erase it; the next render of this
        # button reports and logs it once (Phase D owner review, finding 2).
        try:
            return _render_figure_image(figure_json, image_format, scale)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            if len(message) > _IMAGE_EXPORT_ERROR_MAX_CHARS:
                message = message[: _IMAGE_EXPORT_ERROR_MAX_CHARS - 1] + "…"
            errors[error_key] = message
            raise

    st.download_button(
        f"Download full plot ({image_format.upper()})",
        data=render_image,
        file_name=f"{filename}.{image_format}",
        mime="image/png" if image_format == "png" else "image/svg+xml",
        key=key,
        on_click="ignore",
        help=help_text,
    )
