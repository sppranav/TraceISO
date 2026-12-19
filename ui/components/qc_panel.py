"""Quality Control Summary: the reproducibility and drift of the standards.

Three session values describe the included standards for one ratio: the
standard reproducibility, the session drift and the largest deviation of a
standard from the standard mean. They are shown as plain values above two
charts. The view sets no limits and gives no pass or fail (owner decision
2026-12-18): a generic limit says little across elements and ratios.
"""

from typing import List, Dict, Optional
from dataclasses import dataclass

import numpy as np
import streamlit as st

from config.constants import DEFAULT_OUTLIER_THRESHOLD_SD
from domain.filters.outlier import get_filtered_values
from domain.models import Sample, ProcessingResult
from domain.ratio_selection import get_best_ratio_data, select_best_ratio_layer
from ui.config_plotly import (
    PLOTLY_ANNOTATION_FONT_SIZE,
    PLOTLY_AXIS_TITLE_FONT_SIZE,
    PLOTLY_BASE_FONT_SIZE,
)
from ui.formatting import format_value_with_uncertainty
from ui.utils import get_sample_state_key


@dataclass
class QCMetric:
    """One session value of the standards, in percent.

    ``value`` is None when the value cannot be formed; ``reason`` says why.
    """
    name: str
    value: Optional[float]
    unit: str = "%"
    description: str = ""
    reason: str = ""


def _get_runtime_ratio_values(
    sample: Sample,
    ratio_name: str,
    *,
    cycle_ranges: Optional[Dict] = None,
    filter_method: str = "None",
    filter_threshold: float = DEFAULT_OUTLIER_THRESHOLD_SD,
) -> Optional[np.ndarray]:
    """Return runtime-filtered ratio values for QC calculations."""
    ratio_data = get_best_ratio_data(sample, ratio_name)
    if ratio_data is None:
        return None

    return get_filtered_values(
        ratio_data.values,
        ratio_data.mask,
        sample.name,
        cycle_ranges=cycle_ranges,
        sample_key=get_sample_state_key(sample),
        filter_method=filter_method,
        filter_threshold=filter_threshold,
    )


#: Every run typed STD is one standard material, as SSB bracketing and the
#: drift correction already assume. Run names are not used: real files number
#: each run (``002_LSVEC``, ``004_LSVEC``), so no two names repeat.
STANDARDS_POOLED_CAPTION = (
    "QC pools all included runs typed STD as one standard material, as "
    "bracketing and drift correction do. Type any other reference material as SMP."
)

#: Shown instead of the values when no included run is typed STD.
NO_STANDARDS_TEXT = "No included run is typed STD, so there are no standard values to show."


@dataclass
class PooledStandards:
    """Runtime run means of every included standard, pooled as one material.

    ``reason`` is set when the standard values cannot be formed: the runs use
    different ratio layers, or fewer than two runs have accepted cycles.
    """
    means: List[float]
    reason: Optional[str] = None

    @property
    def n_runs(self) -> int:
        return len(self.means)


def _runs_text(n: int) -> str:
    return f"{n} run" if n == 1 else f"{n} runs"


def _standards_text(n: int) -> str:
    return f"{n} standard" if n == 1 else f"{n} standards"


#: Names and definitions of the three session values.
REPRODUCIBILITY_NAME = "Standard reproducibility"
REPRODUCIBILITY_DEFINITION = (
    "External reproducibility of the standard run means: SD (n − 1) / mean × 100"
)
DRIFT_NAME = "Session Drift"
DRIFT_DEFINITION = (
    "Signed difference between the last and first standard run means, "
    "(last − first) / first × 100"
)
MAX_DEVIATION_NAME = "Maximum deviation from mean"
MAX_DEVIATION_DEFINITION = (
    "Largest absolute departure of a standard run mean from the standard mean, "
    "% of that mean"
)
NO_RATIO_REASON = "no ratio data available"


def _pool_standards(
    samples: List[Sample],
    ratio_name: str,
    *,
    cycle_ranges: Optional[Dict] = None,
    filter_method: str = "None",
    filter_threshold: float = DEFAULT_OUTLIER_THRESHOLD_SD,
) -> PooledStandards:
    """Run means of all standards (see ``STANDARDS_POOLED_CAPTION``).

    Runs without a ratio layer or without accepted cycles are left out. The
    runs that remain must share one ratio layer: means of different correction
    layers are not comparable.
    """
    means: List[float] = []
    layer_labels: Dict[str, str] = {}
    for run in (s for s in samples if s.is_standard):
        layer = select_best_ratio_layer(run, ratio_name)
        if layer is None:
            continue
        valid = get_filtered_values(
            layer.data.values,
            layer.data.mask,
            run.name,
            cycle_ranges=cycle_ranges,
            sample_key=get_sample_state_key(run),
            filter_method=filter_method,
            filter_threshold=filter_threshold,
        )
        if valid is None or len(valid) == 0:
            continue
        mean = float(np.nanmean(valid))
        if not np.isfinite(mean):
            continue
        means.append(mean)
        layer_labels.setdefault(layer.key, layer.label)

    reason = None
    if len(layer_labels) > 1:
        reason = (
            "standards use different correction layers ("
            + ", ".join(layer_labels.values()) + ")"
        )
    elif len(means) < 2:
        reason = (
            "fewer than two standard runs with accepted cycles "
            f"({_runs_text(len(means))})"
        )
    return PooledStandards(means=means, reason=reason)


def _nonpositive_mean_reason(mean: float, quantity: str) -> Optional[str]:
    if not np.isfinite(mean):
        return f"the mean is not finite, so the {quantity} is undefined"
    if mean <= 0:
        return f"the mean is {mean:.6g} (≤ 0), so the {quantity} is undefined"
    return None


def _standard_reproducibility(group: PooledStandards) -> tuple[Optional[float], Optional[str]]:
    """Return (RSD %, reason): the SD of run means (ddof=1) over their mean."""
    if group.reason:
        return None, group.reason
    mean_val = float(np.mean(group.means))
    reason = _nonpositive_mean_reason(mean_val, "relative standard deviation")
    if reason:
        return None, reason
    std_val = float(np.std(group.means, ddof=1))
    return std_val / mean_val * 100.0, None


def _standard_largest_departure(group: PooledStandards) -> tuple[Optional[float], Optional[str]]:
    """Return (largest |run mean − standard mean| / standard mean, %, reason)."""
    if group.reason:
        return None, group.reason
    material_mean = float(np.nanmean(group.means))
    reason = _nonpositive_mean_reason(material_mean, "relative departure")
    if reason:
        return None, reason
    deviations = np.abs(
        (np.asarray(group.means, dtype=float) - material_mean) / material_mean
    ) * 100.0
    finite = deviations[np.isfinite(deviations)]
    if len(finite) == 0:
        return None, "no finite departure"
    return float(np.nanmax(finite)), None


def _metric(name: str, value: Optional[float], definition: str, reason: Optional[str]) -> QCMetric:
    if reason:
        return QCMetric(name=name, value=None, description=definition, reason=reason)
    return QCMetric(name=name, value=value, description=definition)


def calculate_qc_metrics(
    result: ProcessingResult,
    ratio_name: Optional[str] = None,
    *,
    cycle_ranges: Optional[Dict] = None,
    filter_method: str = "None",
    filter_threshold: float = DEFAULT_OUTLIER_THRESHOLD_SD,
) -> List[QCMetric]:
    """The three session values of the included standards, in percent.

    Empty when no included run is typed STD. Otherwise always three values,
    in display order (reproducibility, drift, largest deviation); a value that
    cannot be formed is kept with its reason. Read only.
    """
    samples = [s for s in result.samples if not s.metadata.get("excluded", False)]
    if not any(s.is_standard for s in samples):
        return []

    if ratio_name is None:
        for s in samples:
            if s.ratios:
                ratio_name = list(s.ratios.keys())[0]
                break

    if ratio_name is None:
        return [
            _metric(REPRODUCIBILITY_NAME, None, REPRODUCIBILITY_DEFINITION, NO_RATIO_REASON),
            _metric(DRIFT_NAME, None, DRIFT_DEFINITION, NO_RATIO_REASON),
            _metric(MAX_DEVIATION_NAME, None, MAX_DEVIATION_DEFINITION, NO_RATIO_REASON),
        ]

    standards = _pool_standards(
        samples,
        ratio_name,
        cycle_ranges=cycle_ranges,
        filter_method=filter_method,
        filter_threshold=filter_threshold,
    )
    rsd, rsd_reason = _standard_reproducibility(standards)
    drift, drift_layer_label, drift_reason = _calculate_drift(
        samples,
        ratio_name,
        cycle_ranges=cycle_ranges,
        filter_method=filter_method,
        filter_threshold=filter_threshold,
    )
    departure, departure_reason = _standard_largest_departure(standards)

    drift_definition = DRIFT_DEFINITION + (
        f" ({drift_layer_label} layer)" if drift_layer_label and drift_reason is None else ""
    )
    return [
        _metric(
            f"{REPRODUCIBILITY_NAME} ({_runs_text(standards.n_runs)})",
            rsd, REPRODUCIBILITY_DEFINITION, rsd_reason,
        ),
        _metric(DRIFT_NAME, drift, drift_definition, drift_reason),
        _metric(
            f"{MAX_DEVIATION_NAME} ({_standards_text(standards.n_runs)})",
            departure, MAX_DEVIATION_DEFINITION, departure_reason,
        ),
    ]


def _calculate_drift(
    samples: List[Sample],
    ratio_name: str,
    *,
    cycle_ranges: Optional[Dict] = None,
    filter_method: str = "None",
    filter_threshold: float = DEFAULT_OUTLIER_THRESHOLD_SD,
) -> tuple[Optional[float], str, Optional[str]]:
    """Calculate drift between the first and last standard runs.

    All runs typed STD are one material (``STANDARDS_POOLED_CAPTION``); names
    are not grouped, because real files give every run its own name.

    Returns ``(drift %, layer label, reason)``; ``reason`` says why the drift
    is ``None``.
    """
    stds = [s for s in samples if s.is_standard]

    if len(stds) < 2:
        return None, "", "fewer than two standard runs"

    stds_sorted = sorted(stds, key=lambda s: s.run_number)
    first_std = stds_sorted[0]
    last_std = stds_sorted[-1]

    first_layer = select_best_ratio_layer(first_std, ratio_name)
    last_layer = select_best_ratio_layer(last_std, ratio_name)
    if first_layer is None or last_layer is None:
        return None, "", "the first or last standard run has no ratio data"
    if first_layer.key != last_layer.key:
        return (
            None,
            "",
            "the first and last standards use different ratio layers "
            f"({first_layer.label}, {last_layer.label})",
        )

    def get_mean(sample, selected_layer):
        valid = get_filtered_values(
            selected_layer.data.values,
            selected_layer.data.mask,
            sample.name,
            cycle_ranges=cycle_ranges,
            sample_key=get_sample_state_key(sample),
            filter_method=filter_method,
            filter_threshold=filter_threshold,
        )
        if valid is None:
            return None

        return np.nanmean(valid) if len(valid) > 0 else None

    first_mean = get_mean(first_std, first_layer)
    last_mean = get_mean(last_std, last_layer)

    if first_mean is None or last_mean is None:
        return None, first_layer.label, "the first or last standard run has no accepted cycles"
    if first_mean == 0:
        return None, first_layer.label, "the first standard run's mean is zero"

    return ((last_mean - first_mean) / first_mean) * 100, first_layer.label, None


_DISPLAY_DECIMALS = 4


def metric_value_text(metric: QCMetric) -> str:
    """The displayed value, four decimals with its unit, or "Unavailable"."""
    if metric.value is None:
        return "Unavailable"
    return f"{float(metric.value):.{_DISPLAY_DECIMALS}f} {metric.unit}"


def render_qc_panel(
    result: ProcessingResult,
    ratio_name: Optional[str] = None,
    *,
    cycle_ranges: Optional[Dict] = None,
    filter_method: str = "None",
    filter_threshold: float = DEFAULT_OUTLIER_THRESHOLD_SD,
) -> None:
    """The session values as tiles in one row; an unavailable value states its reason."""
    metrics = calculate_qc_metrics(
        result,
        ratio_name,
        cycle_ranges=cycle_ranges,
        filter_method=filter_method,
        filter_threshold=filter_threshold,
    )
    if not metrics:
        st.info(NO_STANDARDS_TEXT)
        return

    cols = st.columns(len(metrics))
    for col, metric in zip(cols, metrics):
        with col:
            st.metric(
                label=metric.name,
                value=metric_value_text(metric),
                help=metric.description,
            )
            if metric.reason:
                st.caption(f"Unavailable: {metric.reason}.")


def render_qc_dashboard(
    result: ProcessingResult,
    ratio_name: Optional[str] = None,
    *,
    cycle_ranges: Optional[Dict] = None,
    filter_method: str = "None",
    filter_threshold: float = DEFAULT_OUTLIER_THRESHOLD_SD,
) -> None:
    """Render the session values of the standards, then their two charts."""
    from ui.theme import get_theme

    theme = get_theme()

    render_qc_panel(
        result,
        ratio_name,
        cycle_ranges=cycle_ranges,
        filter_method=filter_method,
        filter_threshold=filter_threshold,
    )

    active_samples = [s for s in result.samples if not s.metadata.get("excluded", False)]
    if any(s.is_standard for s in active_samples):
        st.caption(STANDARDS_POOLED_CAPTION)

    st.divider()

    if ratio_name is None:
        for s in active_samples:
            if s.ratios:
                ratio_name = list(s.ratios.keys())[0]
                break

    if ratio_name is None:
        return

    # Charts in columns
    col1, col2 = st.columns(2)

    with col1:
        # Standard reproducibility chart
        _render_std_chart(
            active_samples,
            ratio_name,
            theme,
            cycle_ranges=cycle_ranges,
            filter_method=filter_method,
            filter_threshold=filter_threshold,
        )

    with col2:
        # Drift chart
        _render_drift_chart(
            active_samples,
            ratio_name,
            theme,
            cycle_ranges=cycle_ranges,
            filter_method=filter_method,
            filter_threshold=filter_threshold,
        )


#: QC1 (UI/UX plan 2): both QC charts share the run-number axis, name the
#: standard in the hover and take their tick precision from the data span.
QC_RUN_AXIS_TITLE = "Run Number"


@dataclass
class QCStandardPoint:
    """One included standard on the QC charts: name, run, run mean and 2SE."""
    name: str
    run_number: int
    mean: float
    two_se: float


def _qc_standard_points(
    samples: List[Sample],
    ratio_name: str,
    *,
    cycle_ranges: Optional[Dict] = None,
    filter_method: str = "None",
    filter_threshold: float = DEFAULT_OUTLIER_THRESHOLD_SD,
) -> List[QCStandardPoint]:
    """Run means of the standards with accepted cycles, in run order."""
    points: List[QCStandardPoint] = []
    for std in sorted((s for s in samples if s.is_standard), key=lambda s: s.run_number):
        valid = _get_runtime_ratio_values(
            std,
            ratio_name,
            cycle_ranges=cycle_ranges,
            filter_method=filter_method,
            filter_threshold=filter_threshold,
        )
        if valid is None or len(valid) == 0:
            continue
        mean_val = float(np.nanmean(valid))
        sd_val = float(np.nanstd(valid, ddof=1)) if len(valid) > 1 else np.nan
        se_val = sd_val / np.sqrt(len(valid))
        points.append(QCStandardPoint(
            name=str(std.name),
            run_number=int(std.run_number),
            mean=mean_val,
            two_se=float(2 * se_val),
        ))
    return points


def qc_value_decimals(values) -> int:
    """Decimals that keep about five ticks apart across the span of *values*.

    A span of 0.002 gives 4 decimals, a span of 0.5 gives 1. With no span
    (one value, or all equal) the precision follows the value's magnitude,
    six significant digits. Bounded to 0..10.
    """
    finite = np.asarray([v for v in values if v is not None], dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 6
    span = float(np.max(finite) - np.min(finite))
    if span > 0:
        decimals = int(-np.floor(np.log10(span / 5.0)))
    else:
        magnitude = float(np.max(np.abs(finite)))
        if magnitude == 0:
            return 6
        decimals = 5 - int(np.floor(np.log10(magnitude)))
    return int(min(max(decimals, 0), 10))


def qc_tickformat(values) -> str:
    """Plotly tick format with the decimals from :func:`qc_value_decimals`."""
    return f".{qc_value_decimals(values)}f"


def _qc_hover_template(ratio_label: str, decimals: int) -> str:
    """Hover naming the standard: name, run, value and 2SE."""
    return (
        "<b>%{customdata[0]}</b><br>"
        "Run %{x}<br>"
        f"{ratio_label}: %{{y:.{decimals}f}}<br>"
        "2SE: %{customdata[1]}"
        "<extra></extra>"
    )


def _qc_hover_customdata(points: List[QCStandardPoint], decimals: int) -> List[List[str]]:
    return [
        [
            p.name,
            f"{p.two_se:.{decimals}f}" if np.isfinite(p.two_se) else "unavailable (one cycle)",
        ]
        for p in points
    ]


def _qc_run_axis_range(points: List[QCStandardPoint]) -> List[float]:
    """The same run-number range on both charts, half a run beyond each end."""
    runs = [p.run_number for p in points]
    return [min(runs) - 0.5, max(runs) + 0.5]


def build_std_chart_figure(points: List[QCStandardPoint], ratio_name: str, theme):
    """Standard reproducibility: run means with 2SE bars and the mean line."""
    import plotly.graph_objects as go
    from ui.utils import format_isotope_label, format_name

    means = [p.mean for p in points]
    overall_mean = float(np.mean(means))
    overall_sd = float(np.std(means, ddof=1)) if len(means) > 1 else np.nan
    decimals = qc_value_decimals(means)
    hover_decimals = decimals + 2

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=[p.run_number for p in points],
        y=means,
        mode="markers",
        error_y=dict(type="data", array=[p.two_se for p in points], visible=True),
        marker=dict(color=theme.palette.sample_std, size=10, symbol="diamond"),
        name="Standards",
        customdata=_qc_hover_customdata(points, hover_decimals),
        hovertemplate=_qc_hover_template(format_isotope_label(ratio_name), hover_decimals),
    ))

    # Mean line
    fig.add_hline(
        y=overall_mean,
        line_dash="dash",
        line_color=theme.palette.sample_std,
        line_width=1.1,
    )

    fig.update_layout(
        title="Standard Reproducibility",
        xaxis_title=QC_RUN_AXIS_TITLE,
        yaxis_title=format_name(ratio_name),
        yaxis_tickformat=f".{decimals}f",
        height=420,
        margin=dict(l=80, r=20, t=60, b=70),
        showlegend=False,
    )
    fig.update_xaxes(
        range=_qc_run_axis_range(points),
        showgrid=False,
        zeroline=False,
        showline=True,
        tickfont=dict(size=PLOTLY_BASE_FONT_SIZE),
        title_font=dict(size=PLOTLY_AXIS_TITLE_FONT_SIZE),
    )
    fig.update_yaxes(
        showgrid=False,
        zeroline=False,
        showline=True,
        tickfont=dict(size=PLOTLY_BASE_FONT_SIZE),
        title_font=dict(size=PLOTLY_AXIS_TITLE_FONT_SIZE),
    )
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.01,
        y=0.02,
        xanchor="left",
        yanchor="bottom",
        showarrow=False,
        text=f"Mean \u00b1 2SD: {format_value_with_uncertainty(overall_mean, 2 * overall_sd)}",
        font=dict(size=PLOTLY_ANNOTATION_FONT_SIZE, color=theme.palette.annotation_text_color),
        bgcolor=theme.palette.annotation_bg,
        bordercolor=theme.palette.annotation_border,
        borderwidth=1,
    )
    theme.apply_to_figure(fig, profile="overview")
    return fig


def build_drift_chart_figure(points: List[QCStandardPoint], ratio_name: str, theme):
    """Session drift: run means joined in run order, with a linear trend."""
    import plotly.graph_objects as go
    from ui.utils import format_isotope_label, format_name

    run_numbers = [p.run_number for p in points]
    means = [p.mean for p in points]
    decimals = qc_value_decimals(means)
    hover_decimals = decimals + 2
    ratio_label = format_isotope_label(ratio_name)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=run_numbers,
        y=means,
        mode="markers+lines",
        marker=dict(color=theme.palette.sample_std, size=8, symbol="diamond"),
        line=dict(color=theme.palette.sample_std, width=1.2, dash="dot"),
        name="Standards",
        customdata=_qc_hover_customdata(points, hover_decimals),
        hovertemplate=_qc_hover_template(ratio_label, hover_decimals),
    ))

    # Linear fit for trend
    if len(means) > 2:
        z = np.polyfit(run_numbers, means, 1)
        p = np.poly1d(z)
        trend_y = p(run_numbers)

        fig.add_trace(go.Scatter(
            x=run_numbers,
            y=trend_y,
            mode="lines",
            line=dict(color=theme.palette.guide_bounds, width=1.1, dash="dash"),
            name="Trend",
            hovertemplate=(
                f"Linear trend<br>Run %{{x}}<br>{ratio_label}: %{{y:.{hover_decimals}f}}"
                "<extra></extra>"
            ),
        ))

    fig.update_layout(
        title="Session Drift",
        xaxis_title=QC_RUN_AXIS_TITLE,
        yaxis_title=format_name(ratio_name),
        yaxis_tickformat=f".{decimals}f",
        height=420,
        margin=dict(l=80, r=20, t=60, b=70),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0,
        ),
    )
    fig.update_xaxes(
        range=_qc_run_axis_range(points),
        showgrid=False,
        zeroline=False,
        showline=True,
        tickfont=dict(size=PLOTLY_BASE_FONT_SIZE),
        title_font=dict(size=PLOTLY_AXIS_TITLE_FONT_SIZE),
    )
    fig.update_yaxes(
        showgrid=False,
        zeroline=False,
        showline=True,
        tickfont=dict(size=PLOTLY_BASE_FONT_SIZE),
        title_font=dict(size=PLOTLY_AXIS_TITLE_FONT_SIZE),
    )
    theme.apply_to_figure(fig, profile="timeseries")
    return fig


def _render_std_chart(
    samples: List[Sample],
    ratio_name: str,
    theme,
    *,
    cycle_ranges: Optional[Dict] = None,
    filter_method: str = "None",
    filter_threshold: float = DEFAULT_OUTLIER_THRESHOLD_SD,
) -> None:
    """Render standards reproducibility chart."""
    stds = [s for s in samples if s.is_standard]
    if len(stds) < 2:
        st.caption("Not enough standards for reproducibility chart.")
        return

    points = _qc_standard_points(
        samples,
        ratio_name,
        cycle_ranges=cycle_ranges,
        filter_method=filter_method,
        filter_threshold=filter_threshold,
    )
    if not points:
        return

    fig = build_std_chart_figure(points, ratio_name, theme)
    from ui.config_plotly import chart_export_name, get_plotly_config, session_export_stem
    st.plotly_chart(
        fig,
        width="stretch",
        key=f"qc_std_chart_{ratio_name}",
        config=get_plotly_config(
            chart_export_name(session_export_stem(), ratio_name, "StandardReproducibility")
        ),
    )


def _render_drift_chart(
    samples: List[Sample],
    ratio_name: str,
    theme,
    *,
    cycle_ranges: Optional[Dict] = None,
    filter_method: str = "None",
    filter_threshold: float = DEFAULT_OUTLIER_THRESHOLD_SD,
) -> None:
    """Render session drift chart showing all standards over time."""
    stds = [s for s in samples if s.is_standard]
    if len(stds) < 2:
        st.caption("Not enough standards for drift chart.")
        return

    points = _qc_standard_points(
        samples,
        ratio_name,
        cycle_ranges=cycle_ranges,
        filter_method=filter_method,
        filter_threshold=filter_threshold,
    )
    if not points:
        return

    fig = build_drift_chart_figure(points, ratio_name, theme)
    from ui.config_plotly import chart_export_name, get_plotly_config, session_export_stem
    st.plotly_chart(
        fig,
        width="stretch",
        key=f"qc_drift_chart_{ratio_name}",
        config=get_plotly_config(
            chart_export_name(session_export_stem(), ratio_name, "SessionDrift")
        ),
    )
